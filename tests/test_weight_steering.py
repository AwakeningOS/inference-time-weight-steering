"""Regression test suite:
1. Standalone unit tests (run on any isolated GitHub checkout with zero external model files).
2. Full 58M checkpoint integration tests (run automatically when WEIGHT_STEERING_HF_PATH or ../hf_repo is present).
"""

import ast
import hashlib
import json
import os
from pathlib import Path
import warnings

import pytest
from safetensors.torch import save_file as save_safetensors
import torch as t
from transformers import LlamaConfig

from weight_steering import HostModel, StaticShiftResult, SteeredLM, WeightController
from weight_steering.host import PROJECTION_ROLES
from weight_steering.corpus import (
    PASSAGES_PER_FOUR_SET_CHAIN,
    build_four_set_chain,
    encode_windows,
    read_texts,
    sha256_file,
)
from weight_steering.trainer import (
    ClosedLoopRLTrainer,
    ImitationTrainer,
    calibrate_block_gains,
    run_four_set_chain,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_JSONL = REPO_ROOT / "examples" / "sample_passages.jsonl"
TRAIN_JSONL = REPO_ROOT / "examples" / "train_passages.jsonl"
TEST_DEVICE = "cuda" if t.cuda.is_available() else "cpu"


def _resolve_hf_dir() -> Path | None:
    env_path = os.environ.get("WEIGHT_STEERING_HF_PATH")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if (p / "controllers" / "controllers.json").exists():
            return p
    sibling = REPO_ROOT.parent / "hf_repo"
    if (sibling / "controllers" / "controllers.json").exists():
        return sibling
    return None


LOCAL_HF_DIR = _resolve_hf_dir()
requires_hf_weights = pytest.mark.skipif(
    LOCAL_HF_DIR is None,
    reason="58M weights not found locally; set WEIGHT_STEERING_HF_PATH to run full checkpoint integration tests.",
)


class _TinyWordTokenizer:
    """Minimal deterministic tokenizer for standalone unit tests without external downloads."""

    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 3
    vocab_size = 256

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text.strip():
            return []
        tokens = [4 + (sum(ord(ch) for ch in tok) % 248) for tok in text.split()]
        return [self.bos_token_id, *tokens, self.eos_token_id] if add_special_tokens else tokens

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        specials = {self.bos_token_id, self.eos_token_id, self.pad_token_id}
        kept = [i for i in ids if not (skip_special_tokens and i in specials)]
        return " ".join(f"tok{i}" for i in kept)


def _build_tiny_steered_lm(max_positions: int = 32) -> SteeredLM:
    t.manual_seed(1234)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=max_positions,
    )
    host = HostModel.from_config(cfg).to("cpu").eval()
    ctrl = WeightController(host.layout).to("cpu").eval()
    tok = _TinyWordTokenizer()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Text of .* exceeds .* applying right truncation")
        return SteeredLM(host, ctrl, tok, rho_unit=0.002, use_triton=False, variant="tiny_unit")


def _full_state_digest(lm: SteeredLM) -> str:
    h = hashlib.sha256()
    for buf_group in (lm.workspace.master, lm.workspace.live, lm.workspace.history):
        for w in buf_group:
            h.update(w.detach().cpu().contiguous().numpy().tobytes())
    h.update(bytes([int(lm.workspace.previous is not None)]))
    h.update(str(lm.cumulative_sets).encode("utf-8"))
    h.update(repr(lm.active_static_shift).encode("utf-8"))
    for tensor in (lm._memory.local, lm._memory.whole, lm._memory.temp, lm._feedback.rows):
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    meta = (
        lm._feedback.last_val_delta,
        lm._feedback.has_val_delta,
        lm._feedback.written,
        lm._feedback.decision,
    )
    h.update(repr(meta).encode("utf-8"))
    return h.hexdigest()


@pytest.fixture(scope="module")
def sample_buckets() -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {"warmup": [], "validation": [], "target": []}
    for line in SAMPLE_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            buckets.setdefault(row["split"], []).append(row["text"])
    return buckets


# ---------------------------------------------------------------------------
# 1. Standalone Unit Tests (zero external weights required)
# ---------------------------------------------------------------------------


def test_python310_ast_no_file_digest():
    """Ensures Python 3.11-only hashlib.file_digest is never used anywhere in the repository."""
    for py_file in REPO_ROOT.rglob("*.py"):
        if ".git" in py_file.parts:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "file_digest":
                pytest.fail(f"Python 3.11+ hashlib.file_digest used in {py_file}")


def test_standalone_rollback_and_is_baseline_exact():
    """Verifies exception rollback, retry parity, and is_baseline_exact() controller-state coverage on CPU."""
    lm = _build_tiny_steered_lm(max_positions=32)
    assert lm.is_baseline_exact()
    init_digest = _full_state_digest(lm)

    # Mutating controller memory or feedback alone must invalidate is_baseline_exact()
    lm._memory.whole[0] = 1.0
    assert not lm.is_baseline_exact()
    lm.reset()
    assert lm.is_baseline_exact()

    lm._feedback.written = True
    assert not lm.is_baseline_exact()
    lm.reset()
    assert lm.is_baseline_exact()

    # Mutating workspace history buffers directly must also invalidate is_baseline_exact()
    lm.workspace.history[0].view(-1)[0] = 1.0
    assert not lm.is_baseline_exact()
    lm.reset()
    assert lm.is_baseline_exact()
    assert _full_state_digest(lm) == init_digest

    # Apply 1 valid set, then inject an exception after the 11th total write (3rd write of a 2-set call)
    texts = [f"alpha beta gamma delta epsilon zeta eta theta {i}" for i in range(8)]
    lm.steer(texts, sets=1)
    after_set1_digest = _full_state_digest(lm)
    assert lm.cumulative_sets == 1

    orig_step = lm.workspace.step
    counter = {"n": 0}

    def boom_on_step3(*args, **kwargs):
        counter["n"] += 1
        out = orig_step(*args, **kwargs)
        if counter["n"] == 3:
            raise FloatingPointError("Injected failure right after 11th weight write")
        return out

    lm.workspace.step = boom_on_step3
    try:
        with pytest.raises(FloatingPointError, match="11th weight write"):
            lm.steer(texts, sets=2)
    finally:
        lm.workspace.step = orig_step

    assert lm.cumulative_sets == 1
    assert lm.workspace.previous is lm.workspace.history
    assert _full_state_digest(lm) == after_set1_digest

    # Retrying cleanly from the restored state must match an uninterrupted 2-set run
    lm.steer(texts, sets=1)
    retried_loss = lm.loss(texts[:2])
    retried_digest = _full_state_digest(lm)

    lm_clean = _build_tiny_steered_lm(max_positions=32)
    lm_clean.steer(texts, sets=1)
    lm_clean.steer(texts, sets=1)
    assert lm.cumulative_sets == lm_clean.cumulative_sets == 2
    assert retried_digest == _full_state_digest(lm_clean)
    assert retried_loss == lm_clean.loss(texts[:2])


def test_standalone_truncation_edge_cases_and_max_raw_zero():
    """Verifies max_new_tokens=max_positions-1 (max_raw=0) does not hit Python [-0:] slice bug."""
    lm = _build_tiny_steered_lm(max_positions=16)
    long_prompt = " ".join(f"word{i}" for i in range(20))

    with pytest.raises(ValueError, match="exceeds model max_positions"):
        lm.generate(long_prompt, max_new_tokens=15, truncation="error")

    captured = []
    orig_gen = lm.model.generate

    def spy_gen(*args, **kwargs):
        captured.append(kwargs["input_ids"].clone())
        return orig_gen(*args, **kwargs)

    lm.model.generate = spy_gen
    try:
        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always")
            lm.generate(long_prompt, max_new_tokens=15, truncation="left")
            assert len(w_rec) == 1
    finally:
        lm.model.generate = orig_gen

    # With max_positions=16 and max_new_tokens=15, max_prompt=1 -> BOS token only (shape (1, 1)), never 16!
    assert captured[0].shape == (1, 1)


def test_standalone_missing_sha256_and_missing_anchor_rejected(tmp_path):
    """Verifies verify_sha256=True rejects missing sha256 fields and missing explicit anchor files."""
    lm = _build_tiny_steered_lm(max_positions=16)
    base_dir = tmp_path / "tiny_bundle"
    (base_dir / "controllers").mkdir(parents=True)
    lm.baseline_host.llm.config.save_pretrained(str(base_dir))
    save_safetensors(
        {k: v.cpu().contiguous() for k, v in lm.baseline_host.llm.state_dict().items()},
        str(base_dir / "model.safetensors"),
    )
    ctrl_file = base_dir / "controllers" / "tiny.safetensors"
    save_safetensors({k: v.cpu().contiguous() for k, v in lm.controller.state_dict().items()}, str(ctrl_file))
    actual_sha = sha256_file(ctrl_file)

    # 1. Missing 'sha256' key must fail when verify_sha256=True
    meta_no_sha = {
        "default_variant": "tiny",
        "variants": {"tiny": {"file": "controllers/tiny.safetensors", "rho_unit": 0.002}},
    }
    (base_dir / "controllers" / "controllers.json").write_text(json.dumps(meta_no_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing 'sha256'"):
        SteeredLM.from_pretrained(base_dir, variant="tiny", device="cpu")

    # 2. Tampered 'sha256' must fail
    meta_bad_sha = {
        "default_variant": "tiny",
        "variants": {"tiny": {"file": "controllers/tiny.safetensors", "rho_unit": 0.002, "sha256": "0" * 64}},
    }
    (base_dir / "controllers" / "controllers.json").write_text(json.dumps(meta_bad_sha), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        SteeredLM.from_pretrained(base_dir, variant="tiny", device="cpu")

    # 3. Explicit 'anchor_file' pointing to a missing file must fail instead of silently swapping anchors
    meta_missing_anchor = {
        "default_variant": "tiny",
        "anchor_file": "controllers/missing_anchor.safetensors",
        "variants": {"tiny": {"file": "controllers/tiny.safetensors", "rho_unit": 0.002, "sha256": actual_sha}},
    }
    (base_dir / "controllers" / "controllers.json").write_text(json.dumps(meta_missing_anchor), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Anchor file"):
        SteeredLM.from_pretrained(base_dir, variant="tiny", device="cpu")


def test_standalone_corpus_split_isolation_and_post_tokenization_dedup(sample_buckets):
    """Verifies split filtering, 80-passage disjointness, and post-tokenization duplicate detection."""
    train_texts, skipped = read_texts(TRAIN_JSONL)
    assert len(train_texts) == 80
    assert len(set(train_texts)) == 80
    assert skipped == 0
    demo_texts = set(sample_buckets["warmup"] + sample_buckets["validation"] + sample_buckets["target"])
    assert demo_texts.isdisjoint(set(train_texts))

    filtered, skipped_demo = read_texts(SAMPLE_JSONL)
    assert set(filtered).isdisjoint(set(sample_buckets["target"]))
    assert set(filtered).isdisjoint(set(sample_buckets["validation"]))
    assert skipped_demo == len(sample_buckets["target"]) + len(sample_buckets["validation"])

    with pytest.raises(ValueError, match="Refusing to train on evaluation split"):
        read_texts(SAMPLE_JSONL, allowed_splits={"warmup", "target"})

    tok = _TinyWordTokenizer()
    # 68 input lines where 2 lines collapse to identical token IDs -> leaves 67 unique windows
    dup_texts = [f"unique passage words {i} {i * 3} {i * 7} {i * 11}" for i in range(67)]
    dup_texts.append(dup_texts[0])
    dup_batches = encode_windows(dup_texts, tok, max_positions=32, device=t.device("cpu"))
    assert len(dup_batches) == 68
    with pytest.raises(ValueError, match="duplicate tokenized windows"):
        build_four_set_chain(dup_batches, chain_idx=0, strict_unique=True)
    with warnings.catch_warnings(record=True) as w_rec:
        warnings.simplefilter("always")
        build_four_set_chain(dup_batches, chain_idx=0, strict_unique=False)
        assert any("duplicate post-tokenization" in str(w.message) for w in w_rec)


def test_standalone_rl_trainer_handles_step0_floating_point_error():
    """Verifies RL rollout & trainer do not crash on empty turns if step 0 fails numerically."""
    lm = _build_tiny_steered_lm(max_positions=24)
    texts = [f"one two three four five six {i}" for i in range(20)]
    batches = encode_windows(texts, lm.tokenizer, max_positions=24, device=t.device("cpu"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chain = build_four_set_chain(batches, chain_idx=0)

    ctrl = lm.controller.train()
    for p in ctrl.parameters():
        p.requires_grad_(True)
    with pytest.raises(NotImplementedError, match="Discrete Write/Skip/Halt"):
        ClosedLoopRLTrainer(lm.baseline_host, ctrl, rho_unit=0.002, seed=20260907, gated=True)
    rl = ClosedLoopRLTrainer(lm.baseline_host, ctrl, rho_unit=0.002, seed=20260907)

    orig_step = rl.workspace.step

    def always_nan_step(*args, **kwargs):
        raise FloatingPointError("Simulated step-0 numerical blowup")

    rl.workspace.step = always_nan_step
    try:
        trace = run_four_set_chain(
            rl.workspace,
            rl.baseline_ref,
            ctrl,
            chain,
            lm._default_anchor,
            rho_unit=0.002,
            deterministic=False,
        )
        assert len(trace["turns"]) == 0
        assert len(trace["returns"]) == 4
        assert rl.workspace.is_baseline_exact()
        res = rl.step(chain, lm._default_anchor, step_idx=0)
        assert "J" in res and res["J"] < 0
    finally:
        rl.workspace.step = orig_step


def test_standalone_static_shift_distill_apply_rollback_and_reset(tmp_path):
    """Verifies 0-ms static shift distillation, application, bad-checksum/shape rollback, and bit-exact reset."""
    lm = _build_tiny_steered_lm(max_positions=32)
    init_digest = _full_state_digest(lm)
    chains = [
        [f"alpha beta gamma delta {i}" for i in range(4)],
        [f"epsilon zeta eta theta {i}" for i in range(4)],
    ]

    # distill_static_shift must leave the host & controller untouched
    delta_dict = lm.distill_static_shift(chains, sets=1)
    assert set(delta_dict.keys()) == set(PROJECTION_ROLES)
    assert lm.is_baseline_exact()
    assert _full_state_digest(lm) == init_digest

    # Apply calibrated static shift
    sres = lm.apply_static_shift(delta_dict, scale=1.25)
    assert isinstance(sres, StaticShiftResult)
    assert sres.scale == 1.25
    assert sres.relative_displacement > 0.0
    assert not lm.is_baseline_exact()
    shifted_digest = _full_state_digest(lm)

    # Bad shape or NaN delta while already shifted must roll back cleanly to shifted_digest
    bad_dict = dict(delta_dict)
    bad_dict["v"] = t.zeros((1, 1, 1))
    with pytest.raises(ValueError, match="shape mismatch"):
        lm.apply_static_shift(bad_dict)
    assert _full_state_digest(lm) == shifted_digest

    # Registered static shift with tampered sha256 must fail and roll back
    st_file = tmp_path / "shift.safetensors"
    save_safetensors(delta_dict, str(st_file))
    lm._local_dir = tmp_path
    lm._ctrl_meta = {
        "static_shifts": {
            "tampered": {"file": "shift.safetensors", "default_scale": 1.25, "sha256": "f" * 64}
        }
    }
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        lm.apply_static_shift("tampered")
    assert _full_state_digest(lm) == shifted_digest

    # Reset restores baseline bit-for-bit
    lm.reset()
    assert lm.is_baseline_exact()
    assert _full_state_digest(lm) == init_digest


# ---------------------------------------------------------------------------
# 2. Full 58M Pretrained Checkpoint Integration Tests
# ---------------------------------------------------------------------------


@requires_hf_weights
def test_all_six_58m_variants_steer_and_reset_exact(sample_buckets):
    variants = [
        "posthoc_rl",
        "posthoc_imitation",
        "cotrained_rl_seed1",
        "cotrained_rl_seed2",
        "cotrained_rl_seed3",
        "cotrained_imitation",
    ]
    prompt = "Emma packed an umbrella before leaving home because dark clouds covered the sky. When the rain started,"
    for variant in variants:
        lm = SteeredLM.from_pretrained(LOCAL_HF_DIR, variant=variant, device=TEST_DEVICE)
        assert lm.variant == variant
        assert lm.is_baseline_exact()
        init_digest = _full_state_digest(lm)
        base_loss = lm.loss(sample_buckets["target"])
        base_gen = lm.generate(prompt, max_new_tokens=8)

        res = lm.steer(
            sample_buckets["warmup"],
            sets=1,
            validation_texts=sample_buckets["validation"],
        )
        assert res.sets_applied == 1
        assert res.cumulative_sets == 1
        assert not lm.is_baseline_exact()
        assert lm.loss(sample_buckets["target"]) < base_loss

        lm.reset()
        assert lm.is_baseline_exact()
        assert _full_state_digest(lm) == init_digest
        assert lm.loss(sample_buckets["target"]) == base_loss
        assert lm.generate(prompt, max_new_tokens=8) == base_gen


@requires_hf_weights
def test_58m_single_step_local_update_is_not_rank_one(sample_buckets):
    lm = SteeredLM.from_pretrained(LOCAL_HF_DIR, variant="posthoc_rl", device="cpu", use_triton=False)
    v0_before = lm.workspace.master[2][0, :64, :].clone()
    phi = lm.controller.law().draw(None, deterministic=True)
    batch = lm.encode_batch([sample_buckets["warmup"][0]])
    _, senses = lm.workspace.body.loss(batch, capture=True)
    obs = lm._feedback.observe(senses.summary, 1.0, lm.workspace.layout)
    dist, _ = lm.controller.plan(obs, lm._memory)
    sample = tuple(d.draw(None, deterministic=True) for d in dist.groups())
    lm.workspace.step(phi, dist, sample, senses, lm._default_anchor, batch, lm.rho_unit)
    delta_v0_h0 = (lm.workspace.master[2][0, :64, :] - v0_before).double()
    sv = t.linalg.svdvals(delta_v0_h0)
    numerical_rank = int((sv > sv[0] * 1e-5).sum().item())
    assert numerical_rank == 64
    assert float(sv[1] / sv[0]) > 0.30


@requires_hf_weights
def test_58m_long_prompt_left_truncation_and_trainer_smoke(sample_buckets):
    lm = SteeredLM.from_pretrained(LOCAL_HF_DIR, device=TEST_DEVICE)
    assert lm.loss((sample_buckets["target"][0], sample_buckets["target"][1])) == lm.loss(
        [sample_buckets["target"][0], sample_buckets["target"][1]]
    )

    filler = " ".join(["The quick brown fox jumps over the lazy dog near the quiet river bank."] * 36)
    p_can = f"{filler} Question: What is the capital of Canada? Answer:"
    p_fra = f"{filler} Question: What is the capital of France? Answer:"
    with pytest.raises(ValueError, match="exceeds model max_positions"):
        lm.generate(p_can, max_new_tokens=64)

    train_texts, _ = read_texts(TRAIN_JSONL)
    batches = encode_windows(train_texts, lm.tokenizer, lm.baseline_host.max_positions, lm.device)
    chain = build_four_set_chain(batches, chain_idx=0, seed=20260907, strict_unique=True)
    assert len(chain) == 4

    ctrl = lm.controller.train()
    im = ImitationTrainer(lm.baseline_host, ctrl, lr=1e-3)
    assert "matrix_cos" in im.step(batches[0])
    assert "global_cos_after" in calibrate_block_gains(lm.baseline_host, ctrl, batches[:2])
    rl = ClosedLoopRLTrainer(lm.baseline_host, ctrl, rho_unit=0.0015, seed=20260907)
    rl_res = rl.step(chain, lm._default_anchor, step_idx=0)
    assert rl_res["kl"] <= 0.55


@requires_hf_weights
def test_58m_bundled_calibrated_static_shift_exact_norm_and_reset(sample_buckets):
    """Verifies bundled posthoc_rl_ep1 static shift reproduces exact v4 calibrated displacement D=0.01095038 and resets."""
    lm = SteeredLM.from_pretrained(LOCAL_HF_DIR, variant="posthoc_rl", device=TEST_DEVICE)
    init_digest = _full_state_digest(lm)
    base_loss = lm.loss(sample_buckets["target"])

    sres = lm.apply_static_shift()
    assert sres.shift_name == "posthoc_rl_ep1"
    assert sres.scale == 1.25
    assert abs(sres.relative_displacement - 0.010950378541509464) < 1e-7
    assert not lm.is_baseline_exact()
    assert lm.loss(sample_buckets["target"]) < base_loss

    raw_res = lm.apply_static_shift(scale=1.0)
    assert abs(raw_res.relative_displacement - 0.008760302794141023) < 1e-7

    lm.reset()
    assert lm.is_baseline_exact()
    assert _full_state_digest(lm) == init_digest
    assert lm.loss(sample_buckets["target"]) == base_loss
