"""High-level SteeredLM harness API: warm-up steering, inference, loss scoring, and exact reset."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence
import warnings

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors
import torch as t
import torch.nn.functional as F
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from .controller import ControllerFeedback, ControllerMemory, WeightController
from .fused_triton import can_use_triton, fused_move
from .host import HostModel
from .mechanics import BlockGeometry, compute_motion, expand_local_law, norm2, safe

DEFAULT_REPO_ID = "AwakeningOS/inference-time-weight-steering"
STEPS_PER_SET = 8
RECOMMENDED_MAX_SETS = 3

DEFAULT_ANCHOR_TEXT = (
    "In an isolated physical system, conservation laws constrain how energy and momentum "
    "redistribute across interacting degrees of freedom. When a small external force perturbs "
    "an equilibrium state, linear response theory relates the resulting displacement to the "
    "system's internal susceptibility and relaxation time scales."
)


@dataclass
class SteeringResult:
    """Summary returned by SteeredLM.steer()."""

    sets_applied: int
    cumulative_sets: int
    steps_applied: int
    relative_displacement: float
    step_scales: list[float]
    validation_loss_deltas: list[float]


def _check_finite(x: t.Tensor, label: str) -> None:
    if not t.isfinite(x).all():
        raise FloatingPointError(f"Non-finite tensor detected in {label}.")


def _round_bf16_copy(host: HostModel) -> HostModel:
    device = next(host.parameters()).device
    copy_host = HostModel.from_config(host.llm.config).to(device).requires_grad_(False).eval()
    copy_host.load_state_dict(host.state_dict(), strict=True)
    for p in copy_host.parameters():
        p.copy_(p.bfloat16())
    return copy_host


class SteeringWorkspace:
    """Dual-buffer FP32 master + BF16-rounded live workspace with bit-exact reset to W_0."""

    @t.no_grad()
    def __init__(self, baseline_host: HostModel, use_triton: bool = True):
        self.source = baseline_host
        self.layout = baseline_host.layout
        self.use_triton = use_triton
        self.body = _round_bf16_copy(baseline_host)
        self.original = baseline_host.proj
        self.master = [t.empty_like(w) for w in self.original]
        self.history = [t.empty_like(w) for w in self.original]
        self.live = self.body.proj
        for projections, group in zip(self.live, self.body.groups(), strict=True):
            for matrix, layer in zip(projections, group, strict=True):
                layer.weight.set_(matrix)
        self.device = self.original[0].device
        self.origin_geometry = BlockGeometry.of(self.original, self.layout)
        self.previous = None
        self.reset()

    @t.no_grad()
    def reset(self) -> None:
        for dst, src, live in zip(self.master, self.original, self.live, strict=True):
            dst.copy_(src)
            live.copy_(src.bfloat16())
        self.previous = None

    @t.no_grad()
    def is_baseline_exact(self) -> bool:
        for m, src, live in zip(self.master, self.original, self.live, strict=True):
            if not t.equal(m.view(t.uint8), src.view(t.uint8)):
                return False
            if not t.equal(live.view(t.uint8), src.bfloat16().float().view(t.uint8)):
                return False
        return self.previous is None

    @t.no_grad()
    def reference_move(self, phi: t.Tensor, a: t.Tensor, c: t.Tensor, r: t.Tensor, senses, rho_unit: float):
        geo = BlockGeometry.of(self.master, self.layout)
        v = expand_local_law(
            self.layout,
            phi.float(),
            a.float(),
            self.master,
            senses,
            self.previous,
            self.original,
        )
        dw, centered, g, rho, length = compute_motion(v, geo, c, r[0], rho_unit)
        _check_finite(length, "local update norm")
        _check_finite(rho, "step scale")
        prev, residual, changed, cumulative = [], [], [], []
        for j, (w, planned, dst) in enumerate(zip(self.master, dw, self.live, strict=True)):
            nxt = (w.double() + planned).float()
            rounded = nxt.bfloat16().float()
            _check_finite(rounded, "BF16 weight write")
            prev.append(self.history[j].copy_(nxt - w))
            residual.append(self.layout.blocks(prev[-1].double() - planned, j))
            changed.append(self.layout.blocks(w.bfloat16().float() != rounded, j).float().mean((1, 2)))
            cumulative.append(self.layout.blocks(nxt - self.original[j], j))
            dst.copy_(rounded)
            w.copy_(nxt)
        actual = norm2([self.layout.blocks(z, j) for j, z in enumerate(prev)]).sqrt() / safe(geo.matrix)
        error = norm2(residual).sqrt() / safe(geo.matrix)
        total = norm2(cumulative).sqrt() / safe(self.origin_geometry.matrix)
        fraction = t.cat(changed)
        return centered, g, rho, length, actual, error, total, fraction

    @t.no_grad()
    def anchor_response(self, anchor_batch: tuple[t.Tensor, t.Tensor]) -> list[t.Tensor]:
        x, y = anchor_batch
        with t.autocast(x.device.type, dtype=t.bfloat16, enabled=x.is_cuda, cache_enabled=False):
            _, signals = self.body(x, capture=True, hidden_only=True)
        mask = y != -100
        if not mask.any():
            raise ValueError("Anchor batch has no valid tokens.")
        ix = mask.flatten().nonzero().flatten()
        return [
            t.stack([y_act.flatten(0, 1).index_select(0, ix) for _, y_act in group]).float()
            for group in signals
        ]

    @t.no_grad()
    def anchor_shift(self, before: list[t.Tensor], after: list[t.Tensor]) -> t.Tensor:
        parts = []
        H = self.layout.num_heads
        for j, (a, b) in enumerate(zip(before, after, strict=True)):
            x = (a - b).double()
            if j < 3:
                x = self.layout.blocks(x.transpose(1, 2), j)
            val = x.square().mean((1, 2)).sqrt()
            parts.append(val.repeat_interleave(H) if j == 3 else val)
        return t.cat(parts)

    @t.no_grad()
    def step(
        self,
        phi: t.Tensor,
        dist,
        sample: tuple[t.Tensor, t.Tensor, t.Tensor],
        senses,
        anchor_batch: tuple[t.Tensor, t.Tensor],
        val_batch: tuple[t.Tensor, t.Tensor] | None,
        rho_unit: float,
    ):
        a, c, r = sample
        pre_val = self.body.loss(val_batch)[0] if val_batch is not None else None
        if pre_val is not None:
            _check_finite(pre_val, "validation loss (before)")
        before_anchor = self.anchor_response(anchor_batch)

        if self.use_triton and can_use_triton(self.layout, self.device):
            result = fused_move(self, phi, a, c, r, senses, rho_unit)
            _check_finite(t.cat([z.reshape(-1) for z in result]), "fused weight write")
        else:
            result = self.reference_move(phi, a, c, r, senses, rho_unit)

        centered, g, rho, length, actual, error, total, fraction = result
        self.previous = self.history
        shift = self.anchor_shift(before_anchor, self.anchor_response(anchor_batch))
        post_val = self.body.loss(val_batch)[0] if val_batch is not None else None
        if post_val is not None:
            _check_finite(post_val, "validation loss (after)")
        val_delta = float(pre_val - post_val) if post_val is not None else 0.0
        rows = t.stack(
            (
                a,
                centered,
                r.expand_as(a),
                g,
                rho * g,
                actual,
                error,
                fraction,
                total,
                shift,
                dist.a.log,
                dist.c.log,
                dist.r.log.expand_as(a),
            ),
            1,
        ).float()
        _check_finite(rows, "feedback rows")
        feedback = ControllerFeedback(rows, val_delta, val_batch is not None, True, 0)
        details = dict(
            rho=float(rho),
            relative_step=float(actual.norm()),
            cumulative_distance=float(total.norm()),
            val_delta=val_delta,
        )
        return feedback, details


class SteeredLM:
    """User-facing wrapper combining a frozen Transformer LM with its external weight controller.

    Typical usage:
        lm = SteeredLM.from_pretrained("AwakeningOS/inference-time-weight-steering")
        lm.steer(warmup_passages, sets=2)   # 1-3 warm-up sets before target inference
        out = lm.generate("Question: ...")  # normal inference on steered weights
        lm.reset()                          # instant 100% bit-exact restoration to W_0
    """

    def __init__(
        self,
        baseline_host: HostModel,
        controller: WeightController,
        tokenizer,
        *,
        rho_unit: float = 0.0015,
        use_triton: bool = True,
        default_anchor_batch: tuple[t.Tensor, t.Tensor] | None = None,
    ):
        self.device = next(baseline_host.parameters()).device
        self.baseline_host = baseline_host.eval().requires_grad_(False)
        self.controller = controller.to(self.device).eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.rho_unit = float(rho_unit)
        self.workspace = SteeringWorkspace(self.baseline_host, use_triton=use_triton)
        self._default_anchor = (
            self.encode_batch([DEFAULT_ANCHOR_TEXT])
            if default_anchor_batch is None
            else (default_anchor_batch[0].to(self.device), default_anchor_batch[1].to(self.device))
        )
        self.cumulative_sets = 0
        self._memory = ControllerMemory.zero(self.workspace.layout.num_units, self.device)
        self._feedback = ControllerFeedback.empty(self.workspace.layout.num_units, device=self.device)

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str | Path = DEFAULT_REPO_ID,
        *,
        variant: str = "posthoc_rl",
        device: str | t.device | None = None,
        use_triton: bool = True,
    ) -> "SteeredLM":
        """Loads the frozen base LM, tokenizer, and trained external controller from Hugging Face or local disk."""
        if device is None:
            device = "cuda" if t.cuda.is_available() else "cpu"
        device = t.device(device)

        local_dir = Path(repo_or_path)
        if local_dir.exists():
            meta_path = local_dir / "controllers" / "controllers.json"
            ctrl_meta = json.loads(meta_path.read_text())
            if variant == "posthoc_rl" and variant not in ctrl_meta["variants"]:
                variant = ctrl_meta.get("default_variant", next(iter(ctrl_meta["variants"])))
            if variant not in ctrl_meta["variants"]:
                raise ValueError(f"Unknown variant '{variant}'. Available: {list(ctrl_meta['variants'])}")
            v_info = ctrl_meta["variants"][variant]
            ctrl_path = local_dir / v_info["file"]
            anchor_file = ctrl_meta.get("anchor_file")
            anchor_path = (local_dir / anchor_file) if anchor_file and (local_dir / anchor_file).exists() else None

            if (local_dir / "model.safetensors").exists():
                config_path = local_dir / "config.json"
                model_path = local_dir / "model.safetensors"
                tok_source = str(local_dir)
            elif "base_model" in ctrl_meta:
                base_ref = Path(ctrl_meta["base_model"])
                if base_ref.exists():
                    config_path = base_ref / "config.json"
                    model_path = base_ref / "model.safetensors"
                    tok_source = str(base_ref)
                else:
                    base_id = str(ctrl_meta["base_model"])
                    config_path = Path(hf_hub_download(base_id, "config.json"))
                    model_path = Path(hf_hub_download(base_id, "model.safetensors"))
                    tok_source = base_id
            else:
                raise FileNotFoundError(f"No model.safetensors or base_model reference found in {local_dir}")
        else:
            repo_id = str(repo_or_path)
            config_path = Path(hf_hub_download(repo_id, "config.json"))
            model_path = Path(hf_hub_download(repo_id, "model.safetensors"))
            meta_path = Path(hf_hub_download(repo_id, "controllers/controllers.json"))
            tok_source = repo_id
            ctrl_meta = json.loads(meta_path.read_text())
            if variant not in ctrl_meta["variants"]:
                raise ValueError(f"Unknown variant '{variant}'. Available: {list(ctrl_meta['variants'])}")
            v_info = ctrl_meta["variants"][variant]
            ctrl_path = Path(hf_hub_download(repo_id, v_info["file"]))
            anchor_file = ctrl_meta.get("anchor_file")
            anchor_path = Path(hf_hub_download(repo_id, anchor_file)) if anchor_file else None

        tokenizer = AutoTokenizer.from_pretrained(tok_source)
        cfg = LlamaConfig.from_json_file(str(config_path))
        host = HostModel.from_config(cfg)
        lm_state = load_safetensors(str(model_path), device="cpu")
        if "lm_head.weight" not in lm_state and "model.embed_tokens.weight" in lm_state:
            lm_state["lm_head.weight"] = lm_state["model.embed_tokens.weight"]
        host.llm.load_state_dict(lm_state, strict=True)
        host = host.to(device).eval().requires_grad_(False)

        controller = WeightController(host.layout)
        ctrl_state = load_safetensors(str(ctrl_path), device="cpu")
        controller.load_state_dict(ctrl_state, strict=True)

        anchor_batch = None
        if anchor_path is not None:
            anchor_tensors = load_safetensors(str(anchor_path), device="cpu")
            anchor_batch = (anchor_tensors["x"], anchor_tensors["y"])

        return cls(
            host,
            controller,
            tokenizer,
            rho_unit=float(v_info["rho_unit"]),
            use_triton=use_triton,
            default_anchor_batch=anchor_batch,
        )

    @property
    def model(self) -> LlamaForCausalLM:
        """Returns the active (currently steered or baseline) LlamaForCausalLM instance."""
        return self.workspace.body.llm

    def encode_sequence(self, text: str) -> list[int]:
        bos = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else 1
        eos = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 2
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        max_payload = self.baseline_host.max_positions - 2
        if not ids:
            raise ValueError("Cannot encode an empty text string.")
        ids = ids[:max_payload]
        return [bos, *ids, eos]

    def encode_batch(self, texts: Sequence[str]) -> tuple[t.Tensor, t.Tensor]:
        if isinstance(texts, str):
            texts = [texts]
        seqs = [self.encode_sequence(s) for s in texts]
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 3
        max_len = max(len(s) - 1 for s in seqs)
        x = t.full((len(seqs), max_len), pad_id, dtype=t.long)
        y = t.full((len(seqs), max_len), -100, dtype=t.long)
        for i, s in enumerate(seqs):
            n = len(s) - 1
            x[i, :n] = t.tensor(s[:-1], dtype=t.long)
            y[i, :n] = t.tensor(s[1:], dtype=t.long)
        return x.to(self.device), y.to(self.device)

    def _prepare_step_batches(self, items: Sequence[str | tuple[t.Tensor, t.Tensor]], total_steps: int):
        if isinstance(items, str):
            items = [items]
        if not items:
            raise ValueError("Warm-up input list cannot be empty.")
        batches = []
        for idx in range(total_steps):
            item = items[idx % len(items)]
            if isinstance(item, tuple):
                batches.append((item[0].to(self.device), item[1].to(self.device)))
            else:
                batches.append(self.encode_batch([item]))
        return batches

    @t.no_grad()
    def steer(
        self,
        warmup_texts: Sequence[str | tuple[t.Tensor, t.Tensor]],
        *,
        sets: int = 1,
        validation_texts: Sequence[str | tuple[t.Tensor, t.Tensor]] | None = None,
        anchor_batch: tuple[t.Tensor, t.Tensor] | None = None,
    ) -> SteeringResult:
        """Runs `sets` pre-inference warm-up sets (8 forward-only weight updates per set).

        Recommended dose: 1 to 3 sets followed by target inference and `reset()`.
        """
        if sets < 1:
            raise ValueError("`sets` must be >= 1.")
        if self.cumulative_sets + sets > RECOMMENDED_MAX_SETS:
            warnings.warn(
                f"Cumulative sets ({self.cumulative_sets + sets}) exceeds the recommended 1-3 set window. "
                "Prolonged carry-over over-accumulates V/O directions; call .reset() to restore baseline.",
                UserWarning,
                stacklevel=2,
            )

        total_steps = sets * STEPS_PER_SET
        warm_batches = self._prepare_step_batches(warmup_texts, total_steps)
        if validation_texts is not None:
            val_batches = self._prepare_step_batches(validation_texts, total_steps)
        else:
            # Use shifted warm-up passages as forward validation feedback when separate passages are omitted.
            shifted = list(warm_batches[1:]) + list(warm_batches[:1])
            val_batches = shifted

        anchor = (
            self._default_anchor
            if anchor_batch is None
            else (anchor_batch[0].to(self.device), anchor_batch[1].to(self.device))
        )
        phi = self.controller.law().draw(None, deterministic=True)
        step_scales: list[float] = []
        val_deltas: list[float] = []
        rel_dist = 0.0

        for s in range(sets):
            for j in range(STEPS_PER_SET):
                idx = s * STEPS_PER_SET + j
                ce, senses = self.workspace.body.loss(warm_batches[idx], capture=True)
                _check_finite(ce, "warm-up forward loss")
                _check_finite(senses.summary, "sensory summary")
                obs = self._feedback.observe(
                    senses.summary,
                    (STEPS_PER_SET - j) / STEPS_PER_SET,
                    self.workspace.layout,
                )
                dist, nxt_mem = self.controller.plan(obs, self._memory)
                sample = tuple(d.draw(None, deterministic=True) for d in dist.groups())
                self._feedback, details = self.workspace.step(
                    phi,
                    dist,
                    sample,
                    senses,
                    anchor,
                    val_batches[idx],
                    self.rho_unit,
                )
                self._memory = nxt_mem
                step_scales.append(details["rho"])
                val_deltas.append(details["val_delta"])
                rel_dist = details["cumulative_distance"]
            self.cumulative_sets += 1

        return SteeringResult(
            sets_applied=sets,
            cumulative_sets=self.cumulative_sets,
            steps_applied=total_steps,
            relative_displacement=rel_dist,
            step_scales=step_scales,
            validation_loss_deltas=val_deltas,
        )

    @t.no_grad()
    def loss(self, texts: str | Sequence[str] | tuple[t.Tensor, t.Tensor]) -> float:
        """Evaluates cross-entropy loss (nats/token) on one or more texts using the active weights."""
        batch = (
            (texts[0].to(self.device), texts[1].to(self.device))
            if isinstance(texts, tuple)
            else self.encode_batch([texts] if isinstance(texts, str) else texts)
        )
        ce, _ = self.workspace.body.loss(batch, capture=False)
        return float(ce)

    @t.no_grad()
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> str:
        """Generates text with static active weights (no weight updates occur during token generation)."""
        bos = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else 1
        eos = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 2
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 3
        ids = [bos, *self.tokenizer.encode(prompt, add_special_tokens=False)]
        max_prompt = max(1, self.baseline_host.max_positions - max_new_tokens)
        input_ids = t.tensor([ids[:max_prompt]], dtype=t.long, device=self.device)
        attention_mask = t.ones_like(input_ids)

        do_sample = temperature > 0.0
        gen_kwargs = dict(
            max_new_tokens=min(max_new_tokens, self.baseline_host.max_positions - input_ids.shape[1]),
            do_sample=do_sample,
            eos_token_id=eos,
            pad_token_id=pad,
            use_cache=True,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        with t.autocast(self.device.type, dtype=t.bfloat16, enabled=self.device.type == "cuda", cache_enabled=False):
            out = self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
        new_tokens = out[0, input_ids.shape[1] :].tolist()
        if eos in new_tokens:
            new_tokens = new_tokens[: new_tokens.index(eos)]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    @t.no_grad()
    def reset(self) -> None:
        """Snaps all 84 weight matrices and controller memory back to 100% bit-exact baseline W_0."""
        self.workspace.reset()
        self.cumulative_sets = 0
        self._memory = ControllerMemory.zero(self.workspace.layout.num_units, self.device)
        self._feedback = ControllerFeedback.empty(self.workspace.layout.num_units, device=self.device)

    @t.no_grad()
    def is_baseline_exact(self) -> bool:
        """Returns True when all active and master weights match the initial frozen weights bit-for-bit."""
        return self.workspace.is_baseline_exact() and self.cumulative_sets == 0
