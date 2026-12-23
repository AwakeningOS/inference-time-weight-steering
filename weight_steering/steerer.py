"""High-level SteeredLM harness API: warm-up steering, inference, loss scoring, and exact reset."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Literal, Sequence
import warnings

from huggingface_hub import snapshot_download
from safetensors.torch import load_file as load_safetensors
import torch as t
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from .controller import ControllerFeedback, ControllerMemory, WeightController
from .fused_triton import can_use_triton, fused_move
from .host import HostModel, PROJECTION_ROLES
from .mechanics import BlockGeometry, compute_motion, expand_local_law, norm2, safe

DEFAULT_REPO_ID = "AwakeningOS/inference-time-weight-steering"
STEPS_PER_SET = 8
RECOMMENDED_MAX_SETS = 3
TruncationMode = Literal["error", "left", "right"]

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


@dataclass
class StaticShiftResult:
    """Summary returned by SteeredLM.apply_static_shift() (0 ms per-query adaptation mode)."""

    shift_name: str
    scale: float
    relative_displacement: float


def configure_deterministic_runtime(seed: int | None = None, *, warn_only: bool = False) -> None:
    """Configures PyTorch/CUDA backends (TF32 off, math SDPA only, deterministic ops) to match paper evaluation."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if t.cuda.is_available():
        t.backends.cuda.matmul.allow_tf32 = False
        t.backends.cudnn.allow_tf32 = False
        for name in ("flash", "mem_efficient", "cudnn"):
            fn = getattr(t.backends.cuda, f"enable_{name}_sdp", None)
            if fn is not None:
                fn(False)
        enable_math = getattr(t.backends.cuda, "enable_math_sdp", None)
        if enable_math is not None:
            enable_math(True)
    t.use_deterministic_algorithms(True, warn_only=warn_only)
    if seed is not None:
        t.manual_seed(seed)
        if t.cuda.is_available():
            t.cuda.manual_seed_all(seed)


def _check_finite(x: t.Tensor, label: str) -> None:
    if not t.isfinite(x).all():
        raise FloatingPointError(f"Non-finite tensor detected in {label}.")


def _is_tensor_pair(obj: object) -> bool:
    return (
        isinstance(obj, tuple)
        and len(obj) == 2
        and isinstance(obj[0], t.Tensor)
        and isinstance(obj[1], t.Tensor)
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _round_bf16_copy(host: HostModel) -> HostModel:
    device = next(host.parameters()).device
    copy_host = HostModel.from_config(host.llm.config).to(device).requires_grad_(False).eval()
    copy_host.load_state_dict(host.state_dict(), strict=True)
    for p in copy_host.parameters():
        p.copy_(p.bfloat16())
    return copy_host


class SteeringWorkspace:
    """Dual-buffer FP32 master + BF16-rounded live workspace (stored in FP32 tensors) for the 84 steered projections.

    Tracks and restores the 84 target linear projection matrices (`q, k, v, o, gate, up, down`) and their
    step-history buffers bit-for-bit. Non-target parameters (token embeddings and RMSNorm weights) are never
    modified by steering operations and lie outside workspace reset/inspection scope.
    """

    @t.no_grad()
    def __init__(self, baseline_host: HostModel, use_triton: bool = True):
        self.source = baseline_host
        self.layout = baseline_host.layout
        self.use_triton = use_triton
        self.body = _round_bf16_copy(baseline_host)
        self.original = baseline_host.proj
        self.master = [t.empty_like(w) for w in self.original]
        self.history = [t.zeros_like(w) for w in self.original]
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
        for dst, src, live, hist in zip(self.master, self.original, self.live, self.history, strict=True):
            dst.copy_(src)
            live.copy_(src.bfloat16())
            hist.zero_()
        self.previous = None

    @t.no_grad()
    def snapshot(self) -> dict:
        return dict(
            master=[w.detach().clone() for w in self.master],
            live=[w.detach().clone() for w in self.live],
            history=[w.detach().clone() for w in self.history],
            has_previous=self.previous is not None,
        )

    @t.no_grad()
    def restore(self, snap: dict) -> None:
        for dst, src in zip(self.master, snap["master"], strict=True):
            dst.copy_(src)
        for dst, src in zip(self.live, snap["live"], strict=True):
            dst.copy_(src)
        for dst, src in zip(self.history, snap["history"], strict=True):
            dst.copy_(src)
        self.previous = self.history if snap["has_previous"] else None

    @t.no_grad()
    def is_baseline_exact(self) -> bool:
        for m, src, live, hist in zip(self.master, self.original, self.live, self.history, strict=True):
            if not t.equal(m.view(t.uint8), src.view(t.uint8)):
                return False
            if not t.equal(live.view(t.uint8), src.bfloat16().float().view(t.uint8)):
                return False
            if bool(hist.count_nonzero()):
                return False
        return self.previous is None

    @t.no_grad()
    def relative_displacement(self) -> float:
        cumulative = [
            self.layout.blocks(m - orig, j)
            for j, (m, orig) in enumerate(zip(self.master, self.original, strict=True))
        ]
        total = norm2(cumulative).sqrt() / safe(self.origin_geometry.matrix)
        return float(total.norm())

    @t.no_grad()
    def apply_static_delta(self, deltas: Sequence[t.Tensor], scale: float = 1.0) -> float:
        scale_f = float(scale)
        if not t.isfinite(t.tensor(scale_f)):
            raise ValueError(f"`scale` must be finite, got {scale!r}.")
        if len(deltas) != len(self.original):
            raise ValueError(f"Expected {len(self.original)} role delta tensors, got {len(deltas)}.")
        checked: list[t.Tensor] = []
        for role, orig, d in zip(PROJECTION_ROLES, self.original, deltas, strict=True):
            if not isinstance(d, t.Tensor):
                raise TypeError(f"Static delta for role '{role}' must be a torch.Tensor, got {type(d).__name__}.")
            if tuple(d.shape) != tuple(orig.shape):
                raise ValueError(
                    f"Static delta shape mismatch for role '{role}': expected {tuple(orig.shape)}, got {tuple(d.shape)}."
                )
            d_dev = d.to(device=orig.device, dtype=t.float32)
            _check_finite(d_dev, f"static delta '{role}'")
            nxt = orig + d_dev * scale_f
            _check_finite(nxt, f"merged static weight '{role}'")
            _check_finite(nxt.bfloat16().float(), f"BF16 static weight '{role}'")
            checked.append(nxt)

        for dst, live, hist, nxt in zip(self.master, self.live, self.history, checked, strict=True):
            dst.copy_(nxt)
            live.copy_(nxt.bfloat16())
            hist.zero_()
        self.previous = None
        return self.relative_displacement()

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
        try:
            lm.steer(warmup_passages, sets=1, validation_texts=val_passages)
            out = lm.generate("Question: ...")
        finally:
            lm.reset()  # restores initial inference state bit-for-bit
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
        variant: str = "custom",
    ):
        self.device = next(baseline_host.parameters()).device
        self.baseline_host = baseline_host.eval().requires_grad_(False)
        self.controller = controller.to(self.device).eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.rho_unit = float(rho_unit)
        self.variant = str(variant)
        self.workspace = SteeringWorkspace(self.baseline_host, use_triton=use_triton)
        self._default_anchor = (
            self.encode_batch([DEFAULT_ANCHOR_TEXT])
            if default_anchor_batch is None
            else self._validate_token_batch(default_anchor_batch, "default_anchor_batch")
        )
        self.cumulative_sets = 0
        self.active_static_shift: StaticShiftResult | None = None
        self._memory = ControllerMemory.zero(self.workspace.layout.num_units, self.device)
        self._feedback = ControllerFeedback.empty(self.workspace.layout.num_units, device=self.device)
        self._local_dir: Path | None = None
        self._repo_or_path: str | Path | None = None
        self._revision: str | None = None
        self._verify_sha256: bool = True
        self._ctrl_meta: dict = {}

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str | Path = DEFAULT_REPO_ID,
        *,
        variant: str = "posthoc_rl",
        revision: str | None = None,
        base_revision: str | None = None,
        verify_sha256: bool = True,
        deterministic: bool = False,
        device: str | t.device | None = None,
        use_triton: bool = True,
    ) -> "SteeredLM":
        """Loads the frozen base LM, tokenizer, and trained external controller from Hugging Face or local disk."""
        if deterministic:
            configure_deterministic_runtime()
        if device is None:
            device = "cuda" if t.cuda.is_available() else "cpu"
        device = t.device(device)

        candidate_dir = Path(repo_or_path)
        if candidate_dir.exists():
            local_dir = candidate_dir
        else:
            local_dir = Path(
                snapshot_download(
                    repo_id=str(repo_or_path),
                    revision=revision,
                    allow_patterns=[
                        "*.json",
                        "model.safetensors",
                        "controllers/controllers.json",
                        "controllers/*.safetensors",
                    ],
                )
            )

        meta_path = local_dir / "controllers" / "controllers.json"
        ctrl_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if variant == "posthoc_rl" and variant not in ctrl_meta["variants"]:
            variant = ctrl_meta.get("default_variant", next(iter(ctrl_meta["variants"])))
        if variant not in ctrl_meta["variants"]:
            raise ValueError(f"Unknown variant '{variant}'. Available: {list(ctrl_meta['variants'])}")
        v_info = ctrl_meta["variants"][variant]
        ctrl_path = local_dir / v_info["file"]
        if not ctrl_path.exists():
            raise FileNotFoundError(f"Controller checkpoint not found: {ctrl_path}")

        if verify_sha256:
            expected_sha = str(v_info.get("sha256", "")).strip()
            if not expected_sha:
                raise ValueError(
                    f"Missing 'sha256' checksum for controller variant '{variant}' in {meta_path} "
                    "(pass verify_sha256=False only when loading unverified local checkpoints)."
                )
            actual_sha = _sha256_file(ctrl_path)
            if actual_sha.lower() != expected_sha.lower():
                raise ValueError(
                    f"SHA-256 mismatch for controller '{variant}' ({ctrl_path}): "
                    f"expected {expected_sha}, got {actual_sha}"
                )

        anchor_file = ctrl_meta.get("anchor_file")
        anchor_path = (local_dir / anchor_file) if anchor_file and (local_dir / anchor_file).exists() else None

        if (local_dir / "model.safetensors").exists():
            base_dir = local_dir
        elif "base_model" in ctrl_meta:
            base_ref = Path(ctrl_meta["base_model"])
            if base_ref.exists():
                base_dir = base_ref
            else:
                resolved_base_rev = ctrl_meta.get("base_revision", base_revision)
                base_dir = Path(
                    snapshot_download(
                        repo_id=str(ctrl_meta["base_model"]),
                        revision=resolved_base_rev,
                        allow_patterns=["*.json", "model.safetensors", "controllers/anchor_tokens.safetensors"],
                    )
                )
            if anchor_file and anchor_path is None and (base_dir / anchor_file).exists():
                anchor_path = base_dir / anchor_file
        else:
            raise FileNotFoundError(f"No model.safetensors or base_model reference found in {local_dir}")

        if anchor_file and anchor_path is None:
            raise FileNotFoundError(
                f"Anchor file '{anchor_file}' specified in {meta_path} was not found in {local_dir} or {base_dir}."
            )

        config_path = base_dir / "config.json"
        model_path = base_dir / "model.safetensors"
        tokenizer = AutoTokenizer.from_pretrained(str(base_dir))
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
        if "num_parameters" in v_info:
            actual_params = sum(p.numel() for p in controller.parameters())
            if actual_params != int(v_info["num_parameters"]):
                raise ValueError(
                    f"Controller parameter count mismatch for '{variant}': "
                    f"expected {v_info['num_parameters']}, got {actual_params}"
                )

        anchor_batch = None
        if anchor_path is not None:
            anchor_tensors = load_safetensors(str(anchor_path), device="cpu")
            anchor_batch = (anchor_tensors["x"], anchor_tensors["y"])

        inst = cls(
            host,
            controller,
            tokenizer,
            rho_unit=float(v_info["rho_unit"]),
            use_triton=use_triton,
            default_anchor_batch=anchor_batch,
            variant=variant,
        )
        inst._local_dir = local_dir
        inst._repo_or_path = repo_or_path
        inst._revision = revision
        inst._verify_sha256 = verify_sha256
        inst._ctrl_meta = ctrl_meta
        return inst

    @property
    def model(self) -> LlamaForCausalLM:
        """Returns the active (currently steered or baseline) LlamaForCausalLM instance."""
        return self.workspace.body.llm

    def _validate_token_batch(self, batch: tuple[t.Tensor, t.Tensor], label: str) -> tuple[t.Tensor, t.Tensor]:
        if not _is_tensor_pair(batch):
            raise TypeError(f"`{label}` must be a 2-tuple of torch.Tensor (input_ids, labels).")
        x, y = batch
        if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape:
            raise ValueError(f"`{label}` tensors must be 2D with identical shape, got {x.shape} vs {y.shape}.")
        if x.dtype not in (t.int64, t.int32) or y.dtype not in (t.int64, t.int32):
            raise TypeError(f"`{label}` tensors must have integer token ID dtype, got {x.dtype} and {y.dtype}.")
        if x.shape[0] < 1 or not (1 <= x.shape[1] <= self.baseline_host.max_positions):
            raise ValueError(
                f"`{label}` sequence length {x.shape[1]} must be within [1, {self.baseline_host.max_positions}]."
            )
        vocab_size = int(self.baseline_host.llm.config.vocab_size)
        if bool((x < 0).any() or (x >= vocab_size).any()):
            raise ValueError(f"`{label}` input_ids out of vocabulary range [0, {vocab_size}).")
        valid = y != -100
        if not bool(valid.any()):
            raise ValueError(f"`{label}` contains no valid prediction targets (all labels are -100).")
        if bool((y[valid] < 0).any() or (y[valid] >= vocab_size).any()):
            raise ValueError(f"`{label}` target labels out of vocabulary range [0, {vocab_size}).")
        return x.to(device=self.device, dtype=t.long), y.to(device=self.device, dtype=t.long)

    def encode_sequence(self, text: str, *, truncation: TruncationMode = "right") -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"Expected text string, got {type(text).__name__}.")
        if truncation not in ("error", "left", "right"):
            raise ValueError(f"Invalid truncation mode '{truncation}'. Expected 'error', 'left', or 'right'.")
        bos = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else 1
        eos = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 2
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        max_payload = self.baseline_host.max_positions - 2
        if not ids:
            raise ValueError("Cannot encode an empty text string.")
        if len(ids) > max_payload:
            if truncation == "error":
                raise ValueError(
                    f"Encoded text length ({len(ids)} tokens) exceeds max_positions - 2 ({max_payload})."
                )
            warnings.warn(
                f"Text of {len(ids)} tokens exceeds {max_payload} tokens; applying {truncation} truncation.",
                UserWarning,
                stacklevel=3,
            )
            ids = ids[-max_payload:] if truncation == "left" else ids[:max_payload]
        return [bos, *ids, eos]

    def encode_batch(
        self,
        texts: str | Sequence[str],
        *,
        truncation: TruncationMode = "right",
    ) -> tuple[t.Tensor, t.Tensor]:
        if isinstance(texts, str):
            texts = [texts]
        elif isinstance(texts, Sequence):
            texts = list(texts)
        else:
            raise TypeError(f"Expected str or Sequence[str], got {type(texts).__name__}.")
        if not texts:
            raise ValueError("Text batch cannot be empty.")
        if not all(isinstance(s, str) for s in texts):
            raise TypeError("All elements passed to encode_batch() must be strings.")
        seqs = [self.encode_sequence(s, truncation=truncation) for s in texts]
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 3
        max_len = max(len(s) - 1 for s in seqs)
        x = t.full((len(seqs), max_len), pad_id, dtype=t.long)
        y = t.full((len(seqs), max_len), -100, dtype=t.long)
        for i, s in enumerate(seqs):
            n = len(s) - 1
            x[i, :n] = t.tensor(s[:-1], dtype=t.long)
            y[i, :n] = t.tensor(s[1:], dtype=t.long)
        return x.to(self.device), y.to(self.device)

    def _prepare_step_batches(
        self,
        items: str | tuple[t.Tensor, t.Tensor] | Sequence[str | tuple[t.Tensor, t.Tensor]],
        total_steps: int,
        label: str,
    ) -> list[tuple[t.Tensor, t.Tensor]]:
        if isinstance(items, str) or _is_tensor_pair(items):
            items_list = [items]
        elif isinstance(items, Sequence):
            items_list = list(items)
        else:
            raise TypeError(f"`{label}` must be a string, (x, y) tensor pair, or sequence thereof.")
        if not items_list:
            raise ValueError(f"`{label}` cannot be empty.")

        validated_unique: list[tuple[t.Tensor, t.Tensor]] = []
        limit = min(len(items_list), total_steps)
        for idx in range(limit):
            item = items_list[idx]
            if _is_tensor_pair(item):
                validated_unique.append(self._validate_token_batch(item, f"{label}[{idx}]"))
            elif isinstance(item, str):
                validated_unique.append(self.encode_batch([item]))
            else:
                raise TypeError(
                    f"`{label}[{idx}]` must be a string or a 2-tuple of torch.Tensor, got {type(item).__name__}."
                )
        return [validated_unique[idx % len(validated_unique)] for idx in range(total_steps)]

    @t.no_grad()
    def steer(
        self,
        warmup_texts: str | tuple[t.Tensor, t.Tensor] | Sequence[str | tuple[t.Tensor, t.Tensor]],
        *,
        sets: int = 1,
        validation_texts: str | tuple[t.Tensor, t.Tensor] | Sequence[str | tuple[t.Tensor, t.Tensor]] | None = None,
        anchor_batch: tuple[t.Tensor, t.Tensor] | None = None,
    ) -> SteeringResult:
        """Runs `sets` pre-inference warm-up sets (8 forward-only weight updates per set).

        Recommended usage: episodic reset (`sets=1` followed by `.reset()`) or `apply_static_shift()`, with short
        carry-over limited to `1-2` sets (`> 3` cumulative sets emits a `UserWarning` as non-story utility degrades).
        When `validation_texts` is omitted, `warmup_texts` is cyclic-shifted by 1 step as a convenience fallback;
        pass disjoint `validation_texts` to reproduce the paper's separated validation stream.

        Transactional guarantee: all input batches are validated upfront, and if any runtime or numerical
        exception occurs mid-update, weights, history buffers, controller memory, feedback, and `cumulative_sets`
        are rolled back bit-for-bit to their exact state prior to calling `steer()`.
        """
        if sets < 1:
            raise ValueError("`sets` must be >= 1.")
        total_steps = sets * STEPS_PER_SET
        warm_batches = self._prepare_step_batches(warmup_texts, total_steps, "warmup_texts")
        if validation_texts is not None:
            val_batches = self._prepare_step_batches(validation_texts, total_steps, "validation_texts")
        else:
            # Convenience fallback when separate validation texts are omitted: shift warm-up passages by 1.
            val_batches = list(warm_batches[1:]) + list(warm_batches[:1])

        anchor = (
            self._default_anchor
            if anchor_batch is None
            else self._validate_token_batch(anchor_batch, "anchor_batch")
        )

        if self.cumulative_sets + sets > RECOMMENDED_MAX_SETS:
            warnings.warn(
                f"Cumulative sets ({self.cumulative_sets + sets}) exceeds the 3-set warning threshold "
                "(recommended horizon: 1 set with .reset(), or 1-2 sets short carry-over). "
                "Prolonged carry-over concentrates V/O singular directions; call .reset() to restore baseline.",
                UserWarning,
                stacklevel=2,
            )

        ws_snap = self.workspace.snapshot()
        saved_sets = self.cumulative_sets
        saved_static = self.active_static_shift
        saved_memory = self._memory.clone()
        saved_feedback = self._feedback.clone()

        phi = self.controller.law().draw(None, deterministic=True)
        step_scales: list[float] = []
        val_deltas: list[float] = []
        rel_dist = 0.0

        try:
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
            self.active_static_shift = None
        except BaseException:
            self.workspace.restore(ws_snap)
            self.cumulative_sets = saved_sets
            self.active_static_shift = saved_static
            self._memory = saved_memory
            self._feedback = saved_feedback
            raise

        return SteeringResult(
            sets_applied=sets,
            cumulative_sets=self.cumulative_sets,
            steps_applied=total_steps,
            relative_displacement=rel_dist,
            step_scales=step_scales,
            validation_loss_deltas=val_deltas,
        )

    def _resolve_static_shift_tensors(
        self,
        shift: str | Path | dict[str, t.Tensor] | Sequence[t.Tensor] | None,
        scale: float | None,
    ) -> tuple[str, list[t.Tensor], float]:
        static_reg = self._ctrl_meta.get("static_shifts", {})
        v_info = self._ctrl_meta.get("variants", {}).get(self.variant, {})

        if shift is None:
            default_name = v_info.get("default_static_shift")
            if not default_name:
                raise ValueError(
                    f"No precomputed static shift is registered for variant '{self.variant}'. "
                    f"Available bundled shifts: {list(static_reg)}. Pass `shift=` explicitly or distill one via "
                    "`lm.distill_static_shift(calibration_chains)`."
                )
            shift = default_name

        if isinstance(shift, str) and shift in static_reg:
            s_info = static_reg[shift]
            rel_file = s_info["file"]
            shift_path = (self._local_dir / rel_file) if self._local_dir is not None else None
            if (shift_path is None or not shift_path.exists()) and self._repo_or_path is not None:
                cand_repo = Path(self._repo_or_path)
                if not cand_repo.exists():
                    dl_dir = Path(
                        snapshot_download(
                            repo_id=str(self._repo_or_path),
                            revision=self._revision,
                            allow_patterns=[rel_file],
                        )
                    )
                    shift_path = dl_dir / rel_file
            if shift_path is None or not shift_path.exists():
                raise FileNotFoundError(f"Registered static shift '{shift}' file not found: {rel_file}")
            if self._verify_sha256:
                expected_sha = str(s_info.get("sha256", "")).strip()
                if not expected_sha:
                    raise ValueError(f"Missing 'sha256' checksum for static shift '{shift}'.")
                actual_sha = _sha256_file(shift_path)
                if actual_sha.lower() != expected_sha.lower():
                    raise ValueError(
                        f"SHA-256 mismatch for static shift '{shift}' ({shift_path}): "
                        f"expected {expected_sha}, got {actual_sha}"
                    )
            loaded = load_safetensors(str(shift_path), device="cpu")
            missing = [r for r in PROJECTION_ROLES if r not in loaded]
            if missing:
                raise ValueError(f"Static shift file '{shift_path}' is missing projection role keys: {missing}")
            resolved_scale = float(s_info.get("default_scale", 1.0) if scale is None else scale)
            return shift, [loaded[r] for r in PROJECTION_ROLES], resolved_scale

        if isinstance(shift, (str, Path)):
            shift_path = Path(shift)
            if not shift_path.exists():
                raise FileNotFoundError(
                    f"Static shift '{shift}' is neither a registered shift name ({list(static_reg)}) "
                    "nor an existing file path."
                )
            loaded = load_safetensors(str(shift_path), device="cpu")
            missing = [r for r in PROJECTION_ROLES if r not in loaded]
            if missing:
                raise ValueError(f"Static shift file '{shift_path}' is missing projection role keys: {missing}")
            return shift_path.stem, [loaded[r] for r in PROJECTION_ROLES], float(1.0 if scale is None else scale)

        if isinstance(shift, dict):
            missing = [r for r in PROJECTION_ROLES if r not in shift]
            if missing:
                raise ValueError(f"Static shift dict is missing projection role keys: {missing}")
            return "custom_dict", [shift[r] for r in PROJECTION_ROLES], float(1.0 if scale is None else scale)

        if isinstance(shift, Sequence):
            return "custom_sequence", list(shift), float(1.0 if scale is None else scale)

        raise TypeError(
            f"`shift` must be None, a shift name, a .safetensors path, a role->Tensor dict, or a 7-Tensor sequence; "
            f"got {type(shift).__name__}."
        )

    @t.no_grad()
    def apply_static_shift(
        self,
        shift: str | Path | dict[str, t.Tensor] | Sequence[t.Tensor] | None = None,
        *,
        scale: float | None = None,
    ) -> StaticShiftResult:
        """Applies a precomputed static weight displacement `W_0 + scale * DeltaW` (`0 ms` per-query adaptation cost).

        Timing note (RTX 3090): once applied, queries incur zero adaptation passes (`0 ms/query`). The one-time
        application itself takes `~1.41 ms` (`+72.0 MiB`) for GPU-resident FP32 tensor folding alone, `~12.5 ms`
        when passing a GPU tensor dict, and `~120.5 ms` (`+960.1 MiB` peak transient snapshot) when verifying
        SHA-256, loading from local disk, checking finiteness, and updating BF16-rounded live buffers.

        Registered bundled shifts default to their calibrated `default_scale` (`1.25` for `posthoc_rl_ep1`),
        whereas custom files/dicts default to `1.0` (re-calibrate `scale` on held-out calibration data for new
        controllers rather than reusing `1.25`). Always composes from exact baseline `W_0` and rolls back
        bit-for-bit on any validation or checksum error. Call `.reset()` to return to `W_0`.
        """
        ws_snap = self.workspace.snapshot()
        saved_sets = self.cumulative_sets
        saved_static = self.active_static_shift
        saved_memory = self._memory.clone()
        saved_feedback = self._feedback.clone()
        try:
            name, deltas, resolved_scale = self._resolve_static_shift_tensors(shift, scale)
            rel_dist = self.workspace.apply_static_delta(deltas, scale=resolved_scale)
            self.cumulative_sets = 0
            self._memory = ControllerMemory.zero(self.workspace.layout.num_units, self.device)
            self._feedback = ControllerFeedback.empty(self.workspace.layout.num_units, device=self.device)
            res = StaticShiftResult(shift_name=name, scale=resolved_scale, relative_displacement=rel_dist)
            self.active_static_shift = res
            return res
        except BaseException:
            self.workspace.restore(ws_snap)
            self.cumulative_sets = saved_sets
            self.active_static_shift = saved_static
            self._memory = saved_memory
            self._feedback = saved_feedback
            raise

    @t.no_grad()
    def distill_static_shift(
        self,
        calibration_chains: Sequence[str | tuple[t.Tensor, t.Tensor] | Sequence[str | tuple[t.Tensor, t.Tensor]]],
        *,
        sets: int = 1,
        validation_chains: Sequence[str | tuple[t.Tensor, t.Tensor] | Sequence[str | tuple[t.Tensor, t.Tensor]] | None]
        | None = None,
    ) -> dict[str, t.Tensor]:
        """Distills an offline static weight shift `DeltaW` by averaging `sets`-set displacements across calibration chains.

        Pass explicit disjoint `validation_chains` to match the paper's separated validation protocol, and calibrate
        the static multiplier `scale` on calibration data when distilling from a newly trained controller.
        Leaves the current `SteeredLM` weights, history buffers, and controller state untouched upon return.
        """
        if not isinstance(calibration_chains, Sequence) or isinstance(calibration_chains, str) or not calibration_chains:
            raise ValueError("`calibration_chains` must be a non-empty sequence of warm-up chains.")
        if validation_chains is not None and len(validation_chains) != len(calibration_chains):
            raise ValueError("`validation_chains` must match `len(calibration_chains)` when provided.")

        ws_snap = self.workspace.snapshot()
        saved_sets = self.cumulative_sets
        saved_static = self.active_static_shift
        saved_memory = self._memory.clone()
        saved_feedback = self._feedback.clone()

        acc = [t.zeros_like(orig, dtype=t.float64) for orig in self.workspace.original]
        try:
            for idx, chain_warm in enumerate(calibration_chains):
                self.reset()
                chain_val = None if validation_chains is None else validation_chains[idx]
                self.steer(chain_warm, sets=sets, validation_texts=chain_val)
                for a_buf, m, orig in zip(acc, self.workspace.master, self.workspace.original, strict=True):
                    a_buf.add_((m - orig).double())
            n = float(len(calibration_chains))
            return {
                role: a_buf.div(n).float().detach().cpu().contiguous()
                for role, a_buf in zip(PROJECTION_ROLES, acc, strict=True)
            }
        finally:
            self.workspace.restore(ws_snap)
            self.cumulative_sets = saved_sets
            self.active_static_shift = saved_static
            self._memory = saved_memory
            self._feedback = saved_feedback

    @t.no_grad()
    def loss(self, texts: str | Sequence[str] | tuple[t.Tensor, t.Tensor]) -> float:
        """Evaluates cross-entropy loss (nats/token) on one or more texts (or an `(x, y)` tensor pair)."""
        batch = (
            self._validate_token_batch(texts, "texts")
            if _is_tensor_pair(texts)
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
        truncation: TruncationMode = "error",
    ) -> str:
        """Generates text with static active weights (no weight updates occur during token generation).

        Args:
            prompt: Input prompt string.
            max_new_tokens: Maximum tokens to generate (`1 <= max_new_tokens < max_positions`).
            temperature: Sampling temperature (`0.0` for greedy decoding).
            top_p: Nucleus sampling threshold when `temperature > 0`.
            truncation: How to handle prompts exceeding `max_positions - max_new_tokens`:
                - `"error"` (default): raises `ValueError` so trailing questions are never silently dropped.
                - `"left"`: keeps BOS + the most recent tokens (preserving trailing questions) and emits a warning.
                - `"right"`: keeps BOS + the leading tokens and emits a warning.
        """
        if not isinstance(prompt, str):
            raise TypeError(f"`prompt` must be a string, got {type(prompt).__name__}.")
        if truncation not in ("error", "left", "right"):
            raise ValueError(f"Invalid truncation mode '{truncation}'. Expected 'error', 'left', or 'right'.")
        max_pos = self.baseline_host.max_positions
        if max_new_tokens < 1 or max_new_tokens >= max_pos:
            raise ValueError(f"`max_new_tokens` ({max_new_tokens}) must be in [1, {max_pos - 1}].")

        bos = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else 1
        eos = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 2
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 3
        raw_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        max_prompt = max_pos - max_new_tokens
        max_raw = max_prompt - 1  # reserve 1 slot for leading BOS token

        if len(raw_ids) > max_raw:
            if truncation == "error":
                raise ValueError(
                    f"Prompt length ({len(raw_ids) + 1} tokens incl. BOS) + max_new_tokens ({max_new_tokens}) "
                    f"exceeds model max_positions ({max_pos}). Reduce `max_new_tokens` or pass "
                    "`truncation='left'` (keeps trailing question) / `truncation='right'`."
                )
            warnings.warn(
                f"Prompt length ({len(raw_ids) + 1} tokens incl. BOS) exceeds budget ({max_prompt}) for "
                f"max_new_tokens={max_new_tokens}; applying '{truncation}' truncation.",
                UserWarning,
                stacklevel=2,
            )
            if max_raw <= 0:
                raw_ids = []
            elif truncation == "left":
                raw_ids = raw_ids[-max_raw:]
            else:
                raw_ids = raw_ids[:max_raw]

        ids = [bos, *raw_ids]
        input_ids = t.tensor([ids], dtype=t.long, device=self.device)
        attention_mask = t.ones_like(input_ids)

        do_sample = temperature > 0.0
        gen_kwargs = dict(
            max_new_tokens=min(max_new_tokens, max_pos - input_ids.shape[1]),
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
        """Restores all 84 steered projection matrices, history buffers, and controller state bit-for-bit to initial baseline.

        Note: non-target parameters outside the 84 steered projections (e.g., embeddings and RMSNorm weights)
        are never modified by `SteeredLM` and are not managed by `reset()`.
        """
        self.workspace.reset()
        self.cumulative_sets = 0
        self.active_static_shift = None
        self._memory = ControllerMemory.zero(self.workspace.layout.num_units, self.device)
        self._feedback = ControllerFeedback.empty(self.workspace.layout.num_units, device=self.device)

    @t.no_grad()
    def is_baseline_exact(self) -> bool:
        """Returns True when all 84 steered FP32 master/BF16 live matrices, history buffers, and controller states match initial baseline."""
        memory_zero = (
            bool((self._memory.local == 0).all())
            and bool((self._memory.whole == 0).all())
            and bool((self._memory.temp == 0).all())
        )
        feedback_zero = (
            bool((self._feedback.rows == 0).all())
            and self._feedback.last_val_delta == 0.0
            and not self._feedback.has_val_delta
            and not self._feedback.written
            and self._feedback.decision == -1
        )
        return (
            self.workspace.is_baseline_exact()
            and self.cumulative_sets == 0
            and self.active_static_shift is None
            and memory_zero
            and feedback_zero
        )
