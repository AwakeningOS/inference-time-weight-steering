"""Host Transformer wrapper and forward-pass sensory signal extraction."""

from dataclasses import dataclass
import torch as t
from torch import nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

PROJECTION_ROLES = ("q", "k", "v", "o", "gate", "up", "down")
SENSORY_DIM = 7 + 3 + 10


def rms(z: t.Tensor, dim=-1) -> t.Tensor:
    return z.square().mean(dim).sqrt()


@dataclass(frozen=True)
class BlockLayout:
    """Maps the 7 projection roles across layers and attention heads into addressable motor blocks."""

    num_layers: int = 12
    num_heads: int = 8

    @property
    def counts(self) -> tuple[int, ...]:
        return (self.num_heads,) * 4 + (1,) * 3

    @property
    def num_matrices(self) -> int:
        return 7 * self.num_layers

    @property
    def num_units(self) -> int:
        return self.num_layers * sum(self.counts)

    @property
    def matrix_index(self) -> t.Tensor:
        return t.arange(self.num_matrices).repeat_interleave(
            t.tensor(self.counts).repeat_interleave(self.num_layers)
        )

    @property
    def role_index(self) -> t.Tensor:
        return self.matrix_index // self.num_layers

    @property
    def depth_index(self) -> t.Tensor:
        return self.matrix_index % self.num_layers

    def by_matrix(self, x: t.Tensor) -> t.Tensor:
        if x.is_cuda and self.num_layers == 12 and self.num_heads == 8:
            return t.cat((x[:384].reshape(48, 8, *x.shape[1:]).sum(1), x[384:]))
        idx = self.matrix_index.to(x.device)
        return x.new_zeros((self.num_matrices,) + x.shape[1:]).index_add(0, idx, x)

    def pool(self, x: t.Tensor) -> t.Tensor:
        return (self.by_matrix(x) / self.by_matrix(t.ones_like(x[:, :1]))).mean(0)

    def blocks(self, w: t.Tensor, role: int) -> t.Tensor:
        layers, out_dim, in_dim = w.shape
        h = self.counts[role]
        if role == 3:
            return (
                w.reshape(layers, out_dim, h, in_dim // h)
                .transpose(1, 2)
                .reshape(layers * h, out_dim, in_dim // h)
            )
        return w.reshape(layers * h, out_dim // h, in_dim)

    def assemble(self, parts: t.Tensor, role: int) -> t.Tensor:
        _, out_dim, in_dim = parts.shape
        if role == 3:
            return (
                parts.reshape(self.num_layers, self.num_heads, out_dim, in_dim)
                .transpose(1, 2)
                .reshape(self.num_layers, out_dim, -1)
            )
        return parts.reshape(self.num_layers, -1, in_dim)

    def split_units(self, x: t.Tensor) -> tuple[t.Tensor, ...]:
        return x.split([n * self.num_layers for n in self.counts])


@dataclass
class SensorySignals:
    summary: t.Tensor
    signals: list


class HostModel(nn.Module):
    """Wraps a frozen LlamaForCausalLM to capture forward-pass activations and apply weight steering."""

    def __init__(self, llm: LlamaForCausalLM):
        super().__init__()
        cfg = llm.config
        if getattr(cfg, "num_key_value_heads", cfg.num_attention_heads) != cfg.num_attention_heads:
            raise ValueError(
                "HostModel currently requires standard multi-head attention "
                "(num_key_value_heads == num_attention_heads)."
            )
        self.llm = llm
        self.max_positions = int(getattr(cfg, "max_position_embeddings", 512))
        self.layout = BlockLayout(
            num_layers=int(cfg.num_hidden_layers),
            num_heads=int(cfg.num_attention_heads),
        )

    @classmethod
    def from_config(cls, config: LlamaConfig) -> "HostModel":
        cfg = LlamaConfig.from_dict(config.to_dict())
        cfg.use_cache = False
        cfg._attn_implementation = "sdpa"
        llm = LlamaForCausalLM(cfg)
        return cls(llm)

    def groups(self) -> list[list[nn.Linear]]:
        return [
            [
                getattr(layer.self_attn if j < 4 else layer.mlp, role + "_proj")
                for layer in self.llm.model.layers
            ]
            for j, role in enumerate(PROJECTION_ROLES)
        ]

    @property
    def proj(self) -> list[t.Tensor]:
        return [t.stack([m.weight.detach() for m in group]) for group in self.groups()]

    def iter_weights(self):
        for group in self.groups():
            yield t.stack([m.weight.detach() for m in group])

    def gradients(self, ce: t.Tensor) -> list[t.Tensor]:
        L = self.layout.num_layers
        M = self.layout.num_matrices
        grads = t.autograd.grad(ce, [m.weight for group in self.groups() for m in group])
        return [t.stack(grads[i : i + L]) for i in range(0, M, L)]

    def forward(self, x: t.Tensor, capture: bool = False, hidden_only: bool = False):
        if not 1 <= x.shape[1] <= self.max_positions:
            raise ValueError(f"Sequence length {x.shape[1]} exceeds max_positions={self.max_positions}")
        if not capture:
            return self.llm(x, use_cache=False).logits, None
        cache = {}

        def hook(layer, args, y):
            cache[layer] = (args[0].detach(), y.detach())

        groups = self.groups()
        handles = [m.register_forward_hook(hook) for g in groups for m in g]
        try:
            out = self.llm.model(x, use_cache=False) if hidden_only else self.llm(x, use_cache=False).logits
        finally:
            for h in handles:
                h.remove()
        return out, [[cache[m] for m in g] for g in groups]

    def loss(self, batch: tuple[t.Tensor, t.Tensor], capture: bool = False):
        x, y = batch
        with t.autocast(x.device.type, dtype=t.bfloat16, enabled=x.is_cuda, cache_enabled=False):
            logits, signals = self(x, capture=capture)
            per_token = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
            ce = per_token.sum() / (y != -100).sum()
        z = extract_sensory(self, logits.detach(), y, signals, per_token.detach()) if capture else None
        return ce, z


@t.no_grad()
def extract_sensory(
    host: HostModel,
    logits: t.Tensor,
    y: t.Tensor,
    signals: list,
    ce: t.Tensor,
) -> SensorySignals:
    """Computes forward-only block summaries and normalized pre/post-synaptic signals."""
    valid = y != -100
    if not valid.any():
        raise ValueError("Batch contains no valid prediction targets.")
    layout = host.layout
    L = layout.num_layers
    H = layout.num_heads
    emb = host.llm.lm_head.weight
    err = ce.view_as(y)[valid].log1p()[:, None]
    dist = (
        1.0
        - F.cosine_similarity(
            emb[y[valid]].float(),
            emb[logits[valid].argmax(1)].float(),
        )
    )[:, None]

    def unit(x: t.Tensor) -> t.Tensor:
        n = rms(x, (1, 2))[:, None, None]
        return x / t.where(n > 0, n, 1.0)

    ix = valid.flatten().nonzero().flatten()

    def grab(x: t.Tensor) -> t.Tensor:
        return x.flatten(0, 1).index_select(0, ix)

    raw = [
        (
            t.stack([grab(x) for x, _ in g]).float(),
            t.stack([grab(y0) for _, y0 in g]).float(),
        )
        for g in signals
    ]
    normed = [(unit(x), unit(z)) for x, z in raw]
    qk = (normed[0][1] * normed[1][1] * err).mean(1)
    vo = (normed[2][1] * normed[3][0] * err).mean(1)
    gu = (normed[4][1] * normed[5][1] * err).mean(1)

    summary, local = [], []
    for j, ((pre, post), (xn, yn), hh, weight) in enumerate(
        zip(raw, normed, [qk, qk, vo, vo, gu, gu, gu], host.iter_weights(), strict=True)
    ):
        h = hh[:, None, :] if j in (3, 6) else hh[:, :, None]
        local.append((xn, yn, err, dist, h))

        def endpoint(x: t.Tensor, split: bool) -> t.Tensor:
            if split:
                return x.reshape(L, len(err), H, -1).transpose(1, 2).flatten(0, 1)
            return x.repeat_interleave(layout.counts[j], 0)

        pre_b, post_b = endpoint(pre, j == 3), endpoint(post, j < 3)
        w = layout.blocks(weight, j).flatten(1)
        hmean = layout.blocks(h.expand_as(weight), j).mean((1, 2))
        z = t.stack(
            [
                w.mean(1),
                rms(w),
                pre_b.mean((1, 2)),
                rms(pre_b, (1, 2)),
                post_b.mean((1, 2)),
                rms(post_b, (1, 2)),
                hmean,
                err.mean().expand(len(w)),
                dist.mean().expand(len(w)),
                (post_b * err).mean((1, 2)),
            ],
            1,
        )
        summary.append(z.asinh())

    role_idx = layout.role_index
    depth_denom = max(L - 1, 1)
    head_denom = max(H - 1, 1)
    ident = t.stack(
        (
            layout.depth_index / depth_denom,
            (t.arange(layout.num_units) % H) / head_denom * (role_idx < 4),
            (role_idx < 4).float(),
        ),
        1,
    )
    ids = t.cat((F.one_hot(role_idx, 7).float(), ident), 1).to(y.device)
    return SensorySignals(t.cat((ids, t.cat(summary)), 1), local)
