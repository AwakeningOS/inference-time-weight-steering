"""Block geometry, shared 288-parameter elementwise local update law, and weight motion."""

from dataclasses import dataclass
import torch as t
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .host import BlockLayout, SensorySignals, rms


def positive(x: t.Tensor) -> t.Tensor:
    return x.asinh().exp()


def safe(x: t.Tensor) -> t.Tensor:
    return t.where(x > 0, x, t.ones_like(x))


def norm2(parts: list[t.Tensor]) -> t.Tensor:
    return t.cat([v.flatten(1).double().square().sum(1) for v in parts])


@dataclass
class BlockGeometry:
    layout: BlockLayout
    matrix: t.Tensor
    lam: t.Tensor

    @classmethod
    @t.no_grad()
    def of(cls, weights, layout: BlockLayout | None = None) -> "BlockGeometry":
        weights_list = list(weights)
        if layout is None:
            layout = BlockLayout(num_layers=weights_list[0].shape[0], num_heads=8)
        n = t.cat(
            [
                t.linalg.vector_norm(layout.blocks(w, j), dim=(1, 2), dtype=t.float64)
                if w.is_cuda
                else norm2([layout.blocks(w, j)]).sqrt()
                for j, w in enumerate(weights_list)
            ]
        )
        idx = layout.matrix_index.to(n.device)
        matrix = layout.by_matrix(n.square()).sqrt()[idx]
        return cls(layout, matrix, n / safe(matrix))

    def allocation(self, c: t.Tensor, active: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
        lam = self.lam * active
        q = lam.square()
        center = t.where(q.sum() > 0, (q @ c.double()) / safe(q.sum()), c.double().mean())
        centered = c.double() - center
        u = lam * positive(centered)
        return centered, u / safe(u.norm())


def local_hidden(phi: t.Tensor, a: t.Tensor, x: t.Tensor, role: int) -> t.Tensor:
    f = phi[:256].view(16, 16)
    b = phi[256:272]
    data = t.cat((x[..., :1] * a[:, None, None, None], x), -1)
    z = F.linear(data, f[:, 1:9], b + f[:, 9 + role]) + a[:, None, None, None] * f[:, 0]
    return z.tanh()


def local_output(phi: t.Tensor, a: t.Tensor, x: t.Tensor, role: int) -> t.Tensor:
    return local_hidden(phi, a, x, role) @ phi[272:]


@t.no_grad()
def edge_features(
    layout: BlockLayout,
    w: t.Tensor,
    pair: tuple,
    role: int,
    previous: t.Tensor | None = None,
    original: t.Tensor | None = None,
) -> t.Tensor:
    pre, post, err, dist, coactivation = pair

    def cross(y: t.Tensor, x: t.Tensor) -> t.Tensor:
        return (y.transpose(-1, -2) @ x) / x.shape[1]

    scale = safe(rms(w, (1, 2)))[:, None, None]
    d = previous / scale if previous is not None else t.zeros_like(w)
    total = (w - original) / scale if original is not None else t.zeros_like(w)
    xs = (
        w / scale,
        cross(post, pre),
        cross(post * err, pre),
        cross(post * dist, pre),
        coactivation.expand_as(w),
        d,
        total,
    )
    return t.stack([layout.blocks(z, role) for z in xs], -1)


def expand_local_law(
    layout: BlockLayout,
    phi: t.Tensor,
    a: t.Tensor,
    weights: list[t.Tensor],
    senses: SensorySignals,
    previous: list[t.Tensor] | None = None,
    original: list[t.Tensor] | None = None,
) -> list[t.Tensor]:
    parts = []
    for j, (w, signal, aj) in enumerate(
        zip(weights, senses.signals, layout.split_units(a), strict=True)
    ):
        x = edge_features(
            layout,
            w,
            signal,
            j,
            None if previous is None else previous[j],
            None if original is None else original[j],
        )

        def op(p, ax, xx, role=j):
            return local_output(p, ax, xx, role)

        if t.is_grad_enabled() and x.numel() > 1_000_000:
            parts.append(checkpoint(op, phi, aj, x, use_reentrant=False, preserve_rng_state=False))
        else:
            parts.append(op(phi, aj, x))
    return parts


def teacher_stats(parts: list[t.Tensor], targets: list[t.Tensor]) -> t.Tensor:
    values = []
    for p, y in zip(parts, targets, strict=True):
        a = p.flatten(1).double()
        b = y.detach().flatten(1).double()
        values.append(t.stack((a.square().sum(1), (a * b).sum(1), b.square().sum(1)), 1))
    return t.cat(values)


def imitation_score(table: t.Tensor, geo: BlockGeometry, c: t.Tensor):
    if not t.isfinite(table).all():
        raise FloatingPointError("Non-finite teacher statistics.")
    a, b, d = table.unbind(1)
    d = t.where(geo.matrix > 0, d.detach(), 0.0)
    valid = d > 0
    count = geo.layout.by_matrix(valid.double())
    both = valid & (a > 0)
    cos = t.where(both, b / (safe(a) * safe(d)).sqrt(), 0.0)
    per_matrix = geo.layout.by_matrix(cos) / safe(count)
    direction = per_matrix[count > 0].mean() if valid.any() else None
    _, gain = geo.allocation(c, a.detach() > 0)
    z = t.where(both, b / safe(a).sqrt(), 0.0).detach()
    den = gain.square().sum() * d.sum()
    amplitude = (gain @ z) / den.sqrt() if den > 0 else None
    report = dict(
        cos=cos.detach(),
        teacher_norm=d.sqrt(),
        raw_norm=a.detach().sqrt(),
        gain=gain.detach(),
        valid_matrices=int((count > 0).sum()),
    )
    return direction, amplitude, report


@t.no_grad()
def compute_motion(
    parts: list[t.Tensor],
    geo: BlockGeometry,
    c: t.Tensor,
    r: t.Tensor,
    rho_unit: float,
):
    length = norm2(parts).sqrt()
    centered, gain = geo.allocation(c, length > 0)
    rho = rho_unit * positive(r.double())
    factor = geo.matrix * rho * gain / safe(length)
    dw = [
        geo.layout.assemble(p.double() * scale[:, None, None], j)
        for j, (p, scale) in enumerate(zip(parts, geo.layout.split_units(factor), strict=True))
    ]
    return dw, centered, gain, rho, length


@t.no_grad()
def spring_decay(phi: t.Tensor, lr: float) -> None:
    """Decoupled regularization on non-history local-law weights during imitation learning."""
    f, bias, _ = phi.split((256, 16, 16))
    f = f.view(16, 16)
    f[:, :7].mul_(1.0 - lr * 0.02)
    f[:, 9:].mul_(1.0 - lr * 0.20)
    bias.mul_(1.0 - lr * 0.20)
