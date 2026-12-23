"""Optional fused Triton CUDA kernels for bounded-memory local plasticity evaluation and weight writes.

Automatically falls back to pure PyTorch if Triton is not installed or on non-12-layer layouts.
"""

import torch as t
from .host import BlockLayout, rms
from .mechanics import BlockGeometry, positive, safe

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    HAS_TRITON = True
except Exception:  # pragma: no cover - optional acceleration
    HAS_TRITON = False


def can_use_triton(layout: BlockLayout, device: t.device) -> bool:
    return bool(HAS_TRITON and device.type == "cuda" and layout.num_layers == 12 and layout.num_heads == 8)


if HAS_TRITON:

    @triton.jit
    def _edge_kernel(
        P, A, W, RMS, X, Y, Z, H, Grad, Den, Deriv,
        Origin, Prev, Live, Factor, Sens, Part,
        O: tl.constexpr, I: tl.constexpr, J: tl.constexpr,
        MODE: tl.constexpr, MEM: tl.constexpr, B: tl.constexpr,
    ):
        pid = tl.program_id(0)
        serial = pid * B
        layer = serial // (O * I)
        if J < 4:
            unit = serial // (O * I // 8)
        else:
            unit = layer
        seq = serial + tl.arange(0, B)
        if J == 3:
            row = (seq // (I // 8)) % O
            col = (unit % 8) * (I // 8) + seq % (I // 8)
            idx = layer * (O * I) + row * I + col
        else:
            idx = seq
            row = (idx // I) % O
            col = idx % I
        if J == 3 or J == 6:
            h = tl.load(H + layer * I + col)
        else:
            h = tl.load(H + layer * O + row)
        a = tl.load(A + unit)
        size = tl.load(RMS + layer)
        w0 = tl.load(W + idx)
        w = w0 / size
        x = tl.load(X + idx)
        y = tl.load(Y + idx)
        z = tl.load(Z + idx)
        k = tl.arange(0, 16)
        f0 = tl.load(P + k * 16)
        f1 = tl.load(P + k * 16 + 1)
        b = tl.load(P + 256 + k) + tl.load(P + k * 16 + 9 + J)
        out = tl.load(P + 272 + k)
        v = b[None, :] + (a * w)[:, None] * f1[None, :]
        v += w[:, None] * tl.load(P + k * 16 + 2)[None, :]
        v += x[:, None] * tl.load(P + k * 16 + 3)[None, :]
        v += y[:, None] * tl.load(P + k * 16 + 4)[None, :]
        v += z[:, None] * tl.load(P + k * 16 + 5)[None, :]
        v += h[:, None] * tl.load(P + k * 16 + 6)[None, :]
        if MODE >= 2:
            original = tl.load(Origin + idx)
            if MEM:
                d = tl.load(Prev + idx) / size
                v += d[:, None] * tl.load(P + k * 16 + 7)[None, :]
            total = (w0 - original) / size
            v += total[:, None] * tl.load(P + k * 16 + 8)[None, :]
        v += a * f0[None, :]
        u = libdevice.tanh(v)
        value = tl.sum(u * out[None, :], 1).to(tl.float64)
        if MODE < 2:
            target = -tl.load(Grad + idx).to(tl.float64) / tl.load(Den + unit)
        if MODE == 0:
            tl.store(Part + pid * 3, tl.sum(value * value, 0))
            tl.store(Part + pid * 3 + 1, tl.sum(value * target, 0))
            tl.store(Part + pid * 3 + 2, tl.sum(target * target, 0))
        elif MODE == 1:
            dy = (2.0 * value * tl.load(Deriv + unit * 3) + target * tl.load(Deriv + unit * 3 + 1)).to(tl.float32)
            g = dy[:, None] * out[None, :] * (1.0 - u * u)
            dst = Part + pid * 145 + k
            sumg = tl.sum(g, 0)
            tl.store(dst, sumg * a)
            tl.store(dst + 16, tl.sum(g * (w * a)[:, None], 0))
            tl.store(dst + 32, tl.sum(g * w[:, None], 0))
            tl.store(dst + 48, tl.sum(g * x[:, None], 0))
            tl.store(dst + 64, tl.sum(g * y[:, None], 0))
            tl.store(dst + 80, tl.sum(g * z[:, None], 0))
            tl.store(dst + 96, tl.sum(g * h[:, None], 0))
            tl.store(dst + 112, sumg)
            tl.store(dst + 128, tl.sum(dy[:, None] * u, 0))
            da = tl.sum(tl.sum(g * (f0[None, :] + w[:, None] * f1[None, :]), 1), 0)
            tl.store(Part + pid * 145 + 144, da)
        elif MODE == 2:
            tl.store(Part + pid, tl.sum(value * value, 0))
        else:
            asked = value * tl.load(Factor + unit)
            new = (w0.to(tl.float64) + asked * tl.load(Sens + unit)).to(tl.float32)
            actual = new - w0
            err = actual.to(tl.float64) - asked
            cumulative = (new - original).to(tl.float64)
            bits = new.to(tl.uint32, bitcast=True)
            rounded = (((bits + 32767 + ((bits >> 16) & 1)) >> 16) << 16).to(tl.float32, bitcast=True)
            old = tl.load(Live + idx)
            changed = (rounded != old).to(tl.float64)
            valid = (tl.abs(rounded) < float("inf")) & (tl.abs(new) < float("inf"))
            delta = tl.where(valid, actual.to(tl.float64), float("inf"))
            tl.store(Prev + idx, actual)
            tl.store(W + idx, new)
            tl.store(Live + idx, rounded)
            tl.store(Part + pid * 4, tl.sum(delta * delta, 0))
            tl.store(Part + pid * 4 + 1, tl.sum(err * err, 0))
            tl.store(Part + pid * 4 + 2, tl.sum(cumulative * cumulative, 0))
            tl.store(Part + pid * 4 + 3, tl.sum(changed, 0))


def _run_role(
    layout: BlockLayout,
    j: int,
    mode: int,
    phi: t.Tensor,
    a: t.Tensor,
    w: t.Tensor,
    signal: tuple,
    *,
    grad=None,
    den=None,
    deriv=None,
    original=None,
    previous=None,
    live=None,
    factor=None,
    sensitivity=None,
    memory: bool = False,
):
    pre, post, err, dist, h = signal

    def cross(y: t.Tensor) -> t.Tensor:
        return t.bmm(y.transpose(1, 2), pre) / pre.shape[1]

    layers, o, i = w.shape
    counts = layout.counts
    units = layers * counts[j]
    edges = o * i // counts[j]
    tile = min(256, edges)
    size = safe(rms(w, (1, 2)))
    x, y, z = cross(post), cross(post * err), cross(post * dist)
    part = t.empty(
        (w.numel() // tile, (3, 145, 1, 4)[mode]),
        device=w.device,
        dtype=t.float32 if mode == 1 else t.float64,
    )
    h = h.contiguous()

    def checked(q, empty):
        if q is None:
            return empty
        if q.device != w.device or q.dtype != empty.dtype or not q.is_contiguous():
            raise ValueError("Non-contiguous or mismatched tensor in fused kernel.")
        return q

    dummy = w.new_empty(1, dtype=t.float64)
    fp = [checked(q, w) for q in (phi, a, w, size, x, y, z, h, grad)]
    extra = [checked(q, dummy) for q in (den, deriv)]
    state = [checked(q, w) for q in (original, previous, live)]
    amps = [checked(q, dummy) for q in (factor, sensitivity)]
    _edge_kernel[(len(part),)](
        *fp, *extra, *state, *amps, part, o, i, j, mode, memory, tile, num_warps=4
    )
    if mode != 1:
        return part.view(units, -1, part.size(1)).sum(1)
    dp = part[:, :144].sum(0, dtype=t.float64).view(9, 16).float()
    f = phi.new_zeros(16, 16)
    f[:, :7] = dp[:7].T
    f[:, 9 + j] = dp[7]
    da = part[:, 144].reshape(units, -1).sum(1, dtype=t.float64).float()
    return t.cat((f.flatten(), dp[7], dp[8])), da


def _imitation_roles(layout: BlockLayout, phi, a, groups, signals, grads, den, deriv=None):
    inputs = zip(
        groups,
        signals,
        grads,
        layout.split_units(a),
        layout.split_units(den),
        layout.split_units(deriv.contiguous()) if deriv is not None else [None] * 7,
        strict=True,
    )
    for j, (layers, signal, targets, aj, dj, du) in enumerate(inputs):
        yield _run_role(
            layout,
            j,
            int(du is not None),
            phi,
            aj,
            t.stack(layers),
            signal,
            grad=t.stack(targets),
            den=dj,
            deriv=du,
        )


class _FusedImitationTable(t.autograd.Function):
    @staticmethod
    def forward(ctx, layout, phi, a, groups, signals, grads, den):
        ctx.layout = layout
        ctx.save_for_backward(phi, a, den)
        ctx.data84 = groups, signals, grads
        return t.cat(list(_imitation_roles(layout, phi, a, groups, signals, grads, den)))

    @staticmethod
    def backward(ctx, deriv):
        phi, a, den = ctx.saved_tensors
        dp, da = zip(*_imitation_roles(ctx.layout, phi, a, *ctx.data84, den, deriv))
        return None, t.stack(dp).sum(0), t.cat(da), None, None, None, None


def fused_imitation_step(host, controller, ce: t.Tensor, senses):
    layers = host.groups()
    L = host.layout.num_layers
    gradients = t.autograd.grad(ce, [m.weight for group in layers for m in group])
    grads = [gradients[k : k + L] for k in range(0, len(gradients), L)]
    weights = [[m.weight.detach() for m in group] for group in layers]
    geo = BlockGeometry.of(host.iter_weights(), host.layout)
    a, c = controller.imitate(senses.summary)
    table = _FusedImitationTable.apply(
        host.layout,
        controller.phi,
        a.contiguous(),
        weights,
        senses.signals,
        grads,
        safe(geo.matrix),
    )
    return table, geo, c


@t.no_grad()
def fused_move(workspace, phi: t.Tensor, a: t.Tensor, c: t.Tensor, r: t.Tensor, senses, rho_unit: float):
    layout = workspace.layout
    geo = BlockGeometry.of(workspace.master, layout)
    phi = phi.float().contiguous()
    actions = layout.split_units(a.float().contiguous())

    def launch(j: int, mode: int, **kwargs):
        return _run_role(
            layout,
            j,
            mode,
            phi,
            actions[j],
            workspace.master[j],
            senses.signals[j],
            original=workspace.original[j],
            previous=workspace.history[j],
            memory=workspace.previous is not None,
            **kwargs,
        )

    length = t.cat([launch(j, 2) for j in range(7)]).flatten().sqrt()
    centered, gain = geo.allocation(c, length > 0)
    rho = rho_unit * positive(r[0].double())
    factor = geo.matrix * rho * gain / safe(length)
    ones = t.ones_like(factor)
    signals = []
    for j, (f, s) in enumerate(zip(layout.split_units(factor), layout.split_units(ones), strict=True)):
        fb = launch(j, 3, live=workspace.live[j], factor=f, sensitivity=s.contiguous())
        fb[:, 3] /= workspace.master[j].numel() // len(f)
        signals.append(fb)
    actual, error, total, fraction = t.cat(signals).unbind(1)
    return (
        centered,
        gain,
        rho,
        length,
        actual.sqrt() / safe(geo.matrix),
        error.sqrt() / safe(geo.matrix),
        total.sqrt() / safe(workspace.origin_geometry.matrix),
        fraction,
    )
