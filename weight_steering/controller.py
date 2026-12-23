"""External weight controller policy network (117,096 parameters for 420 blocks)."""

from dataclasses import dataclass
import math
import torch as t
from torch import nn
from torch.nn import functional as F
from .host import BlockLayout, SENSORY_DIM
from .mechanics import positive

LOCAL_DIM, GLOBAL_DIM, CTRL_WIDTH = 16, 32, 144
FEEDBACK_DIM = 13
CONTEXT_DIM = 9


@dataclass
class ControllerFeedback:
    rows: t.Tensor
    last_val_delta: float = 0.0
    has_val_delta: bool = False
    written: bool = False
    decision: int = -1

    @classmethod
    def empty(cls, num_units: int = 420, decision: int = -1, device="cpu") -> "ControllerFeedback":
        return cls(t.zeros(num_units, FEEDBACK_DIM, device=device), decision=decision)

    def clone(self) -> "ControllerFeedback":
        return ControllerFeedback(
            self.rows.detach().clone(),
            last_val_delta=self.last_val_delta,
            has_val_delta=self.has_val_delta,
            written=self.written,
            decision=self.decision,
        )

    def observe(self, summary: t.Tensor, remaining_fraction: float, layout: BlockLayout) -> "ControllerObservation":
        applied = self.rows[:, 5]
        prev = float(applied.double().norm())
        ctx = t.tensor(
            [
                remaining_fraction,
                prev,
                math.asinh(self.last_val_delta),
                self.has_val_delta,
                self.written,
                self.decision >= 0,
                self.written,
                self.decision == 1,
                self.decision == 2,
            ],
            dtype=t.float32,
            device=summary.device,
        )

        def phys(delta: t.Tensor, fraction: t.Tensor, anchor_shift: t.Tensor) -> t.Tensor:
            n = len(delta)
            return t.stack(
                [
                    ctx.new_ones(n),
                    ctx[0].expand(n),
                    ctx[2].expand(n),
                    ctx[3].expand(n),
                    delta.log1p(),
                    fraction,
                    ctx[4].expand(n),
                    anchor_shift.log1p(),
                ],
                -1,
            )

        local = phys(applied, self.rows[:, 7], self.rows[:, 9])
        shared = layout.pool(self.rows)[None, :]
        global_x = phys(ctx[1:2], shared[:, 7], shared[:, 9])
        return ControllerObservation(
            summary.detach(),
            self.rows.detach(),
            ctx,
            local,
            global_x,
            self.written,
        )


@dataclass
class ControllerObservation:
    body: t.Tensor
    feedback: t.Tensor
    context: t.Tensor
    local_x: t.Tensor
    global_x: t.Tensor
    written: bool


@dataclass
class ControllerMemory:
    local: t.Tensor
    whole: t.Tensor
    temp: t.Tensor

    @staticmethod
    def zero(num_units: int = 420, device="cpu") -> "ControllerMemory":
        return ControllerMemory(
            t.zeros(num_units, LOCAL_DIM, device=device),
            t.zeros(GLOBAL_DIM, device=device),
            t.zeros(2 * num_units + 1, dtype=t.float64, device=device),
        )

    def clone(self) -> "ControllerMemory":
        return ControllerMemory(
            self.local.detach().clone(),
            self.whole.detach().clone(),
            self.temp.detach().clone(),
        )


@dataclass
class GaussianHead:
    mu: t.Tensor
    log: t.Tensor

    def __post_init__(self):
        self.mu = self.mu.double()
        self.log = self.log.double()
        if self.mu.shape != self.log.shape:
            raise ValueError("Mismatched Gaussian parameter dimensions.")
        if not self.valid():
            raise FloatingPointError("Non-finite policy mean or variance.")

    def valid(self) -> bool:
        return bool(t.isfinite(self.mu).all() & t.isfinite((2 * self.log.abs()).exp()).all())

    def draw(self, generator: t.Generator | None, deterministic: bool) -> t.Tensor:
        if deterministic:
            return self.mu.detach()
        z = t.randn(self.mu.shape, dtype=t.float64, generator=generator)
        return (self.mu + self.log.exp() * z.to(self.mu.device)).detach()

    def logprob(self, sample: t.Tensor, contrast: bool = False) -> t.Tensor:
        e = sample.detach().double() - self.mu
        p = (-2 * self.log).exp()
        ld = 2 * self.log.sum()
        n = len(p)
        if contrast:
            e = e - (p @ e) / p.sum()
            ld = ld + p.sum().log()
            n -= 1
        return -0.5 * (p @ e.square() + ld + n * math.log(2 * math.pi))

    def kl(self, other: "GaussianHead", contrast: bool = False) -> t.Tensor:
        e = self.mu - other.mu
        diff = 2 * (other.log - self.log)
        if not contrast:
            return 0.5 * ((-diff).expm1() + diff + e.square() * (-2 * other.log).exp()).sum()
        p = (-2 * other.log).exp()
        s = p.sum()
        e = e - (p @ e) / s
        ldet = diff.sum() + t.logsumexp(-2 * other.log, 0) - t.logsumexp(-2 * self.log, 0)
        trace_minus_dim = ((-diff).expm1() * (1 - p / s)).sum()
        return 0.5 * (p @ e.square() + trace_minus_dim + ldet)


@dataclass
class ActionDistribution:
    a: GaussianHead
    c: GaussianHead
    r: GaussianHead
    logits: t.Tensor
    value_input: t.Tensor

    def groups(self):
        return (self.a, self.c, self.r)

    def logprob(self, kind: int, sample: tuple, gated: bool) -> t.Tensor:
        value = self.logits.log_softmax(0)[kind] if gated else self.logits.new_zeros(())
        if kind == 0:
            value = value + sum(
                d.logprob(z, i == 1) for i, (d, z) in enumerate(zip(self.groups(), sample, strict=True))
            )
        return value

    def kl(self, other: "ActionDistribution", gated: bool) -> t.Tensor:
        if gated:
            p = self.logits.softmax(0)
            cat = p @ (self.logits.log_softmax(0) - other.logits.log_softmax(0))
            weight = p[0]
        else:
            cat, weight = self.logits.new_zeros(()), 1.0
        terms = [
            weight * d.kl(g, i == 1)
            for i, (d, g) in enumerate(zip(self.groups(), other.groups(), strict=True))
        ]
        return t.stack([*terms, cat])


def _zero_init(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class WeightController(nn.Module):
    """Recurrent cross-block weight controller + 288-parameter shared elementwise local update network."""

    def __init__(
        self,
        layout: BlockLayout | None = None,
        sigmas: tuple[float, float, float] = (1.0, 0.18, 0.35),
        law_sd: float = 0.009,
    ):
        super().__init__()
        if min(*sigmas, law_sd) <= 0:
            raise ValueError("Exploration standard deviations must be positive.")
        self.layout = BlockLayout() if layout is None else layout
        units = self.layout.num_units

        self.phi = nn.Parameter(t.cat([t.randn(256) * 0.25, t.zeros(16), t.randn(16) * 0.25]))
        self.enc = nn.Linear(SENSORY_DIM, CTRL_WIDTH)
        self.qkv = nn.Linear(CTRL_WIDTH, 3 * CTRL_WIDTH, bias=False)
        self.readout = nn.Linear(CTRL_WIDTH, CTRL_WIDTH, bias=False)
        self.norm = nn.LayerNorm(CTRL_WIDTH)
        self.direction = nn.Linear(CTRL_WIDTH, 1)
        self.gain = _zero_init(nn.Linear(CTRL_WIDTH, 1, bias=False))
        self.c_base = nn.Parameter(t.zeros(units))
        self.local_mem = nn.GRUCell(SENSORY_DIM + FEEDBACK_DIM + GLOBAL_DIM, LOCAL_DIM)
        self.whole_mem = nn.GRUCell(CTRL_WIDTH + CONTEXT_DIM + FEEDBACK_DIM, GLOBAL_DIM)
        self.hist = _zero_init(nn.Linear(LOCAL_DIM + FEEDBACK_DIM, CTRL_WIDTH, bias=False))
        self.ctx_enc = _zero_init(nn.Linear(CONTEXT_DIM, CTRL_WIDTH, bias=False))
        self.intent = _zero_init(nn.Linear(LOCAL_DIM + GLOBAL_DIM, 2, bias=False))
        self.absolute = _zero_init(nn.Linear(CTRL_WIDTH + GLOBAL_DIM + 17, 1))
        self.kind = _zero_init(nn.Linear(CTRL_WIDTH + GLOBAL_DIM + 17, 3))
        self.temperature = nn.Parameter(t.zeros(3, 9))
        self.log_law = nn.Parameter(t.full((288,), math.log(law_sd)))
        self.register_buffer("base_sd", t.tensor(sigmas, dtype=t.float64))
        self.register_buffer("base_law_log", self.log_law.detach().clone().double())

    def direction_params(self):
        yield self.phi
        for layer in (self.enc, self.qkv, self.readout, self.norm, self.direction):
            yield from layer.parameters()

    def law(self) -> GaussianHead:
        return GaussianHead(self.phi, self.log_law)

    def attend(self, x: t.Tensor) -> t.Tensor:
        units = self.layout.num_units
        q, k, v = self.qkv(x).view(units, 3, 4, CTRL_WIDTH // 4).permute(1, 2, 0, 3).unbind()
        y = F.scaled_dot_product_attention(q, k, v)
        return self.norm(x + self.readout(y.transpose(0, 1).reshape(units, CTRL_WIDTH)))

    def imitate(self, summary: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
        h = self.attend(self.enc(summary.detach()))
        return self.direction(h).flatten(), self.gain(h.detach()).flatten() + self.c_base

    def plan(self, obs: ControllerObservation, old: ControllerMemory) -> tuple[ActionDistribution, ControllerMemory]:
        units = self.layout.num_units
        pool = self.layout.pool
        feedback = obs.feedback
        if obs.written:
            qa, qc, qr = old.temp.detach().split([units, units, 1])
            logs = t.stack((qa, qc, qr.expand(units)), 1).asinh() + self.base_sd.log()
            feedback = t.cat((feedback[:, :10], logs.float()), 1)
        z = t.cat((obs.body, feedback, old.whole.expand(units, -1)), 1)
        local = self.local_mem(z, old.local)
        b = self.enc(obs.body) + self.hist(t.cat((local, feedback), 1)) + self.ctx_enc(obs.context)
        h = self.attend(b)
        avg = pool(h)
        whole = self.whole_mem(t.cat((avg, obs.context, pool(feedback))), old.whole)
        da, dc = self.intent(t.cat((local, whole.expand(units, -1)), 1)).unbind(1)
        means = (
            self.direction(h).flatten() + da,
            self.c_base + self.gain(h).flatten() + dc,
            avg.new_zeros(1),
        )
        widths, next_q = [], []
        for i, (q, mu) in enumerate(zip(old.temp.split([units, units, 1]), means)):
            x = obs.local_x if i < 2 else obs.global_x
            w = self.temperature[i].double()
            qi = x.double() @ w[:8] + w[8] * q.asinh()
            sd = self.base_sd[i] * positive(qi)
            next_q.append(qi)
            widths.append(GaussianHead(mu, sd.log()))
        shared = t.cat((avg, whole))
        fb = feedback.float()
        stats = t.stack(
            (
                t.log1p(100 * fb[:, 8].norm()),
                t.log1p(1000 * fb[:, 5].norm()),
                t.log1p(fb[:, 9].norm()),
                pool(fb)[7],
                t.asinh(100 * obs.context[2]),
            )
        )
        proprio = t.cat((obs.context, stats, t.stack([d.log.mean().float() for d in widths])))
        ctrl = t.cat((shared, proprio))
        widths[-1] = GaussianHead(self.absolute(ctrl), widths[-1].log)
        dist = ActionDistribution(*widths, self.kind(ctrl).double(), ctrl.detach())
        return dist, ControllerMemory(local, whole, t.cat(next_q))


class ValueBaseline(nn.Module):
    """Linear critic baseline used only during Stage-2 reinforcement learning."""

    def __init__(self):
        super().__init__()
        self.start = nn.Parameter(t.zeros(()))
        self.step = _zero_init(nn.Linear(CTRL_WIDTH + GLOBAL_DIM + 17, 1))

    def forward(self, x: t.Tensor) -> t.Tensor:
        return self.step(x.detach()).squeeze().double()
