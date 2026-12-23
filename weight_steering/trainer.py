"""Post-hoc two-stage training pipeline (Stage 1 Imitation + Calibration, Stage 2 Closed-Loop RL)."""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
from statistics import mean
from typing import Sequence

import torch as t

from .controller import (
    ActionDistribution,
    ControllerFeedback,
    ControllerMemory,
    GaussianHead,
    ValueBaseline,
    WeightController,
)
from .fused_triton import can_use_triton, fused_imitation_step
from .host import HostModel
from .mechanics import (
    BlockGeometry,
    expand_local_law,
    imitation_score,
    safe,
    spring_decay,
    teacher_stats,
)
from .steerer import STEPS_PER_SET, SteeringWorkspace


def _teacher_targets(host: HostModel, batch: tuple[t.Tensor, t.Tensor]):
    ce, senses = host.loss(batch, capture=True)
    gradients = host.gradients(ce)
    targets = []
    for j, (w, g) in enumerate(zip(host.proj, gradients, strict=True)):
        scale = safe(w.flatten(1).double().norm(dim=1))
        targets.append(host.layout.blocks(-g.double() / scale[:, None, None], j))
    return float(ce.detach()), senses, targets


def imitation_loss_step(host: HostModel, controller: WeightController, batch: tuple[t.Tensor, t.Tensor]):
    x, y = batch
    one = (x[:1], y[:1])
    if can_use_triton(host.layout, x.device):
        ce, senses = host.loss(one, capture=True)
        table, geo, c = fused_imitation_step(host, controller, ce, senses)
        direction, amplitude, report = imitation_score(table, geo, c)
        return direction, amplitude, dict(ce=float(ce.detach()), **report)
    ce, senses, targets = _teacher_targets(host, one)
    a, c = controller.imitate(senses.summary)
    weights = host.proj
    geo = BlockGeometry.of(weights, host.layout)
    v = expand_local_law(host.layout, controller.phi, a, weights, senses)
    table = teacher_stats(v, targets)
    direction, amplitude, report = imitation_score(table, geo, c)
    return direction, amplitude, dict(ce=ce, **report)


class ImitationTrainer:
    """Stage 1a: Equalized 84-matrix cosine gradient imitation on a frozen host LM."""

    def __init__(self, host: HostModel, controller: WeightController, lr: float = 1e-3):
        self.host = host.eval()
        for group in self.host.groups():
            for m in group:
                m.weight.requires_grad_(True)
        self.controller = controller
        for p in self.controller.parameters():
            p.requires_grad_(True)
        self.dir_opt = t.optim.Adam(controller.direction_params(), lr=lr, foreach=False)
        self.amp_opt = t.optim.Adam(controller.gain.parameters(), lr=lr, foreach=False)

    def step(self, batch: tuple[t.Tensor, t.Tensor]) -> dict:
        self.controller.zero_grad(set_to_none=True)
        d, g, report = imitation_loss_step(self.host, self.controller, batch)
        if d is not None:
            (1.0 - d).backward()
        if g is not None:
            (1.0 - g).backward()
        if d is not None:
            spring_decay(self.controller.phi, self.dir_opt.param_groups[0]["lr"])
            self.dir_opt.step()
        if g is not None:
            self.amp_opt.step()
        return dict(
            matrix_cos=float(d.detach()) if d is not None else 0.0,
            global_cos=float(g.detach()) if g is not None else 0.0,
            ce=report["ce"],
        )


def calibrate_block_gains(
    host: HostModel,
    controller: WeightController,
    calibration_batches: Sequence[tuple[t.Tensor, t.Tensor]],
) -> dict:
    """Stage 1b (part 1): Calibrates the 564 block-gain parameters (c_base and gain head)."""
    host.eval()
    for group in host.groups():
        for m in group:
            m.weight.requires_grad_(True)
    controller.requires_grad_(False)
    params = [controller.c_base, controller.gain.weight]
    opt = t.optim.Adam([dict(params=[controller.c_base], lr=0.02), dict(params=[controller.gain.weight], lr=2e-4)])
    initial_gain = controller.gain.weight.detach().clone()

    cached = []
    for batch in calibration_batches:
        x, y = batch
        one = (x[:1], y[:1])
        if can_use_triton(host.layout, x.device):
            ce, s = host.loss(one, capture=True)
            tab, geo, _ = fused_imitation_step(host, controller, ce, s)
        else:
            _, s, targets = _teacher_targets(host, one)
            a, _ = controller.imitate(s.summary)
            weights = host.proj
            geo = BlockGeometry.of(weights, host.layout)
            v = expand_local_law(host.layout, controller.phi, a, weights, s)
            tab = teacher_stats(v, targets)
        h = controller.attend(controller.enc(s.summary)).detach()
        cached.append((tab.detach(), geo, h))

    def eval_global_cos():
        vals = []
        for tab, geo, h in cached:
            c = controller.c_base + controller.gain(h).flatten()
            _, g, _ = imitation_score(tab, geo, c)
            if g is not None:
                vals.append(float(g.detach()))
        return mean(vals) if vals else 0.0

    before = eval_global_cos()
    for p in params:
        p.requires_grad_(True)
    for tab, geo, h in cached:
        opt.zero_grad(set_to_none=True)
        c = controller.c_base + controller.gain(h).flatten()
        _, g, _ = imitation_score(tab, geo, c)
        if g is None:
            continue
        loss = -g + 1e-5 * (controller.c_base.square().mean() + (controller.gain.weight - initial_gain).square().sum())
        loss.backward()
        opt.step()
    controller.requires_grad_(False)
    after = eval_global_cos()
    return dict(global_cos_before=before, global_cos_after=after)


def bounded_gain(base_ce: float, steered_ce: float | None) -> float:
    if steered_ce is None or not math.isfinite(steered_ce) or steered_ce < 0:
        return -2.0 * base_ce
    return 2.0 * base_ce * (base_ce - steered_ce) / (base_ce + steered_ce) if (base_ce + steered_ce) else 0.0


def _rng_stream(seed: int, chain_idx: int, ep_idx: int, step_idx: int, tag: str) -> t.Generator:
    key = f"ws/{seed}/{chain_idx}/{ep_idx}/{step_idx}/{tag}"
    val = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    return t.Generator().manual_seed(val)


@dataclass
class EpisodeSplit:
    warmup: list[tuple[t.Tensor, t.Tensor]]
    validation: list[tuple[t.Tensor, t.Tensor]]
    evaluation: tuple[t.Tensor, t.Tensor]


@t.no_grad()
def run_four_set_chain(
    workspace: SteeringWorkspace,
    baseline_ref: HostModel,
    controller: WeightController,
    episodes: Sequence[EpisodeSplit],
    anchor_batch: tuple[t.Tensor, t.Tensor],
    *,
    rho_unit: float,
    deterministic: bool,
    seed: int = 20260907,
    chain_idx: int = 0,
):
    workspace.reset()
    phi = controller.law().draw(_rng_stream(seed, chain_idx, -1, -1, "law"), deterministic)
    mem = ControllerMemory.zero(workspace.layout.num_units, workspace.device)
    fb = ControllerFeedback.empty(workspace.layout.num_units, device=workspace.device)
    turns = []
    utilities = []
    for ep_i, ep in enumerate(episodes):
        base_ce = float(baseline_ref.loss(ep.evaluation)[0])
        steered_ce = None
        ep_turns = []
        try:
            for step_j in range(STEPS_PER_SET):
                _, senses = workspace.body.loss(ep.warmup[step_j], capture=True)
                obs = fb.observe(senses.summary, (STEPS_PER_SET - step_j) / STEPS_PER_SET, workspace.layout)
                dist, nxt_mem = controller.plan(obs, mem)
                sample = tuple(
                    d.draw(_rng_stream(seed, chain_idx, ep_i, step_j, k), deterministic)
                    for d, k in zip(dist.groups(), ("a", "c", "r"))
                )
                centered_sample = (sample[0], sample[1] - sample[1].mean(), sample[2])
                fb, _ = workspace.step(phi, dist, sample, senses, anchor_batch, ep.validation[step_j], rho_unit)
                ep_turns.append((ep_i, obs, centered_sample))
                mem = nxt_mem
            steered_ce = float(workspace.body.loss(ep.evaluation)[0])
            turns.extend(ep_turns)
            utilities.append(bounded_gain(base_ce, steered_ce))
        except FloatingPointError:
            turns.extend(ep_turns)
            for rem_ep in episodes[ep_i:]:
                rem_base = float(baseline_ref.loss(rem_ep.evaluation)[0])
                utilities.append(bounded_gain(rem_base, None))
            workspace.reset()
            break
    u_t = t.tensor(utilities, dtype=t.float64)
    returns = u_t.flip(0).cumsum(0).flip(0) / len(u_t)
    return dict(phi=phi, turns=turns, returns=returns, J=float(returns[0]))


@t.no_grad()
def calibrate_step_scale(
    host: HostModel,
    controller: WeightController,
    chains: Sequence[Sequence[EpisodeSplit]],
    anchor_batch: tuple[t.Tensor, t.Tensor],
    candidates: Sequence[float] = (0.0005, 0.001, 0.0015, 0.002, 0.004),
) -> tuple[float, dict]:
    """Stage 1b (part 2): Selects base step scale rho_unit maximizing deterministic 4-set utility."""
    workspace = SteeringWorkspace(host)
    scores = {}
    for rho in candidates:
        vals = []
        for ch in chains:
            workspace.reset()
            base_ces = [float(workspace.body.loss(ep.evaluation)[0]) for ep in ch]
            phi = controller.law().draw(None, True)
            mem = ControllerMemory.zero(workspace.layout.num_units, workspace.device)
            fb = ControllerFeedback.empty(workspace.layout.num_units, device=workspace.device)
            us = []
            for ep, b_ce in zip(ch, base_ces):
                for j in range(STEPS_PER_SET):
                    _, senses = workspace.body.loss(ep.warmup[j], capture=True)
                    obs = fb.observe(senses.summary, (STEPS_PER_SET - j) / STEPS_PER_SET, workspace.layout)
                    dist, mem = controller.plan(obs, mem)
                    sample = tuple(d.draw(None, True) for d in dist.groups())
                    fb, _ = workspace.step(phi, dist, sample, senses, anchor_batch, ep.validation[j], rho)
                l_ce = float(workspace.body.loss(ep.evaluation)[0])
                us.append(bounded_gain(b_ce, l_ce))
            vals.append(mean(us))
        scores[rho] = mean(vals)
    best_rho = max(scores, key=lambda k: scores[k])
    return best_rho, scores


def _divergence(
    old_law: GaussianHead,
    old_dists: Sequence[ActionDistribution],
    new_law: GaussianHead,
    new_dists: Sequence[ActionDistribution],
    gated: bool = False,
) -> t.Tensor:
    law_kl = old_law.kl(new_law)
    if old_dists:
        terms = t.stack([od.kl(nd, gated=gated) for od, nd in zip(old_dists, new_dists, strict=True)]).sum(0)
    else:
        terms = law_kl.new_zeros(4)
    return t.cat((terms, law_kl.reshape(1)))


class ClosedLoopRLTrainer:
    """Stage 2: Closed-loop policy gradient optimization with hierarchical KL trust-region backtracking."""

    def __init__(
        self,
        host: HostModel,
        controller: WeightController,
        rho_unit: float,
        seed: int = 20260907,
        kl_limit: float = 0.45,
        halvings: int = 12,
        gated: bool = False,
    ):
        self.host = host.eval().requires_grad_(False)
        self.controller = controller.requires_grad_(True)
        self.value = ValueBaseline().to(next(controller.parameters()).device)
        self.workspace = SteeringWorkspace(self.host)
        self.baseline_ref = deepcopy(self.workspace.body).eval().requires_grad_(False)
        self.rho_unit = rho_unit
        self.seed = seed
        self.kl_limit = kl_limit
        self.halvings = halvings
        if gated:
            raise NotImplementedError(
                "Discrete Write/Skip/Halt rollout gating (`gated=True`) is an ablation from Table 1 of the paper "
                "and is not supported by the continuous-write reference trainer (`gated=False`)."
            )
        self.gated = False

        core_modules = (
            controller.enc,
            controller.qkv,
            controller.readout,
            controller.norm,
            controller.direction,
            controller.gain,
            controller.local_mem,
            controller.whole_mem,
        )
        head_modules = (controller.hist, controller.ctx_enc, controller.intent)
        actor_groups = [
            dict(name="core", params=[p for m in core_modules for p in m.parameters()], lr=1e-5),
            dict(name="heads", params=[p for m in head_modules for p in m.parameters()], lr=3e-5),
            dict(name="absolute", params=list(controller.absolute.parameters()), lr=3e-3),
            dict(name="kind", params=list(controller.kind.parameters()), lr=1e-3),
            dict(name="c_base", params=[controller.c_base], lr=1e-4),
            dict(name="phi", params=[controller.phi], lr=3e-4),
            dict(name="temperature", params=[controller.temperature], lr=2e-4),
            dict(name="log_law", params=[controller.log_law], lr=1e-3),
        ]
        all_ids = [id(p) for g in actor_groups for p in g["params"]]
        if len(set(all_ids)) != len(all_ids) or set(all_ids) != {id(p) for p in controller.parameters()}:
            raise RuntimeError("Missing or duplicate controller parameters in RL optimizer partition.")

        self.actor_opt = t.optim.Adam(actor_groups, foreach=False)
        self.critic_opt = t.optim.Adam(
            [
                dict(name="value_step", params=list(self.value.step.parameters()), lr=3e-5),
                dict(name="value_start", params=[self.value.start], lr=3e-4),
            ],
            foreach=False,
        )

    def _replay(self, trace: dict):
        mem = ControllerMemory.zero(self.workspace.layout.num_units, self.workspace.device)
        dists = []
        for _, obs, _ in trace["turns"]:
            dist, mem = self.controller.plan(obs, mem)
            dists.append(dist)
        return self.controller.law(), dists

    @t.no_grad()
    def _hierarchical_backtrack(
        self,
        old_law: GaussianHead,
        old_dists: list[ActionDistribution],
        trace: dict,
    ) -> dict:
        """Matches paper Stage-2 trust region: backtrack shared representation/direction/law groups first,
        then step-scale (`absolute`) and gate (`kind`) heads independently, resetting Adam state if a block hits 0."""
        params_by_group = {g["name"]: g["params"] for g in self.actor_opt.param_groups}
        all_params = list(self.controller.parameters())
        start = {p: p.detach().clone() for p in all_params}
        saved_opt_state = deepcopy(self.actor_opt.state_dict())

        self.actor_opt.step()
        end = {p: p.detach().clone() for p in all_params}

        def assign(keys: Sequence[str], f: float) -> None:
            for k in keys:
                for p in params_by_group[k]:
                    if f == 0.0:
                        p.copy_(start[p])
                    elif f == 1.0:
                        p.copy_(end[p])
                    else:
                        p.copy_(t.lerp(start[p], end[p], f))

        def split_kl(q: t.Tensor) -> t.Tensor:
            return t.stack((q[0] + q[1] + q[4], q[2], q[3]))

        def check_kl(q: t.Tensor) -> bool:
            bounds = q.new_tensor([self.kl_limit, 0.05, 0.05])
            return bool(t.isfinite(q).all() and q.min() >= -1e-8 and (split_kl(q) <= bounds).all())

        def rollback_opt_state(keys: Sequence[str]) -> None:
            for k in keys:
                for p in params_by_group[k]:
                    self.actor_opt.state.pop(p, None)
            now = self.actor_opt.state_dict()
            for g in now["param_groups"]:
                if g["name"] in keys:
                    for pid in g["params"]:
                        if pid in saved_opt_state["state"]:
                            now["state"][pid] = saved_opt_state["state"][pid]
            self.actor_opt.load_state_dict(now)

        core_keys = [k for k in params_by_group if k not in ("absolute", "kind")]
        assign(["absolute", "kind"], 0.0)
        fractions: dict[str, float] = {}
        proposal_dists: list[ActionDistribution] = []
        q = old_law.mu.new_zeros(5)

        schedule = [2.0 ** (-j) for j in range(self.halvings + 1)] + [0.0]
        for block, keys in (("core", core_keys), ("absolute", ["absolute"]), ("kind", ["kind"])):
            if block == "kind" and not self.gated:
                fractions[block] = 0.0
                rollback_opt_state(keys)
                continue
            accepted = 0.0
            for f in schedule:
                assign(keys, f)
                try:
                    if block == "core":
                        prop_law, proposal_dists = self._replay(trace)
                        q = _divergence(old_law, old_dists, prop_law, proposal_dists, gated=self.gated)
                    elif block == "absolute":
                        q = q.clone()
                        s = [
                            od.r.kl(GaussianHead(self.controller.absolute(nd.value_input), nd.r.log))
                            * (od.logits.softmax(0)[0] if self.gated else 1.0)
                            for od, nd in zip(old_dists, proposal_dists, strict=True)
                        ]
                        q[2] = t.stack(s).sum() if s else q.new_zeros(())
                    else:
                        q = q.clone()
                        s = [
                            od.logits.softmax(0)
                            @ (od.logits.log_softmax(0) - self.controller.kind(nd.value_input).double().log_softmax(0))
                            for od, nd in zip(old_dists, proposal_dists, strict=True)
                        ]
                        q[3] = t.stack(s).sum() if s else q.new_zeros(())
                    if check_kl(q):
                        accepted = f
                        break
                except FloatingPointError:
                    continue
            else:
                raise ArithmeticError(f"KL trust-region backtracking failed even at 0.0 for block '{block}'.")

            fractions[block] = accepted
            if accepted == 0.0:
                rollback_opt_state(keys)

        final_law, final_dists = self._replay(trace)
        actual = _divergence(old_law, old_dists, final_law, final_dists, gated=self.gated)
        if not (check_kl(actual) and t.allclose(q, actual, atol=1e-9, rtol=1e-7)):
            raise RuntimeError("Trust-region replay divergence mismatch.")
        self.critic_opt.step()
        return dict(
            kl=float(actual.sum()),
            fractions=fractions,
            accepted_scale=fractions["core"],
            rho_scale=fractions["absolute"],
        )

    def step(self, episodes: Sequence[EpisodeSplit], anchor_batch: tuple[t.Tensor, t.Tensor], step_idx: int) -> dict:
        trace = run_four_set_chain(
            self.workspace,
            self.baseline_ref,
            self.controller,
            episodes,
            anchor_batch,
            rho_unit=self.rho_unit,
            deterministic=False,
            seed=self.seed,
            chain_idx=step_idx,
        )
        self.actor_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)

        with t.no_grad():
            old_law, old_dists = self._replay(trace)
            old_law = GaussianHead(old_law.mu.detach().clone(), old_law.log.detach().clone())

        law_dist, dists = self._replay(trace)
        ret = trace["returns"].to(self.value.start.device)
        adv0 = ret[0] - self.value.start
        actor_loss = -adv0.detach() * law_dist.logprob(trace["phi"])
        critic_terms = [adv0.square()]
        for (ep_i, _, sample), d in zip(trace["turns"], dists, strict=True):
            err = ret[ep_i] - self.value(d.value_input)
            actor_loss = actor_loss - err.detach() * d.logprob(0, sample, gated=self.gated)
            critic_terms.append(err.square())

        def scale_kl(log, log_init):
            z = 2 * (log_init - log)
            return 0.5 * (z.expm1() - z)

        reg_terms = [scale_kl(self.controller.log_law.double(), self.controller.base_law_log).mean()]
        if dists:
            for i, base_log in enumerate(self.controller.base_sd.log()):
                logs = t.stack([d.groups()[i].log for d in dists])
                reg_terms.append(scale_kl(logs, base_log).mean())
        actor_loss = actor_loss + 1e-3 * t.stack(reg_terms).mean()
        critic_loss = t.stack(critic_terms).mean()

        actor_loss.backward()
        critic_loss.backward()
        trust_info = self._hierarchical_backtrack(old_law, old_dists, trace)
        return dict(J=trace["J"], **trust_info)
