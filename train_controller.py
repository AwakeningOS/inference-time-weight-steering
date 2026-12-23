#!/usr/bin/env python3
"""Train a post-hoc external weight controller (Stage 1 Imitation + Calibration + Stage 2 RL)
for a frozen LlamaForCausalLM on plain text (.txt or .jsonl)."""

import argparse
import json
from pathlib import Path

from safetensors.torch import save_file as save_safetensors
import torch as t
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from weight_steering.controller import WeightController
from weight_steering.host import HostModel
from weight_steering.steerer import DEFAULT_ANCHOR_TEXT, STEPS_PER_SET
from weight_steering.trainer import (
    ClosedLoopRLTrainer,
    EpisodeSplit,
    ImitationTrainer,
    calibrate_block_gains,
    calibrate_step_scale,
)


def read_texts(path: Path) -> list[str]:
    if path.suffix.lower() == ".jsonl":
        texts = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                texts.append(obj["text"])
        return texts
    raw = path.read_text(encoding="utf-8")
    chunks = [p.strip() for p in raw.split("\n\n") if len(p.strip()) >= 32]
    if not chunks:
        chunks = [p.strip() for p in raw.splitlines() if len(p.strip()) >= 16]
    return chunks


def encode_windows(texts: list[str], tokenizer, max_positions: int, device: t.device) -> list[tuple[t.Tensor, t.Tensor]]:
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 1
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2
    batches = []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False)[: max_positions - 2]
        if len(ids) < 4:
            continue
        seq = [bos, *ids, eos]
        x = t.tensor([seq[:-1]], dtype=t.long, device=device)
        y = t.tensor([seq[1:]], dtype=t.long, device=device)
        batches.append((x, y))
    if len(batches) < 16:
        raise ValueError("Corpus needs at least 16 non-trivial text passages.")
    return batches


def build_four_set_chain(batches: list[tuple[t.Tensor, t.Tensor]], offset: int) -> list[EpisodeSplit]:
    n = len(batches)
    episodes = []
    for ep in range(4):
        base = offset + ep * (2 * STEPS_PER_SET + 1)
        warm = [batches[(base + j) % n] for j in range(STEPS_PER_SET)]
        val = [batches[(base + STEPS_PER_SET + j) % n] for j in range(STEPS_PER_SET)]
        ev_x, ev_y = batches[(base + 2 * STEPS_PER_SET) % n]
        episodes.append(EpisodeSplit(warmup=warm, validation=val, evaluation=(ev_x, ev_y)))
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-hoc train an external weight controller on a frozen Llama LM.")
    parser.add_argument(
        "--model",
        default="AwakeningOS/inference-time-weight-steering",
        help="Frozen base LlamaForCausalLM (Hugging Face ID or local folder).",
    )
    parser.add_argument(
        "--corpus",
        default=str(Path(__file__).resolve().parent / "examples" / "sample_passages.jsonl"),
        help="Path to .jsonl (with 'text' field) or .txt training corpus.",
    )
    parser.add_argument("--output-dir", default="./trained_controller", help="Directory to save controller weights.")
    parser.add_argument("--imitation-steps", type=int, default=200, help="Stage 1a gradient imitation steps.")
    parser.add_argument("--calibration-windows", type=int, default=32, help="Stage 1b block-gain calibration windows.")
    parser.add_argument("--rl-updates", type=int, default=20, help="Stage 2 closed-loop 4-set RL updates.")
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = t.device(args.device if args.device else ("cuda" if t.cuda.is_available() else "cpu"))
    t.manual_seed(args.seed)

    print(f"Loading frozen host model: {args.model} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model)
    cfg.use_cache = False
    llm = AutoModelForCausalLM.from_pretrained(args.model, config=cfg).to(device).eval()
    host = HostModel(llm).to(device).eval()

    texts = read_texts(Path(args.corpus))
    batches = encode_windows(texts, tokenizer, host.max_positions, device)
    anchor_batch = encode_windows([DEFAULT_ANCHOR_TEXT] * 16, tokenizer, host.max_positions, device)[0]

    controller = WeightController(host.layout).to(device)
    print(f"Initialized controller ({sum(p.numel() for p in controller.parameters()):,} parameters).")

    # Stage 1a: Equalized cosine gradient imitation
    im_trainer = ImitationTrainer(host, controller, lr=1e-3)
    for step in range(args.imitation_steps):
        stats = im_trainer.step(batches[step % len(batches)])
        if (step + 1) % max(1, args.imitation_steps // 5) == 0 or step == 0:
            print(
                f"[Stage 1a | Imitation {step + 1}/{args.imitation_steps}] "
                f"matrix_cos={stats['matrix_cos']:.5f} global_cos={stats['global_cos']:.5f}"
            )

    # Stage 1b: Block-gain calibration & base step-scale selection
    cal_slice = [batches[i % len(batches)] for i in range(args.calibration_windows)]
    cal_report = calibrate_block_gains(host, controller, cal_slice)
    print(
        f"[Stage 1b | Gain Calibration] global_cos: "
        f"{cal_report['global_cos_before']:.5f} -> {cal_report['global_cos_after']:.5f}"
    )

    cal_chains = [build_four_set_chain(batches, c * 17) for c in range(min(4, max(1, len(batches) // 16)))]
    rho_unit, rho_scores = calibrate_step_scale(host, controller, cal_chains, anchor_batch)
    print(f"[Stage 1b | Step-Scale Calibration] selected rho_unit={rho_unit} (scores={rho_scores})")

    # Stage 2: Closed-loop policy optimization (zero LM backpropagation)
    if args.rl_updates > 0:
        rl_trainer = ClosedLoopRLTrainer(host, controller, rho_unit=rho_unit, seed=args.seed)
        for upd in range(args.rl_updates):
            chain = build_four_set_chain(batches, (upd + 4) * 23)
            rl_stats = rl_trainer.step(chain, anchor_batch, step_idx=upd)
            if (upd + 1) % max(1, args.rl_updates // 5) == 0 or upd == 0:
                print(
                    f"[Stage 2 | RL {upd + 1}/{args.rl_updates}] "
                    f"4-set J={rl_stats['J']:+.6f} trust_step={rl_stats['accepted_scale']:.4f}"
                )

    out_dir = Path(args.output_dir)
    (out_dir / "controllers").mkdir(parents=True, exist_ok=True)
    ctrl_rel = "controllers/custom_posthoc.safetensors"
    save_safetensors(
        {k: v.detach().cpu().contiguous() for k, v in controller.state_dict().items()},
        str(out_dir / ctrl_rel),
    )
    meta = {
        "base_model": str(args.model),
        "default_variant": "custom_posthoc",
        "variants": {
            "custom_posthoc": {
                "file": ctrl_rel,
                "rho_unit": rho_unit,
                "description": "Custom post-hoc trained external weight controller.",
            }
        },
    }
    (out_dir / "controllers" / "controllers.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved trained controller to: {out_dir / ctrl_rel}")


if __name__ == "__main__":
    main()
