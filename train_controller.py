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
from weight_steering.corpus import build_four_set_chain, encode_windows, read_texts, sha256_file
from weight_steering.host import HostModel
from weight_steering.steerer import DEFAULT_ANCHOR_TEXT
from weight_steering.trainer import (
    ClosedLoopRLTrainer,
    ImitationTrainer,
    calibrate_block_gains,
    calibrate_step_scale,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-hoc train an external weight controller on a frozen Llama LM.")
    parser.add_argument(
        "--model",
        default="AwakeningOS/inference-time-weight-steering",
        help="Frozen base LlamaForCausalLM (Hugging Face ID or local folder).",
    )
    parser.add_argument(
        "--base-revision",
        default=None,
        help="Optional Hugging Face Git commit/tag revision to record and pin for the base model.",
    )
    parser.add_argument(
        "--corpus",
        default=str(Path(__file__).resolve().parent / "examples" / "train_passages.jsonl"),
        help="Path to .jsonl (with 'text' field) or .txt training corpus.",
    )
    parser.add_argument(
        "--splits",
        default="train,warmup",
        help="Comma-separated JSONL splits eligible for training (evaluation splits target/test/eval are rejected).",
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

    allowed_splits = {s.strip().lower() for s in args.splits.split(",") if s.strip()}
    texts, skipped = read_texts(Path(args.corpus), allowed_splits=allowed_splits)
    print(f"Loaded {len(texts)} training passages from {args.corpus} (excluded {skipped} non-training rows).")

    model_path = Path(args.model)
    resolved_base_ref = str(model_path.resolve()) if model_path.exists() else str(args.model)

    print(f"Loading frozen host model: {resolved_base_ref} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(resolved_base_ref, revision=args.base_revision)
    cfg = AutoConfig.from_pretrained(resolved_base_ref, revision=args.base_revision)
    cfg.use_cache = False
    llm = AutoModelForCausalLM.from_pretrained(resolved_base_ref, config=cfg, revision=args.base_revision).to(device).eval()
    host = HostModel(llm).to(device).eval()

    batches = encode_windows(texts, tokenizer, host.max_positions, device)
    anchor_batch = encode_windows([DEFAULT_ANCHOR_TEXT] * 16, tokenizer, host.max_positions, device)[0]

    controller = WeightController(host.layout).to(device)
    num_params = sum(p.numel() for p in controller.parameters())
    print(f"Initialized controller ({num_params:,} parameters).")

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

    cal_chains = [build_four_set_chain(batches, chain_idx=c, seed=args.seed) for c in range(4)]
    rho_unit, rho_scores = calibrate_step_scale(host, controller, cal_chains, anchor_batch)
    print(f"[Stage 1b | Step-Scale Calibration] selected rho_unit={rho_unit} (scores={rho_scores})")

    # Stage 2: Closed-loop policy optimization (zero LM backpropagation)
    if args.rl_updates > 0:
        rl_trainer = ClosedLoopRLTrainer(host, controller, rho_unit=rho_unit, seed=args.seed)
        for upd in range(args.rl_updates):
            chain = build_four_set_chain(batches, chain_idx=1000 + upd, seed=args.seed)
            rl_stats = rl_trainer.step(chain, anchor_batch, step_idx=upd)
            if (upd + 1) % max(1, args.rl_updates // 5) == 0 or upd == 0:
                print(
                    f"[Stage 2 | RL {upd + 1}/{args.rl_updates}] "
                    f"4-set J={rl_stats['J']:+.6f} core_step={rl_stats['accepted_scale']:.4f} "
                    f"rho_step={rl_stats['rho_scale']:.4f}"
                )

    out_dir = Path(args.output_dir)
    (out_dir / "controllers").mkdir(parents=True, exist_ok=True)
    ctrl_rel = "controllers/custom_posthoc.safetensors"
    ctrl_out = out_dir / ctrl_rel
    save_safetensors(
        {k: v.detach().cpu().contiguous() for k, v in controller.state_dict().items()},
        str(ctrl_out),
    )
    anchor_rel = "controllers/anchor_tokens.safetensors"
    save_safetensors(
        {"x": anchor_batch[0].detach().cpu().contiguous(), "y": anchor_batch[1].detach().cpu().contiguous()},
        str(out_dir / anchor_rel),
    )
    meta: dict = {
        "base_model": resolved_base_ref,
        "default_variant": "custom_posthoc",
        "anchor_file": anchor_rel,
        "variants": {
            "custom_posthoc": {
                "file": ctrl_rel,
                "rho_unit": rho_unit,
                "num_parameters": num_params,
                "sha256": sha256_file(ctrl_out),
                "description": "Custom post-hoc trained external weight controller.",
            }
        },
    }
    if args.base_revision is not None:
        meta["base_revision"] = str(args.base_revision)
    (out_dir / "controllers" / "controllers.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved trained controller to: {ctrl_out}")


if __name__ == "__main__":
    main()
