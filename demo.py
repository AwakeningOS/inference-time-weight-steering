#!/usr/bin/env python3
"""Quickstart demo for Inference-Time Weight Steering ("Caffeine Booster" for Frozen LLMs)."""

import argparse
import json
from pathlib import Path

from weight_steering import SteeredLM


def load_sample_passages(path: Path) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {"warmup": [], "target": []}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        buckets[row["split"]].append(row["text"])
    return buckets


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pre-inference warm-up weight steering demo.")
    parser.add_argument(
        "--model",
        default="AwakeningOS/inference-time-weight-steering",
        help="Hugging Face repo ID or local model directory.",
    )
    parser.add_argument(
        "--variant",
        default="posthoc_rl",
        choices=[
            "posthoc_rl",
            "posthoc_imitation",
            "cotrained_rl_seed1",
            "cotrained_rl_seed2",
            "cotrained_rl_seed3",
            "cotrained_imitation",
        ],
        help="Controller checkpoint variant to load.",
    )
    parser.add_argument("--sets", type=int, default=2, help="Number of 8-step warm-up sets (1-3 recommended).")
    parser.add_argument("--device", default=None, help="Device (e.g. cuda or cpu; auto-detected by default).")
    parser.add_argument(
        "--prompt",
        default="Emma packed an umbrella before leaving home because dark clouds covered the sky. When the rain started,",
        help="Prompt used to compare text generation before and after steering.",
    )
    parser.add_argument(
        "--show-overdose",
        action="store_true",
        help="Also run 12 additional sets without resetting to demonstrate overdose and exact reset.",
    )
    args = parser.parse_args()

    sample_file = Path(__file__).resolve().parent / "examples" / "sample_passages.jsonl"
    samples = load_sample_passages(sample_file)

    print(f"Loading model & controller ({args.variant}) from: {args.model}")
    lm = SteeredLM.from_pretrained(args.model, variant=args.variant, device=args.device)
    print(f"Device: {lm.device} | Baseline exact: {lm.is_baseline_exact()}\n")

    # 1. Unmodified baseline evaluation
    base_loss = lm.loss(samples["target"])
    base_gen = lm.generate(args.prompt, max_new_tokens=48)
    print("[1] Baseline (OFF - frozen weights W_0)")
    print(f"    Target cross-entropy loss : {base_loss:.6f} nats/token")
    print(f"    Prompt completion         : {args.prompt} {base_gen.strip()}\n")

    # 2. Pre-inference warm-up steering (1-3 sets)
    res = lm.steer(samples["warmup"], sets=args.sets)
    steered_loss = lm.loss(samples["target"])
    steered_gen = lm.generate(args.prompt, max_new_tokens=48)
    print(f"[2] Steered (ON - {res.cumulative_sets} warm-up set(s), {res.steps_applied} forward-only updates)")
    print(f"    Relative weight shift     : {res.relative_displacement:.6f}")
    print(f"    Target cross-entropy loss : {steered_loss:.6f} nats/token (delta: {steered_loss - base_loss:+.6f})")
    print(f"    Prompt completion         : {args.prompt} {steered_gen.strip()}\n")

    # Optional: demonstrate continual over-accumulation ("caffeine overdose")
    if args.show_overdose:
        over = lm.steer(samples["warmup"], sets=12)
        over_loss = lm.loss(samples["target"])
        print(f"[Overdose Check] After {over.cumulative_sets} unreset sets ({over.cumulative_sets * 8} updates)")
        print(f"    Relative weight shift     : {over.relative_displacement:.6f}")
        print(f"    Target cross-entropy loss : {over_loss:.6f} nats/token (delta: {over_loss - base_loss:+.6f})\n")

    # 3. Exact reset back to W_0
    lm.reset()
    restored_loss = lm.loss(samples["target"])
    print("[3] Reset (back to W_0)")
    print(f"    Bit-exact baseline match  : {lm.is_baseline_exact()}")
    print(f"    Target cross-entropy loss : {restored_loss:.6f} nats/token (diff from [1]: {restored_loss - base_loss:+.8f})")


if __name__ == "__main__":
    main()
