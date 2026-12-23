#!/usr/bin/env python3
"""Quickstart demo for Forward-Only Weight Modulation (0-ms Static Shift & Closed-Loop Warm-Up)."""

import argparse
import json
from pathlib import Path

from weight_steering import SteeredLM


def load_sample_passages(path: Path) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {"warmup": [], "validation": [], "target": []}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        buckets.setdefault(row["split"], []).append(row["text"])
    return buckets


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 0-ms calibrated static shift and pre-inference warm-up steering demo.")
    parser.add_argument(
        "--model",
        default="AwakeningOS/inference-time-weight-steering",
        help="Hugging Face repo ID or local model directory.",
    )
    parser.add_argument(
        "--variant",
        default="posthoc_rl",
        help="Controller checkpoint variant to load (e.g. posthoc_rl, posthoc_imitation, cotrained_rl_seed1..3).",
    )
    parser.add_argument(
        "--mode",
        choices=("both", "static", "closed-loop"),
        default="both",
        help="Which modulation mode(s) to demonstrate (default: both).",
    )
    parser.add_argument(
        "--static-scale",
        type=float,
        default=None,
        help="Optional multiplier for the static shift (defaults to calibrated 1.25 for posthoc_rl_ep1).",
    )
    parser.add_argument("--sets", type=int, default=1, help="Number of 8-step warm-up sets for closed-loop mode.")
    parser.add_argument("--device", default=None, help="Device (e.g. cuda or cpu; auto-detected by default).")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable strict deterministic math-SDPA / TF32-off settings matching paper evaluation.",
    )
    parser.add_argument(
        "--separate-validation",
        action="store_true",
        help="Pass explicit disjoint validation_texts instead of shifted warm-up passages.",
    )
    parser.add_argument(
        "--prompt",
        default="Emma packed an umbrella before leaving home because dark clouds covered the sky. When the rain started,",
        help="Prompt used to compare text generation across modes.",
    )
    parser.add_argument(
        "--show-overdose",
        action="store_true",
        help="Also run additional unreset closed-loop sets up to 14 sets total to demonstrate V/O over-accumulation and reset.",
    )
    args = parser.parse_args()

    sample_file = Path(__file__).resolve().parent / "examples" / "sample_passages.jsonl"
    samples = load_sample_passages(sample_file)
    val_texts = samples["validation"] if (args.separate_validation and samples["validation"]) else None

    print(f"Loading model & controller from: {args.model}")
    lm = SteeredLM.from_pretrained(
        args.model,
        variant=args.variant,
        device=args.device,
        deterministic=args.deterministic,
    )
    print(f"Loaded variant: {lm.variant} | Device: {lm.device} | Baseline exact: {lm.is_baseline_exact()}\n")

    # 1. Unmodified baseline evaluation
    base_loss = lm.loss(samples["target"])
    base_gen = lm.generate(args.prompt, max_new_tokens=48)
    print("[1] Baseline (OFF - initial inference state)")
    print(f"    Target cross-entropy loss : {base_loss:.6f} nats/token")
    print(f"    Prompt completion         : {args.prompt} {base_gen.strip()}\n")

    # 2. 0-ms per-query Calibrated Static Shift (pre-merged offline controller displacement)
    if args.mode in ("both", "static"):
        try:
            sres = lm.apply_static_shift(scale=args.static_scale)
            static_loss = lm.loss(samples["target"])
            static_gen = lm.generate(args.prompt, max_new_tokens=48)
            print(
                f"[2] Static Shift (ON - '{sres.shift_name}', scale={sres.scale:.2f}, "
                "0 ms per-query adaptation overhead)"
            )
            print(f"    Relative weight shift     : {sres.relative_displacement:.6f}")
            print(f"    Target cross-entropy loss : {static_loss:.6f} nats/token (delta: {static_loss - base_loss:+.6f})")
            print(f"    Prompt completion         : {args.prompt} {static_gen.strip()}\n")
        except ValueError as exc:
            if args.mode == "static":
                raise
            print(f"[2] Static Shift skipped ({exc})\n")
        finally:
            lm.reset()

    # 3. Pre-inference Closed-Loop Warm-Up Steering
    if args.mode in ("both", "closed-loop") or args.show_overdose:
        res = lm.steer(samples["warmup"], sets=args.sets, validation_texts=val_texts)
        steered_loss = lm.loss(samples["target"])
        steered_gen = lm.generate(args.prompt, max_new_tokens=48)
        print(f"[3] Closed-Loop Warm-Up (ON - {res.cumulative_sets} set(s), {res.steps_applied} forward-only updates)")
        print(f"    Relative weight shift     : {res.relative_displacement:.6f}")
        print(f"    Target cross-entropy loss : {steered_loss:.6f} nats/token (delta: {steered_loss - base_loss:+.6f})")
        print(f"    Prompt completion         : {args.prompt} {steered_gen.strip()}\n")

        if args.show_overdose:
            extra_sets = max(1, 14 - res.cumulative_sets)
            over = lm.steer(samples["warmup"], sets=extra_sets, validation_texts=val_texts)
            over_loss = lm.loss(samples["target"])
            print(f"[Overdose Check] After {over.cumulative_sets} unreset sets ({over.cumulative_sets * 8} updates)")
            print(f"    Relative weight shift     : {over.relative_displacement:.6f}")
            print(f"    Target cross-entropy loss : {over_loss:.6f} nats/token (delta: {over_loss - base_loss:+.6f})\n")

    # 4. Exact reset back to initial inference state
    lm.reset()
    restored_loss = lm.loss(samples["target"])
    print("[4] Reset (back to initial inference state)")
    print(f"    Bit-exact baseline match  : {lm.is_baseline_exact()}")
    print(f"    Target cross-entropy loss : {restored_loss:.6f} nats/token (diff from [1]: {restored_loss - base_loss:+.8f})")


if __name__ == "__main__":
    main()
