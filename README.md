# Inference-Time Weight Steering

**[日本語ガイド (README_ja.md)](./README_ja.md)** | **[Hugging Face Weights](https://huggingface.co/AwakeningOS/inference-time-weight-steering)** | **[Paper (alphaXiv)](https://www.alphaxiv.org/abs/2612.inference-time-weight-steering)** | **[Archive (Zenodo)](https://doi.org/10.5281/zenodo.25553984)**

An external weight-steering circuit (`0.203%` of host model size, `117,096` parameters) that pre-adjusts a frozen `58M`-parameter Transformer's linear weights during a short forward-only warm-up phase before target inference—acting as a recoverable short-burst booster switch.

---

## Overview

### Effects (Measured on the 58M Host Model)
* **Short-burst prediction gain under single-set reset:** Pre-adjusts all `84` linear projection matrices (`420` blocks) before answering. Under `1`-set reset operation, `4`-episode mean utility (`J`) is positive across all `32` evaluated held-out chains (`32/32`), including after excluding narrative-rewriting `TimeTravel` items and formatting tokens.
* **Zero-shot benchmark shift:** Across `170,472` zero-shot items (after excluding `250` items under the paper's overlap filter; evaluated on `1` post-hoc controller seed across `4` chains after Set 4), equal-weight 6-task macro accuracy rises by `+0.48 pt` (`50.61% → 51.09%`; `+0.26 pt` equal-weight micro average across all `170,472` items).
* **Bit-exact reset to initial inference state:** Calling `.reset()` restores FP32 master weights to `W_0`, live inference weights to the initial BF16-rounded `W_0`, and controller memory/feedback to zero.

### Strengths
* **Zero LM backpropagation at deployment:** Once trained, test-time weight updates use only forward-pass activation summaries, two scalar output-error signals, and weight-displacement feedback (`40` host forward passes per `8`-update set).
* **Less format degradation than the evaluated online SGD/AdamW baselines:** Across `463` pooled multiple-choice items (Sets 1–4), valid option-letter generation drops less than the evaluated online backpropagation baselines (`57.45%` base → `45.79%` post-hoc steering, vs. `18.79%` Online SGD and `9.94%` Online AdamW [`weight_decay=0.01` under carry-over, `0.0` under reset]; on Set 3's `125` items alone: `53.60%` base → `33.60%` post-hoc steering, vs. `16.00%` SGD and `8.80%` AdamW).
* **Post-hoc trainable on a frozen model:** Does not require co-training from scratch during `500M`-token LM pretraining; the default controller (`posthoc_rl`) was trained afterward on the frozen `58M` LM using `15.15M` tokens of Stage 1 gradient imitation followed by Stage 2 reinforcement learning.
* **Transactional safety & checksum verification:** `SteeredLM.from_pretrained()` pins repository revisions atomically and enforces controller SHA-256 verification and explicit anchor presence; `steer()` validates inputs upfront and snapshots the workspace (`~468 MiB` across `master`/`live`/`history` buffers on the `58M` host) to roll back weights and controller state bit-for-bit if an exception occurs mid-update.

### Limits & Usage Rules
* **No evidence of novel fact memorization:** On the evaluated co-trained `24`-pair fictional country–capital benchmark, direct binary recall was `50.0%` (chance). Use it as a temporary focus adjustment rather than a factual memory store.
* **Recommended dose (`1` set + `.reset()`):** Single-set steering followed by `.reset()` is the most reliable operating mode. Continual carry-over peaks around Set 3 only on the mixed cross-entropy suite (`TimeTravel`-driven), and stacking `8–16` unreset sets over-accumulates a dominant singular direction in `V/O` projections, collapsing representations until `.reset()` is called.
* **Compute & training trade-offs:** In the paper's benchmark harness on an RTX 3090 (`v81_fusion`), one `8`-update set took `644.5 ms` (`40` host forward passes) vs. `200.2 ms` for `8` steps of Online SGD (excluding `SteeredLM.steer()`'s defensive rollback snapshot overhead). Deploying a trained controller uses zero LM backpropagation, whereas training a new controller (`train_controller.py`) uses teacher gradients during Stage 1 imitation learning.
* **Backend numerical determinism:** Fused Triton (Linux CUDA) and pure PyTorch reference execution agree closely (`~0.001%` relative update difference on step 1; `~1.3%` after 8 steps) rather than bit-for-bit across backends. Pass `deterministic=True` to `SteeredLM.from_pretrained(...)` on CUDA to match the paper's math-SDPA / TF32-off settings.

---

## Setup & Usage

### 1. Install
```bash
git clone https://github.com/AwakeningOS/inference-time-weight-steering.git
cd inference-time-weight-steering
pip install -e .
```
*(Optional on Linux + NVIDIA GPU for fused Triton kernels: `pip install -e ".[triton]"`; for running tests: `pip install -e ".[dev]"`)*

### 2. Run the Quickstart Demo
*(Note: If the Hugging Face model repository is in private review mode, authenticate via `huggingface-cli login` or pass `--model /path/to/local/hf_repo`.)*
```bash
python demo.py
```
* Pass explicit disjoint validation passages (matching the paper's 3-way split protocol): `python demo.py --separate-validation`
* Match exact paper deterministic CUDA settings: `python demo.py --deterministic --separate-validation`
* Demonstrate `14`-set continual over-accumulation and `.reset()` recovery: `python demo.py --show-overdose`

### 3. Integrate into Python (`try ... finally` Reset Pattern)
Pin `revision` for reproducible remote loading, supply disjoint `warmup_texts` and `validation_texts`, and reset inside a `finally` block:

```python
from weight_steering import SteeredLM

lm = SteeredLM.from_pretrained(
    "AwakeningOS/inference-time-weight-steering",
    variant="posthoc_rl",
    # revision="<commit-hash>",  # optional: pin exact Hugging Face commit
    deterministic=True,          # optional: exact math-SDPA & TF32-off settings
)

warmup_texts = [
    "Water expands slightly as it freezes into solid ice because hydrogen bonds form an open hexagonal lattice.",
    "Plants absorb carbon dioxide through microscopic pores on the underside of their leaves called stomata.",
]
validation_texts = [
    "Atmospheric pressure declines steadily with altitude because a shorter column of air rests above higher elevations.",
    "A transformer steps alternating voltage up or down between two coils according to the ratio of their turns.",
]

prompt = "Emma packed an umbrella because dark clouds covered the sky. When the rain started,"
print("[OFF]", lm.generate(prompt, max_new_tokens=48))

lm.reset()
try:
    res = lm.steer(warmup_texts, sets=1, validation_texts=validation_texts)
    print(f"Applied {res.steps_applied} updates (relative shift: {res.relative_displacement:.6f})")
    print("[ON] ", lm.generate(prompt, max_new_tokens=48, truncation="left"))
finally:
    lm.reset()
    assert lm.is_baseline_exact()
```
*(Note: If `validation_texts` is omitted, `steer()` shifts `warmup_texts` by one position as a convenience fallback for quick demos.)*

### 4. Switch Pretrained Controller Variants
Pass `variant=` to `SteeredLM.from_pretrained(...)` or `--variant` to `demo.py`:
* `"posthoc_rl"` *(default)* — Trained post-hoc on the frozen `58M` LM (`15.15M` tokens Stage 1 imitation + Stage 2 RL, `1` seed)
* `"posthoc_imitation"` — Post-hoc Stage 1 imitation + 512-window gain calibration only
* `"cotrained_rl_seed1"` / `"cotrained_rl_seed2"` / `"cotrained_rl_seed3"` — Co-trained alongside `500M` pretraining + Stage 2 RL (`3` seeds)
* `"cotrained_imitation"` — Co-trained Stage 1 imitation + 512-window gain calibration only

### 5. Train a Dedicated Controller on Disjoint Text
`examples/train_passages.jsonl` provides `80` unique training passages strictly disjoint from `examples/sample_passages.jsonl` (`>= 68` unique post-tokenization passages per 4-set RL chain, with `target`/`test`/`eval` splits automatically rejected):

```bash
python train_controller.py \
  --model AwakeningOS/inference-time-weight-steering \
  --corpus examples/train_passages.jsonl \
  --imitation-steps 200 \
  --calibration-windows 32 \
  --rl-updates 20 \
  --output-dir ./my_controller
```

### 6. Run the Regression Test Suite
Standalone unit tests run immediately without downloading `58M` checkpoints; to also run full `58M` checkpoint integration tests, point `WEIGHT_STEERING_HF_PATH` at a local snapshot of the Hugging Face repository:
```bash
python -m pytest -q
# With local 58M weights:
WEIGHT_STEERING_HF_PATH=/path/to/hf_repo python -m pytest -q
```

---

## Citation

```bibtex
@article{maeda2026weightsteering,
  title   = {Learning to Steer Frozen Transformer Weights at Inference Time Without Backpropagation},
  author  = {Maeda, Yusuke},
  year    = {2026},
  url     = {https://www.alphaxiv.org/abs/2612.inference-time-weight-steering},
  doi     = {10.5281/zenodo.25553984}
}
```

## License

Apache License 2.0.
