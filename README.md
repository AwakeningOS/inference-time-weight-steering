# Forward-Only Weight Modulation of a Frozen Transformer (`weight-steering`)

**[日本語ガイド (README_ja.md)](./README_ja.md)** | **[Hugging Face Weights](https://huggingface.co/AwakeningOS/inference-time-weight-steering)** | **[Paper (alphaXiv)](https://www.alphaxiv.org/abs/2612.inference-time-weight-steering)** | **[Archive (Zenodo)](https://doi.org/10.5281/zenodo.25553984)**

Official reference runtime and pretrained weights for **Forward-Only Weight Modulation of a Frozen Transformer: Short-Horizon Utility, Static Distillation, and Spectral Collapse** (*Yusuke Maeda, 2026*).

Provides a `57.68M`-parameter standard-MHA Llama language model, `6` trained `117,096`-parameter (`0.203%`) external weight controllers, and a **calibrated `0 ms` static weight shift** distilled offline from the controller's learned modulation direction—with bit-exact `.reset()` back to initial weights `W_0`.

> **Model Scope:** Bundled checkpoints and static shifts are strictly for the included `58M` standard-MHA Llama host. They cannot be plugged zero-shot into other backbones (such as Qwen-9B, Llama-3 GQA, MoE, MLA, or Mamba). If you want to adapt this mechanism to another model, hand **[`PORTING_GUIDE.md`](./PORTING_GUIDE.md)** directly to your coding AI agent.

---

## Overview (Verified on the Bundled 58M Host)

### Two Operating Modes
1. **Calibrated Static Shift (`lm.apply_static_shift()`, Recommended — `0 ms` per-query adaptation cost):**
   * Pre-merges the `16`-chain calibration-averaged Set-1 weight displacement scaled by `1.25` (`1.41 ms` one-time merge on RTX 3090, `+72.0 MiB` peak extra memory, `0` adaptation forward passes per query).
   * Achieves held-out `32`-chain mean utility **`J = +0.01126`** (`32/32` chains positive; `+0.00680` excluding `TimeTravel`; `+0.00528` excluding `TimeTravel` and formatting tokens), outperforming per-episode closed-loop warm-up on **`20/32` chains** (`p = 0.0358`; unscaled `1.0x` mean shift scores `J = +0.00937`).
   * Retains **`55.51%`** valid option-letter emission (`57.45%` unmodified base; `14.69%` greedy accuracy vs. `15.33%` base) on the fixed `463`-item multiple-choice panel, and shifts the decontaminated `170,472`-item zero-shot suite by **`+0.37 pt`** 6-task macro (`+0.12 pt` micro, `+0.07 pt` 4-task macro excluding `EWoK` and `GlobalPIQA`).
2. **Closed-Loop Pre-Inference Warm-Up (`lm.steer(warmup_texts, sets=1)`):**
   * Executes `8` forward-only weight updates (`40` LM forward passes, `0` LM backward passes, `634.4 ms` per set and `+965.6 MiB` peak transient workspace memory on RTX 3090) using activation statistics, two scalar prediction-error summaries, and weight-displacement feedback.
   * Under `1`-set episodic reset, achieves **`J = +0.01085`** (`32/32` chains positive across all token masks), `52.59%` valid option-letter rate on the fixed `463`-item panel, and `+0.51 pt` 6-task macro (`+0.11 pt` micro, `+0.10 pt` 4-task macro) on the `170,472`-item zero-shot suite.

### Strengths & Engineering Guarantees
* **Zero LM backpropagation at deployment:** Both `apply_static_shift()` and `steer()` modify weights without differentiating through the language model (Stage 1 controller training in `train_controller.py` uses offline teacher gradients, followed by forward-only Stage 2 RL).
* **Bit-exact reset & transactional rollback:** `.reset()` restores FP32 master weights to `W_0`, live inference weights to BF16-rounded `W_0`, and controller state to zero. `from_pretrained()` enforces SHA-256 and anchor checks, and both `steer()` and `apply_static_shift()` roll back bit-for-bit on any mid-call error.

### Limits & Empirical Trade-offs
* **Per-query closed-loop updates are not required for the primary gain:** Because the controller learns a largely input-invariant modulation pattern across all `84` matrices (restricting the static shift to `V/O` drops `J` to `+0.00748`), pre-merging the calibrated static shift gives slightly higher mean utility at zero per-query latency.
* **Comparison with online backpropagation:** Small-step `Utility-matched Online SGD` (`lr=0.00143`) achieves comparable 4-set utility (`J = +0.01781`) at `24x` smaller weight displacement (`D = 0.00160` vs. `0.03909`) and `52.38%` Set-4 valid option-letter rate (`200.2 ms` for `8` steps). Large-step `Online SGD` (`lr=0.1`) and `Online AdamW` (`lr=1.78e-4`, carry-over `weight_decay=0.01`) achieve much larger cross-entropy drops (`J = +0.25` / `+0.30`) at severe formatting cost (`5.67%` / `1.62%` Set-1 valid option-letter rate on the fixed `463`-item panel).
* **Task-dependent horizon & spectral collapse under carry-over:** Single-step local updates from the `288`-parameter elementwise network have full numerical rank (`506–512` across matrices; `64` per head block). Under unreset carry-over, `V/O` displacement energy progressively concentrates into the leading singular component (`60.0%` at Set 1 → `67.3%` at Set 4 → `78.6%` at Set 16): non-`TimeTravel` items turn negative by Set 4 (`-0.01009`), fixed-`463` valid option-letter rate drops to `37.74%`, and `8–16` unreset sets homogenize hidden states until `.reset()` is called.
* **No novel relational fact memorization:** On `24` counterbalanced fictional country–capital pairs, direct binary recall is `50.0%` (`0/48` assignment-reversal flips) for both pre-RL calibrated imitation and RL controllers (`>99.6%` pair-invariant displacement energy).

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
*(Note: While the Hugging Face repository is in private audit mode, authenticate via `huggingface-cli login` or pass `--model /path/to/local/hf_repo`.)*
```bash
# Compares [1] Baseline, [2] 0-ms Calibrated Static Shift, [3] Closed-Loop Warm-Up, and [4] Bit-Exact Reset:
python demo.py

# Run only the 0-ms calibrated static shift (or compare unscaled --static-scale 1.0):
python demo.py --mode static

# Closed-loop mode with explicit disjoint validation passages & paper-exact deterministic CUDA flags:
python demo.py --mode closed-loop --deterministic --separate-validation

# Demonstrate 14-set continual V/O over-accumulation and exact .reset() recovery:
python demo.py --show-overdose
```

### 3. Python API (`0 ms` Static Shift vs. Closed-Loop Warm-Up)

```python
from weight_steering import SteeredLM

lm = SteeredLM.from_pretrained(
    "AwakeningOS/inference-time-weight-steering",
    variant="posthoc_rl",
    # revision="<commit-hash>",  # optional: pin exact Hugging Face commit
    deterministic=True,          # optional: exact math-SDPA & TF32-off settings
)

prompt = "Emma packed an umbrella because dark clouds covered the sky. When the rain started,"
print("[OFF]   ", lm.generate(prompt, max_new_tokens=48))

# Option A (Recommended): 0-ms per-query Calibrated Static Shift (one-time ~1.4 ms merge)
try:
    sres = lm.apply_static_shift()  # loads verified posthoc_rl_ep1 at calibrated scale=1.25
    print(f"[STATIC] D={sres.relative_displacement:.6f} |", lm.generate(prompt, max_new_tokens=48))
finally:
    lm.reset()
    assert lm.is_baseline_exact()

# Option B: Closed-Loop Pre-Inference Warm-Up (8 forward-only updates / 40 forward passes)
warmup_texts = [
    "Water expands slightly as it freezes into solid ice because hydrogen bonds form an open hexagonal lattice.",
    "Plants absorb carbon dioxide through microscopic pores on the underside of their leaves called stomata.",
]
validation_texts = [
    "Atmospheric pressure declines steadily with altitude because a shorter column of air rests above higher elevations.",
    "A transformer steps alternating voltage up or down between two coils according to the ratio of their turns.",
]
try:
    res = lm.steer(warmup_texts, sets=1, validation_texts=validation_texts)
    print(f"[STEER]  D={res.relative_displacement:.6f} |", lm.generate(prompt, max_new_tokens=48, truncation="left"))
finally:
    lm.reset()
    assert lm.is_baseline_exact()
```

### 4. Switch Pretrained Controller Variants or Distill a Custom Static Shift
* Variants for `SteeredLM.from_pretrained(..., variant=...)`:
  * `"posthoc_rl"` *(default; includes bundled `posthoc_rl_ep1` static shift)* — Post-hoc Stage 1 imitation (`15.15M` tokens) + Stage 2 RL (`1` seed)
  * `"posthoc_imitation"` — Post-hoc Stage 1 imitation + 512-window gain calibration
  * `"cotrained_rl_seed1"` / `"cotrained_rl_seed2"` / `"cotrained_rl_seed3"` — Co-trained alongside `500M` pretraining + Stage 2 RL (`3` seeds)
  * `"cotrained_imitation"` — Co-trained Stage 1 imitation + 512-window gain calibration
* To distill a `0 ms` static shift from any loaded or newly trained controller across calibration chains:
  ```python
  delta = lm.distill_static_shift([chain_1, chain_2, chain_3], sets=1)
  lm.apply_static_shift(delta, scale=1.25)
  ```

### 5. Train a Controller & Run Regression Tests
```bash
python train_controller.py \
  --model AwakeningOS/inference-time-weight-steering \
  --corpus examples/train_passages.jsonl \
  --imitation-steps 200 --calibration-windows 32 --rl-updates 20 \
  --output-dir ./my_controller

# Standalone CPU unit tests (0 external downloads):
python -m pytest -q
# Full suite including 58M checkpoint & static-shift integration tests:
WEIGHT_STEERING_HF_PATH=/path/to/hf_repo python -m pytest -q
```

---

## Porting to Other Models (Unified Blueprint for Your Coding AI)

Want to adapt this mechanism to a different scale or architecture—such as **7B–70B+ Dense GQA (Qwen, Llama-3), Mixture-of-Experts (MoE), Multi-Head Latent Attention (MLA), Mamba / SSM, or 4-bit/8-bit quantized models**? Hand **[`PORTING_GUIDE.md`](./PORTING_GUIDE.md)** (Japanese: **[`PORTING_GUIDE_ja.md`](./PORTING_GUIDE_ja.md)**) directly to your coding AI agent. It consolidates our full architecture-agnostic porting blueprint into one sheet:

1. **Decouple model topology via `ArchitectureAdapter` & `BlockSpec`** (`host.py:18, 90, 210`): generalize beyond uniform `7`-projection MHA layers to GQA (fixing `qk`/`vo` head-group broadcasting), MoE (including packed `F.linear` experts as in `Qwen3-MoE`), MLA, fused QKV/Gate-Up slices, SSMs, hybrid layers, and tied weights.
2. **Mask inactive MoE experts (`mechanics.py:55`)**: because `local_hidden` reads static weights `W/scale` and role biases, even zero activations produce nonzero proposals across `100%` of synapses (`RMS 0.00117–0.00419` on Layer-0 checks). Mask unrouted experts out of writes, gain normalization, Stage-1 imitation, Stage-2 RL, and contrast-space KL, and freeze the router initially.
3. **Eliminate host VRAM (`>100 GB`) & controller `O(U^2)` attention bottlenecks (`fused_triton.py:20`, `controller.py:246`)**: stream local-law evaluation per block instead of all-layer PyTorch fallback, replace `4x` full FP32 workspace copies (profiling per-role utility first, as `V+O`-only static shifts lose `~20%` utility on `58M`), and replace flat `U x U` cross-block self-attention (`~40x` at `32L` GQA; `~429x–1,250x` on `64–128` expert MoE) with hierarchical pooling.
4. **Handle KV / MLA / SSM / prefix-cache invalidation, quantized `W_0 + DeltaW` rounding diagnostics, `gradient_checkpointing` hook verification (`host.py:150-155`), `0 ms` static-shift benchmarking, and the 11-point acceptance test checklist** — full tables and pass criteria in **[`PORTING_GUIDE.md`](./PORTING_GUIDE.md)**.

---

## Citation

```bibtex
@article{maeda2026weightsteering,
  title   = {Forward-Only Weight Modulation of a Frozen Transformer: Short-Horizon Utility, Static Distillation, and Spectral Collapse},
  author  = {Maeda, Yusuke},
  year    = {2026},
  url     = {https://www.alphaxiv.org/abs/2612.inference-time-weight-steering},
  doi     = {10.5281/zenodo.25553984}
}
```

## License

Apache License 2.0.
