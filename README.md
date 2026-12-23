# Forward-Only Weight Modulation of a Frozen Transformer (`weight-steering`)

**[日本語ガイド (README_ja.md)](./README_ja.md)** | **[Hugging Face Weights](https://huggingface.co/AwakeningOS/inference-time-weight-steering)** | **[Paper (alphaXiv)](https://www.alphaxiv.org/abs/2612.inference-time-weight-steering)** | **[Archive (Zenodo)](https://doi.org/10.5281/zenodo.25553984)**

Reference runtime and pretrained checkpoints for **Forward-Only Weight Modulation of a Frozen Transformer: Short-Horizon Utility, Static Distillation, and Spectral Collapse** (*Yusuke Maeda, 2026*).

Includes a frozen `57.68M`-parameter standard-MHA Llama language model, `6` trained `117,096`-parameter (`0.203%` of host size) external weight controllers, and a **calibrated static weight shift** (`0 ms` per-query adaptation cost after one-time merge) with bit-exact `.reset()` back to initial weights `W_0`.

> **Model Scope:** Bundled weights and static shifts are built specifically for the included `58M` standard-MHA Llama model and cannot be plugged zero-shot into other backbones (such as Qwen-9B, Llama-3 GQA, MoE, MLA, or Mamba). To adapt this mechanism to another architecture, pass **[`PORTING_GUIDE.md`](./PORTING_GUIDE.md)** directly to your coding AI agent.

---

## Capabilities, Strengths, and Limits (Verified on the 58M Host)

### What It Does
* **Zero-overhead static weight shift (`lm.apply_static_shift()`, recommended default):** Merges an offline-calibrated weight shift once (`120.5 ms` via verified local API; `1.41 ms` GPU-resident array fold), then runs with **`0 ms` per-query adaptation cost**. Improves full-sequence cross-entropy on all `32/32` test chains (`J = +0.01126`) and nudges `170,472`-item zero-shot accuracy up by `+0.37 pt` (6-suite macro).
* **Forward-only pre-inference warm-up (`lm.steer(warmup_texts, sets=1)`):** Runs `8` forward-only weight updates (`40` forward passes, `634.4 ms` on RTX 3090) before answer generation while keeping weights fixed during generation. Improves all `32/32` chains under single-set reset (`J = +0.01085`, zero-shot 6-suite macro `+0.51 pt`).
* **Spectral collapse diagnosis & recovery:** Isolates progressive `V/O` top-1 singular concentration under unreset carry-over. Removing Set-4 leading `V/O` components (norm-restored) lifts degraded multiple-choice valid-label emission from `37.74%` to `70.84%` and cuts Set-16 excess cross-entropy over base by `95.2%`.

### Engineering Guarantees
* **Zero LM backpropagation at deployment:** Neither `apply_static_shift()` nor `steer()` differentiates through the language model at deployment. (Offline teacher gradients are used only during Stage-1 imitation in `train_controller.py`, followed by forward-only Stage-2 RL.)
* **Bit-exact `.reset()` and atomic rollback:** `.reset()` restores all `84` steered matrices (FP32 master and BF16-rounded live buffers), history tensors, and controller states bit-for-bit to `W_0`. SHA-256 checksums and anchor presence are verified on load, and any mid-update exception rolls back automatically.

### Important Limits
* **No verified per-input adaptation advantage (prefer the static shift):** On the primary full-sequence metric, the one-time static shift slightly outperforms per-episode closed-loop warm-up (`+0.01126` vs. `+0.01085`, `p = 0.0358`). While closed-loop warm-up scores higher on answer spans alone, cross-chain transplanted weights retain almost the entire difference (`+0.02596`), so input-specific adaptation remains unestablished.
* **Does not memorize new facts:** On `24` counterbalanced fictional country–capital pairs, binary recall stays at chance (`50.0%`, `0/48` assignment-reversal flips).
* **Multi-set carry-over degrades output formatting:** Carrying updates across `4` unreset sets lowers valid option-letter emission on the fixed `463`-item panel from `57.45%` to `37.74%` (greedy accuracy `15.33% -> 11.23%`, vs. `55.51%` valid labels for the static shift). If you run closed-loop warm-up, call `.reset()` after each set.
* **Small-step backpropagation is more efficient when gradients are available:** Calibrated small-step `Online SGD` reaches higher utility (`J = +0.01277` reset; `+0.01781` carry-over) in less time (`200.2 ms`) and at `24.5x` smaller weight displacement than closed-loop forward-only RL.

---

## Setup & Usage

1. **Install the package**
   ```bash
   git clone https://github.com/AwakeningOS/inference-time-weight-steering.git
   cd inference-time-weight-steering
   pip install -e .
   ```
   *(Optional on Linux + CUDA GPU for fused Triton kernels: `pip install -e ".[triton]"`; for running tests: `pip install -e ".[dev]"`.)*

2. **Run the quickstart demo**
   *(If loading from a private Hugging Face mirror, run `huggingface-cli login` first or pass `--model /path/to/local/hf_repo`.)*
   ```bash
   # Compare [1] Baseline, [2] 0-ms Static Shift, [3] Closed-Loop Warm-Up, and [4] Bit-Exact Reset:
   python demo.py

   # Run only the 0-ms calibrated static shift:
   python demo.py --mode static

   # Run closed-loop warm-up with paper-exact deterministic flags & disjoint validation texts:
   python demo.py --mode closed-loop --deterministic --separate-validation

   # Demonstrate 14-set unreset V/O over-accumulation and exact .reset() recovery:
   python demo.py --show-overdose
   ```

3. **Use from Python (`0 ms` Static Shift vs. Closed-Loop Warm-Up)**
   ```python
   from weight_steering import SteeredLM

   lm = SteeredLM.from_pretrained(
       "AwakeningOS/inference-time-weight-steering",
       variant="posthoc_rl",
       deterministic=True,
   )

   prompt = "Emma packed an umbrella because dark clouds covered the sky. When the rain started,"
   print("[OFF]   ", lm.generate(prompt, max_new_tokens=48))

   # Option A (Recommended): One-time verified static merge (~120.5 ms API), 0 ms/query thereafter
   try:
       sres = lm.apply_static_shift()  # applies posthoc_rl_ep1 at calibrated scale=1.25
       print(f"[STATIC] D={sres.relative_displacement:.6f} |", lm.generate(prompt, max_new_tokens=48))
   finally:
       lm.reset()
       assert lm.is_baseline_exact()

   # Option B: Single-set closed-loop warm-up (8 forward-only updates / 40 forward passes)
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

4. **Switch controller variants or distill a custom static shift**
   * Available `variant` names: `"posthoc_rl"` (default; includes `posthoc_rl_ep1` static shift), `"posthoc_imitation"`, `"cotrained_rl_seed1"`, `"cotrained_rl_seed2"`, `"cotrained_rl_seed3"`, `"cotrained_imitation"`.
   * Distill a static shift from calibration chains with disjoint validation chains:
     ```python
     delta = lm.distill_static_shift(
         [warm_chain_1, warm_chain_2, warm_chain_3],
         sets=1,
         validation_chains=[val_chain_1, val_chain_2, val_chain_3],
     )
     lm.apply_static_shift(delta, scale=1.0)  # select scale (e.g. 0.75, 1.0, 1.25) on held-out calibration data
     ```

5. **Train a new controller & run tests**
   ```bash
   python train_controller.py \
     --model AwakeningOS/inference-time-weight-steering \
     --corpus examples/train_passages.jsonl \
     --imitation-steps 200 --calibration-windows 32 --rl-updates 20 \
     --output-dir ./my_controller

   # Standalone CPU unit tests (0 external downloads):
   python -m pytest -q
   # Full 11-test integration suite with local Hugging Face weights:
   WEIGHT_STEERING_HF_PATH=/path/to/hf_repo python -m pytest -q
   ```

---

## Porting to Other Models (Blueprint for Your Coding AI)

To adapt this mechanism to **7B–70B+ Dense GQA (Qwen, Llama-3), Mixture-of-Experts (MoE), Multi-Head Latent Attention (MLA), Mamba / SSM, or 4-bit/8-bit quantized models**, hand **[`PORTING_GUIDE.md`](./PORTING_GUIDE.md)** (Japanese: **[`PORTING_GUIDE_ja.md`](./PORTING_GUIDE_ja.md)**) directly to your coding AI agent. It covers:

1. **`ArchitectureAdapter` & `BlockSpec` decoupling** (`host.py:18, 90, 210`) for GQA head-group broadcasting, MoE (including packed `F.linear` experts as in `Qwen3-MoE`), MLA, fused QKV/Gate-Up slices, SSMs, and tied weights.
2. **Inactive MoE expert masking** (`mechanics.py:55`), preventing static weight and role-bias terms from updating unrouted experts (`RMS 0.00117–0.00419` nonzero proposals at zero activation).
3. **VRAM (`>100 GB`) and controller `O(U^2)` self-attention scaling** (`fused_triton.py:20`, `controller.py:246`) via block-streaming evaluation, delta-only workspaces, and hierarchical block pooling.
4. **KV / MLA / SSM / prefix-cache invalidation**, quantized `W_0 + DeltaW` diagnostics, `gradient_checkpointing` hook verification, `0 ms` static-shift baselines, and the **11-point acceptance test suite**.

---

## Reference Benchmarks & Audit Notes (Paper v4)

| Condition | Full-Seq `J` (`32` Chains) | Strict Non-Story `J` | Exploratory Answer `J` | RTX 3090 Cost | Fixed-463 Valid Lbl. / Greedy | 170,472 Zero-Shot (`6`-Macro / Micro / `4`-Macro) |
|---|---:|---:|---:|---|---:|---:|
| Unmodified Base (`W_0`) | `+0.00000` | `+0.00000` | `+0.00000` | `0 ms/query` | `57.45%` / `15.33%` | `50.61%` / `61.44%` / `51.23%` |
| **Static Shift Ep. 1 (`1.25x`)** | **`+0.01126`** | `+0.00528` | `+0.02151` | **`0 ms/query`** post-merge | **`55.51%`** / `14.69%` | `+0.37` / `+0.12` / `+0.07 pt` |
| Closed-Loop `posthoc_rl` (1-Set Reset) | `+0.01085` | **`+0.00544`** | **`+0.02616`** | `634.4 ms` (`40` fwd) | `52.59%` / `14.85%` | **`+0.51`** / `+0.11` / **`+0.10 pt`** |
| Closed-Loop `posthoc_rl` (4-Set Carry) | `+0.01520` | `+0.00034` | `+0.04612` | `629.4 ms/set` | `37.74%` / `11.23%` | `+0.48` / **`+0.26`** / `-0.26 pt` |
| Utility-Matched SGD (Carry, `lr=1.43e-3`) | `+0.01781` | `+0.00933` | — | `200.2 ms` (`8` fwd/bwd) | `52.38%` / `13.17%` | `+0.21` / `+0.05` / `+0.00 pt` |

* **Parameter & timing breakdown:** Controller totals `117,096` parameters (including the `288`-parameter shared elementwise local rule; `116,226` active on the non-gated deterministic write path). Static shift calibration uses `16` RL-split chains disjoint from the `32` test chains (`1` post-hoc seed; unscaled `1.0x` shift scores `+0.00937`; `V/O`-only loses `~20%` unscaled and `~14.4%` at matched `D = 0.01095`). One-time static application on RTX 3090 takes `1.41 ms` (`+72.0 MiB`) for GPU-resident FP32 folding, `12.5 ms` (`+924.1 MiB`) from a GPU tensor dict, or `120.5 ms` (`+960.1 MiB` peak transient snapshot) via SHA-256-verified `lm.apply_static_shift()`; closed-loop public API averages `681.8 ms` (`+965.6 MiB`).
* **Exploratory answer-span controls:** Under strict non-story masking, no difference is detected between reset and Episode-1 static (`p_Holm = 0.665`). On teacher-forced answer spans (`Answer:` to before EOS), reset leads Episode-1 static (`+0.02616` vs. `+0.02151`, `30/32` chains; `+0.02269` vs. `+0.01903` non-story; equal-item `B - L` `+0.02571` vs. `+0.02720`), but adjacent-chain transplantation retains `+0.02596` (`29/32`), unscaled Episode-3 static reaches `+0.03793` (`2.44x` larger `D`), first answer tokens favor Episode-1 static (`+0.03388` vs. `+0.02539`), and no episodic-reset advantage is detected after excluding exact `4`-token prompt matches (`+0.01607` vs. `+0.01744`).
* **Backpropagation & spectral details:** Utility-Matched Online SGD uses separately calibrated learning rates of `0.00253` (`0.00252548`) for episodic reset (`J = +0.01277`, `D = 0.00100`, `p_Holm = 0.00154`) and `0.00143` (`0.00143301`) for 4-set carry-over (`D = 0.00160`, valid labels `54.75%` Set 1 -> `52.38%` Set 4); large-step Online SGD (`lr=0.1`) and Online AdamW (`lr=1.78e-4`, carry-over `weight_decay=0.01`) reach `J = +0.25` / `+0.30` but drop Set-1 valid labels to `5.67%` / `1.62%`. Step-1 matrix updates have near-full numerical rank (`506–512`, `195/336` at `512`, block rank `64`) with `60.8%` initial `V/O` top-1 share; unreset carry-over concentrates `V/O` top-1 energy from `60.0%` (Set 1) to `67.3%` (Set 4, non-`TimeTravel` `-0.01009`) and `78.6%` (Set 16), and norm-restored Set-4 `V/O` top-1 removal cuts Set-16 excess cross-entropy by `95.24%` (`48` items) and `95.17%` (`1,024` items) while lifting Set-4 greedy MC accuracy from `11.23%` to `14.31%` (below `15.33%` base).

---

## Citation & License

```bibtex
@article{maeda2026weightsteering,
  title   = {Forward-Only Weight Modulation of a Frozen Transformer: Short-Horizon Utility, Static Distillation, and Spectral Collapse},
  author  = {Maeda, Yusuke},
  year    = {2026},
  url     = {https://www.alphaxiv.org/abs/2612.inference-time-weight-steering},
  doi     = {10.5281/zenodo.25553984}
}
```

Apache License 2.0.
