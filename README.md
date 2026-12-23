# Inference-Time Weight Steering

**[日本語ガイド (README_ja.md)](./README_ja.md)** | **[Hugging Face Weights](https://huggingface.co/AwakeningOS/inference-time-weight-steering)** | **[Paper (alphaXiv)](https://www.alphaxiv.org/abs/2612.inference-time-weight-steering)** | **[Archive (Zenodo)](https://doi.org/10.5281/zenodo.25553984)**

A compact external weight-steering circuit (`0.2%` of host model size) that pre-adjusts a frozen Transformer's linear weights during a short forward-only warm-up phase before answering—acting as a recoverable **"caffeine switch"** for inference harnesses.

---

## Overview

### What It Does (Effects)
* **Wakes up existing knowledge:** Sharpens prediction accuracy on unseen passages and lifts general zero-shot benchmark scores (`+0.48 pt` across 170,472 zero-shot items on the released 58M Llama-architecture base model).
* **Pre-inference warm-up boost:** Applies `1` to `3` short warm-up sets (`8` forward-only weight updates per set) on support passages before running normal static inference.
* **Instant lossless reset:** Calling `.reset()` snaps all `84` steered weight matrices back to the exact initial frozen weights `W_0` with zero residual drift.

### Strengths
* **Zero LM backpropagation at deployment:** Once the controller is trained, test-time weight updates use only forward-pass activation summaries, scalar prediction errors, and displacement feedback.
* **Preserves output formatting:** Unlike on-the-fly backpropagation (online SGD/AdamW), which easily overfits recent phrasing and breaks answer formatting, external steering lifts general focus while keeping output habits intact.
* **Post-hoc trainable on finished models:** Does not need to co-train alongside LLM pretraining from scratch—a dedicated controller can be trained afterward on an already-frozen model via gradient imitation + reinforcement learning.
* **Runs everywhere:** Uses fused Triton kernels automatically on Linux CUDA GPUs and falls back seamlessly to pure PyTorch on CPU / macOS / Windows.

### Usage Rules & Notes
* **Caffeine, not fact memory:** Does not memorize newly introduced facts into weights; use it as a temporary focus booster rather than a knowledge database.
* **Keep within `1–3` sets, then reset:** Effectiveness peaks around `3` sets (`24` updates). Stacking `8–16` consecutive sets without resetting over-accumulates the same `V/O` weight direction ("caffeine overdose") and degrades outputs until `.reset()` is called.
* **Controller training vs. deployment:** Deploying a trained controller uses zero LM backpropagation, whereas training a new controller for a model (`train_controller.py`) uses teacher gradients during Stage 1 imitation learning followed by Stage 2 reinforcement learning.
* **Architecture scope:** Pretrained weights released on Hugging Face are for the `58M`-parameter (`12`-layer, `8`-head) Llama-architecture model from the paper; training a new controller supports standard multi-head `LlamaForCausalLM` models (`num_key_value_heads == num_attention_heads`).

---

## Setup & Usage

### 1. Install
```bash
git clone https://github.com/AwakeningOS/inference-time-weight-steering.git
cd inference-time-weight-steering
pip install -e .
```
*(Optional on Linux + NVIDIA GPU for fused kernel acceleration: `pip install -e ".[triton]"`)*

### 2. Run the Quickstart Demo
Downloads the 58M base model and post-hoc controller automatically from Hugging Face, compares baseline (`OFF`) vs. steered (`ON`, 2 warm-up sets), and verifies bit-exact `.reset()`:
```bash
python demo.py
```
* Try different doses (`1` to `3` sets): `python demo.py --sets 3`
* Watch the `14`-set overdose and instant `100%` `.reset()` recovery: `python demo.py --show-overdose`

### 3. Integrate into Python / Your Inference Harness
Use `SteeredLM` as an ON/OFF booster switch around hard reasoning steps:

```python
from weight_steering import SteeredLM

# 1. Load frozen base LM + external weight controller from Hugging Face
lm = SteeredLM.from_pretrained("AwakeningOS/inference-time-weight-steering")

# 2. Normal operation (OFF): run unmodified frozen weights
print(lm.generate("Emma packed an umbrella because dark clouds covered the sky. When the rain started,"))

# 3. Booster ON: run 1-3 warm-up sets (8 forward-only updates per set) before target inference
warmup_passages = [
    "Water expands slightly as it freezes into solid ice because hydrogen bonds form an open hexagonal lattice.",
    "Plants absorb carbon dioxide through microscopic pores on the underside of their leaves called stomata.",
]
result = lm.steer(warmup_passages, sets=2)
print(f"Applied {result.steps_applied} updates (relative shift: {result.relative_displacement:.5f})")

# 4. Run inference or evaluate cross-entropy loss on the steered weights
print(lm.generate("Emma packed an umbrella because dark clouds covered the sky. When the rain started,"))
print("Loss (nats/token):", lm.loss(["Sound cannot travel through the vacuum of outer space."]))

# 5. Reset cleanly back to 100% bit-exact original weights W_0
lm.reset()
assert lm.is_baseline_exact()
```

### 4. Switch Pretrained Controller Variants
Pass `variant=` to `SteeredLM.from_pretrained(...)` or `--variant` to `demo.py`:
* `"posthoc_rl"` *(default)* — Trained post-hoc on the frozen 58M LM (`15.15M` tokens Stage 1 imitation + Stage 2 RL)
* `"posthoc_imitation"` — Post-hoc Stage 1 imitation + gain calibration only
* `"cotrained_rl_seed1"` / `"cotrained_rl_seed2"` / `"cotrained_rl_seed3"` — Co-trained alongside 500M pretraining + Stage 2 RL
* `"cotrained_imitation"` — Co-trained Stage 1 imitation + gain calibration only

### 5. Train a Dedicated Controller on Your Own Corpus
To train a new post-hoc controller (Stage 1 gradient imitation → block-gain & step-scale calibration → Stage 2 closed-loop RL) on a plain `.txt` or `.jsonl` (`{"text": "..."}`) corpus:

```bash
python train_controller.py \
  --model AwakeningOS/inference-time-weight-steering \
  --corpus examples/sample_passages.jsonl \
  --imitation-steps 1000 \
  --calibration-windows 128 \
  --rl-updates 100 \
  --output-dir ./my_controller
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
