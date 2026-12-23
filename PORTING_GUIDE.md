# Porting Blueprint for Coding Agents: Adapting Forward-Only Weight Modulation Across Model Scales and Architectures

> **Who this single-sheet blueprint is for:** Hand this file directly to your coding AI agent when adapting `weight_steering` beyond the bundled `58M` standard-MHA Llama reference model—including **7B–70B+ Dense GQA models (Qwen, Llama-3), Mixture-of-Experts (MoE), Multi-Head Latent Attention (MLA), Mamba / State-Space Models (SSM), hybrid backbones, or 4-bit/8-bit quantized deployments**.

---

## Core Design Principle: The 5-Signal Universal Interface

To avoid rewriting the controller for every model family, treat the external controller as an **architecture-agnostic local plasticity policy**. Any target layer or connection type can be steered if the host adapter supplies five quantities per controllable block:

1. **Addressable topology** — which physical parameter slice exists and whether it is active on the current input.
2. **Pre-synaptic input** — what entered the connection.
3. **Post-synaptic output** — what exited the connection.
4. **Prediction error** — how the model's output differed from the target on the warm-up window.
5. **Realized displacement** — how much the effective weight actually moved on the previous step.

---

## 1. Decouple Model Structure via an `ArchitectureAdapter` and `BlockSpec`

`weight_steering/host.py` (`BlockLayout`, line 18; `HostModel`, line 90) currently assumes every layer has the exact same `7` `nn.Linear` projections (`q, k, v, o, gate, up, down`) with standard multi-head attention (`num_key_value_heads == num_attention_heads`). Replace this rigid layout with a model-specific `ArchitectureAdapter` emitting standardized `BlockSpec` descriptors:

```python
BlockSpec(
    layer_id,           # int: topological depth index
    role_id,            # int / enum: logical projection or transition role
    head_id,            # int | None: attention query/KV head index
    expert_id,          # int | None: routed or shared MoE expert index
    parameter_ref,      # Parameter / buffer reference (deduplicated for tied weights)
    tensor_slice,       # slice / index tuple mapping logical block -> physical storage
    input_activation,   # detached pre-projection activation view
    output_activation,  # detached post-projection activation view
    active_mask,        # bool / token mask indicating whether this block fired
    routing_weight,     # optional per-token gate weight (MoE / gated hybrids)
)
```

| Target Architecture | Required `ArchitectureAdapter` Behavior |
|---|---|
| **Standard MHA** | Current `1:1` head partitioning (`Q, K, V` by output rows; `O` by input columns). |
| **GQA / MQA** (Qwen2.5/3, Llama-3) | Set per-role block counts `(H_q, H_kv, H_kv, H_q, 1, 1, 1)` and per-role head-ID denominators. **Critical shape fix in `extract_sensory()` (`host.py:210-212`):** `qk` multiplies `Q` post `[L, T, H_q*d]` with `K` post `[L, T, H_kv*d]`, and `vo` multiplies `V` post with `O` pre. With group ratio `g = H_q // H_kv`, `repeat_interleave(g)` `K`/`V` heads for `Q`/`O` co-activations and group-average `Q`/`O` down to `H_kv` for `K`/`V` co-activations. (Per-head `q_norm`/`k_norm` after `q_proj`/`k_proj` does not break linear hooks.) |
| **Mixture-of-Experts (MoE)** | Capture per-expert token routing assignments and gate weights. Note that implementations such as `Qwen3-MoE` pack experts into combined 3D parameter tensors evaluated via `F.linear` rather than separate `nn.Linear` submodules—standard `nn.Linear` forward hooks will miss them unless hooked at the expert dispatch / functional call boundary. |
| **MLA** (DeepSeek-V2/V3 style) | Define explicit block mappings between compressed KV latent down-projections, RoPE decoupled keys, and up-projection matrices. |
| **Fused QKV / Fused Gate-Up** | Map logical roles via `tensor_slice` views into the single physical fused weight matrix so updates and norms stay role-separated. |
| **Mamba / SSM** | Provide dedicated state-transition and projection sensors over SSM scan parameters and short convolution states rather than assuming attention heads. |
| **Hybrid Backbones** | Allow heterogeneous `BlockSpec` lists per layer (e.g., interspersed attention, SSM, and MoE layers). |
| **Weight-Tied Models** | Deduplicate `parameter_ref` targets so shared physical tensors are never updated twice in a single step. |
| **Quantized Models (4-bit / 8-bit)** | Keep quantized `W_0` immutable and maintain a high-precision delta buffer (Section 5). |

---

## 2. MoE Critical Trap: Spurious Updates to Inactive Experts

In the current local update law (`weight_steering/mechanics.py:55`, `local_hidden`), the `7`-channel feature tensor includes **RMS-normalized static weights `W / scale`** and **role-specific biases `b + f[:, 9 + role]`**.

A direct zero-activation diagnostic on the bundled `58M` `posthoc_rl` local law `phi` and Layer-0 weights—setting all activations, prediction errors, displacement history, and policy direction commands `a_u` strictly to zero—produces nonzero update proposals on **every single synapse**:

| Layer-0 Projection | Connections Receiving Nonzero Proposal (Zero-Activation Simulation) | Proposal RMS |
|---|---:|---:|
| `Gate` | `786,432 / 786,432` (`100%`) | `0.00342` |
| `Up` | `786,432 / 786,432` (`100%`) | `0.00117` |
| `Down` | `786,432 / 786,432` (`100%`) | `0.00419` |

*(Scope note: The table above is a verified analytical zero-activation check on the bundled Dense `58M` checkpoint. Hardware porting runs on GQA, MoE, MLA, SSM, or quantized models and multi-billion-parameter VRAM footprints below are architectural engineering projections rather than completed benchmarks.)*

**Mandatory MoE rules:**
1. **Hard-mask inactive experts (`active_mask == False`) out of weight writes:** Unrouted experts must suffer `0.0` bit change.
2. **Compute sensory moments strictly over routed tokens:** Never dilute an expert's activation statistics by averaging zeros over tokens routed elsewhere; retain `routing_weight` and original token positions for error alignment.
3. **Exclude inactive experts everywhere upstream:** Mask inactive blocks out of `BlockGeometry.allocation()` (`sum_u g_u^2 = 1` over *active* blocks only), Stage-1 imitation cosine denominators, Stage-2 RL action sampling, and contrast-space KL divergence.
4. **Persist local GRU memory by `expert_id`:** Do not scramble recurrent block states across dynamic active-expert lists.
5. **Freeze the router initially (4-stage rollout order):**
   * *(i)* Attention projections only → *(ii)* Attention + Shared Expert → *(iii)* Attention + active Routed Experts → *(iv)* Router unfreezing as a separate controlled study. Track expert-selection flip rate even when the router is frozen, since upstream layer shifts alter router inputs.

---

## 3. Prevent Host VRAM (`>100 GB`) and Controller Attention (`O(U^2)`) Blowups

Scaling up hits two distinct bottlenecks—one in the host workspace and one inside the controller itself:

### A. Host Feature Expansion & Multi-Buffer VRAM (`fused_triton.py`, `mechanics.py`, `steerer.py`)
* `can_use_triton()` (`fused_triton.py:20`) is currently gated to `num_layers == 12 and num_heads == 8` (with `8` hardcoded inside `_edge_kernel`). Any other shape falls back to pure-PyTorch `expand_local_law()` (`mechanics.py:96`), which stacks all layers (`host.proj`) and materializes `[blocks, d_out, d_in, 7]` plus `[..., 16]` at once—exceeding **`100 GB` VRAM** on a `9B` MLP alone.
  * **Fix:** Stream local-law evaluation **layer-by-layer / block-by-block** without `t.stack` across layers, or generalize `_edge_kernel` to parameterize `H_ROLE: tl.constexpr`.
* `SteeringWorkspace` (`steerer.py:100`) keeps `original` (FP32), `master` (FP32), `history` (FP32), and `live` (BF16-rounded) tensors plus a transactional `snapshot()` clone. At `7B–9B+`, keep `W_0` in pinned CPU RAM (or quantized storage) and store only active deltas on GPU.
* **Do NOT blindly assume `V+O`-only steering is lossless:** On our `58M` host (`slim/tables/effects.csv`), restricting the unscaled Episode-1 static shift from all `7` roles (`J = +0.009370`) to `V+O` (`+0.007481`) loses **`~20%`** of utility (`~14.4%` when displacement-matched to `D = 0.01095`), and `V+O` per-matrix rank-1 (`+0.005856`) loses **`~38%`** (`~21.9%` displacement-matched). Always profile per-role ablation utility on your target model before dropping roles.

### B. Controller Cross-Block Self-Attention Quadratic Scaling (`controller.py:246`)
`WeightController` runs full all-to-all self-attention across every controllable unit `U`, and `c_base` (`nn.Parameter(t.zeros(U))`) is sized to `U` (ratios below approximate the $U^2$ cross-block attention matrix term assuming uniform layers and all experts enumerated):

| Illustrative Backbone Configuration | Controllable Units `U` | Cross-Block Self-Attention Compute Ratio |
|---|---:|---:|
| Bundled `58M` (`12L`, `8H` Dense) | `420` | `1x` |
| `32L`, `32Q / 8KV` GQA Dense | `2,656` | `~40x` |
| `32L`, `32Q / 8KV`, `64` Routed Experts / Layer | `8,704` | `~429x` |
| `32L`, `32Q / 8KV`, `128` Routed Experts / Layer | `14,848` | `~1,250x` |

* **Fix for large Dense / MoE models:** Replace flat `U x U` self-attention with **hierarchical message passing**:
  `Global hub <-> Per-layer summaries <-> Attention / Expert-group summaries <-> Individual head/expert blocks <-> Shared 288-param local law phi`, and re-initialize / re-calibrate `c_base` whenever `U` changes.

---

## 4. Invalidate Stale Inference Caches When Weights Move or `.reset()` Runs

Mutating or resetting weights mid-session invalidates any cached state computed under earlier weights:

| Model / Serving Structure | Cached State Affected by Weight Update or `.reset()` |
|---|---|
| Standard Transformer | Key-Value (`KV`) cache |
| MLA (DeepSeek-style) | Compressed latent KV cache |
| Mamba / SSM | Recurrent SSM state & short-convolution history buffer |
| Recurrent / RWKV / Griffin | Recurrent hidden states |
| MoE | Routing history & expert buffer caches |
| Serving / Agent Engines | Shared prefix caches (vLLM / SGLang) & multi-turn session caches |

* **Baseline rule:** Always **discard and recompute** cached states after `steer()`, `apply_static_shift()`, or `reset()`. Only enable cache-preserving fast paths after measuring output divergence against full recomputation.

---

## 5. Quantized Backbones (4-bit / 8-bit): Separate Commanded vs. Realized Shifts

On 4-bit/8-bit hosts, small weight steps can vanish under integer rounding, and repeated in-place re-quantization accumulates irreversible drift that breaks `.reset()`.

* **Recommended layout:** Keep quantized `W_0` strictly read-only, maintain a high-precision delta buffer `DeltaW` (FP16/BF16/FP32 or low-rank/sparse blocks), and form `W_eff = dequant(W_0) + DeltaW` (or fused Epilogue addition).
* **Log four diagnostics:** (1) commanded displacement norm, (2) realized effective displacement norm seen by inference, (3) pre/post output logit shift, and (4) actual VRAM consumed by `DeltaW`.

---

## 6. Training Checkpoints, Calibration, and Empirical Guardrails

1. **Gradient Checkpointing & Forward Hooks (`host.py:150-155`, `trainer.py`):** `HostModel.forward()` already removes its forward hooks inside a `finally:` block before `HostModel.gradients()` invokes `torch.autograd.grad`, so sensory capture and teacher-gradient computation do not inherently require two separate forward passes. When enabling `gradient_checkpointing_enable()` on multi-billion-parameter hosts, explicitly verify `autograd.grad` compatibility, exact hook invocation count (`1x`, not `2x`), and peak VRAM savings.
2. **Re-calibrate `rho_0` and always benchmark against the offline static shift across scoring masks:** Sensitivity of logits to relative Frobenius weight shifts changes across scales; sweep `rho_0` from a smaller grid (`1e-4` to `2e-3`) strictly on calibration data disjoint from test. Then distill the calibration-averaged shift (`distill_static_shift()`) and tune scalar `alpha*`: compare both full-sequence utility and answer-only utility (`W_0 + alpha* mean(DeltaW)` vs. closed-loop warm-up) before deciding whether per-query closed-loop execution justifies its compute overhead.
3. **Test relational memorization empirically rather than assuming Dense limits everywhere:** On our `58M` dense host and training setup, novel `24`-pair country–capital binding scored `50.0%` both pre- and post-RL (with `2`-scalar error compression vs. training objective not yet causally separated). Whether input-routed architectures such as MoE—where different inputs activate distinct parameter subsets—reduce cross-item interference is an open empirical question worth testing directly.

---

## 7. Mandatory 11-Point Acceptance Checklist for Any Port

Require every item below to pass automated tests before trusting results on a new backbone:

| # | Verification Check | Pass Criterion |
|---:|---|---|
| 1 | **No-op parity** | Attaching the adapter/workspace with zero updates matches baseline logits/generation bit-for-bit. |
| 2 | **Block split & reassembly** | `assemble(blocks(W))` matches every target parameter tensor bit-for-bit (including GQA & fused slices). |
| 3 | **Non-target protection** | Embeddings, norms, frozen layers, and frozen routers have `0`-bit diff after steering. |
| 4 | **Inactive-expert protection** | Unrouted MoE experts have `0`-bit diff and are excluded from gain/KL/imitation denominators. |
| 5 | **Kernel & gradient parity** | Fast GPU/Triton kernels match FP64/FP32 CPU reference local-law math within tolerance. |
| 6 | **Bit-exact `.reset()`** | Weights, controller GRUs, feedback buffers, and step counters return bit-for-bit to initial state. |
| 7 | **Transactional rollback** | Injecting an exception mid-update restores the exact pre-call weights and controller state. |
| 8 | **Cache consistency** | Multi-turn generation after weight update/reset matches fresh KV/SSM cache recomputation. |
| 9 | **Leak-free calibration** | `rho_0`, block gains, `alpha*`, and baseline LRs are tuned strictly on calibration data disjoint from test. |
| 10 | **4-way efficacy benchmark** | Report Base `W_0` vs. Calibrated Static Shift (`0 ms`) vs. Closed-Loop vs. Utility-Matched Online SGD. |
| 11 | **Over-horizon endurance** | Measure spectral concentration, format retention, and representation cosine beyond the training horizon. |
