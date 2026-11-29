<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# ZAYA1-8B (arch `zaya`) on Loom (engine#3322)

- `zaya_oracle.py`: f64 reference for one decoder layer, from our llama.cpp fork's `src/models/zaya.cpp` (read 2026-11-22).
  It covers CCA attention (2-tap depthwise + grouped conv over the raw Q|K stream with carried state, Q/K mean mixing,
  per-head RMS norm with k_scale, NEOX rope on 64 of 128 dims, V2 from the previous token's normed input), the learned
  residual scales, the EDA-chained MLP router (GELU x2, softmax over 16 experts + a skip slot, top-1 with bias, skip
  gating), and SwiGLU experts.
- Self-test (9/9): prefill == step-by-step decode with carried state (rel 1e-15); causality; the conv state, EDA and
  residual scales are not no-ops; the skip slot zeroes the output; rope leaves dims >= 64 alone.

**Checked against the fork on real weights (2026-11-23):**
- `check_vs_fork.py`: layer 0 of the checkpoint (zaya1-8b-Q4_K_M, sha 339cac3a = pin) through the fork's CPU graph at the
  engine pin d4a2741c (llama-eval-callback dump), vs this oracle in f64 on gguf-py dequant, prompt "The capital of France
  is" (ids 2,818,5279,529,7001,563).
- **13/13 tensors** agree with the fork's printed elements and sums: embd, input_hs_scaled, input_norm, V1, Qcur, Kcur,
  attn_out, residual_post_attn, router_probs (0.76 %), moe_keep, the expert ids (3,15,10,12,6,0, identical), ffn_moe_swiglu,
  moe_out and layer_out.
- The last two only once the fork's q8_K activation quantization is emulated on the expert path (Q8ACT=1), which halves
  their gap: what is left is quantization noise, not maths.
- The check found the one thing the oracle missed: the model-level `input_hidden_states_scale` (weight + bias) on the
  embeddings (`input_scale`). The other negative control: swapping SwiGLU's gate/up halves is ~10x worse, so the order is
  pinned.
- Build: ~/wt/cl-loom-llama (fork @ d4a2741c, CPU, `--target llama-eval-callback llama-tokenize`).

**Loom kernels, first batch (`zaya_cca_f32.loom` + `test_cca.py`), 2026-11-23:**
- one decode token of the CCA front: both convs with the carried state (`zaya_cca_conv_step_f32`), the state shift
  (`zaya_cca_state_shift_f32`), Q/K mean mixing + per-head RMS (eps 1e-24) + k_scale (`zaya_qk_mix_norm_f32`), and NEOX
  rope on 64 of 128 dims with range reduction (`zaya_rope_neox_f32`);
- vs the oracle on the RX 9070 XT (gfx1201): 4/4 at positions 5, 4097 and 131000 (conv 1.2e-6, mix/norm 2.4e-6, state
  1.4e-6; rope at or below ggml's own f32 error vs f64 at every position).

- the router (`zaya_router_f32`, one serial workgroup: down + EDA, RMS, GELU x2 with ggml's tanh form written out, 17-way
  softmax, biased top-1, skip keep): 3/3 vs the oracle on gfx1201 (normal, layer-0 without EDA, dominant skip slot): router
  state <= 2.7e-6, probs <= 1.5e-6, expert / keep / weight identical.

- **a whole decode layer on the GPU** (`test_layer.py`): norm, Q/K projections, CCA front, V = [vp1 cur | vp2 prev_cur],
  GQA attention over the cache (`zaya_attn_decode_f32`), wo, the learned residual combine (`zaya_res_scale_f32`),
  post-norm, router, expert gate_up (`zaya_expert_project_f32`, gathered by the router's pick), packed SwiGLU, down,
  keep x weight (`zaya_moe_finish_f32`), residual combine. Run kernel to kernel vs `zaya_oracle.layer` stepping the same
  token with the oracle's own carried state: **P=5 and P=40: 7/7 each, layer output rel 3.1e-6 / 2.9e-6, same expert/keep, no GPU faults**.

- **real weights** (`test_layer_real.py`): layer 0 stepped on the GPU from the checkpoint's raw bytes (Q4_K wq/wk/vp1/vp2/wo
  and expert gate_up, Q6_K expert down, through glm-deepseek2's K-quant head/expert-gather kernels; router + F16 conv
  dequantized host-side), real embeddings + input scale, oracle prefill of 5 tokens then the GPU's step on token 6:
  **4/4** (V 1.6e-6, K 3.7e-6, layer output 4.5e-6), expert 0 kept, the same expert the fork's own CPU graph picked for
  that token (check_vs_fork dump). A first run failed only because the runner cast the raw weight bytes to f32 (fixed:
  uint8/int32 buffers keep their dtype).

- **gfx1151 (strixhalo, box-hold gpu)**: test_cca 4/4 at pos 5 and 4/4 at pos 131000 (rope 1.2e-3 vs ggml's own f32
  2.0e-3 at 131000), same numbers as gfx1201 for conv/mix/state.

Next (was): the V1/V2 projections (head_project-style), and the attention + expert path (the
SwiGLU experts reuse glm-deepseek2's K-quant gather kernels: Q4_K gate_up, Q6_K down). Then the gfx1151 run.

Next (was): check the oracle against the fork on real weights. Dump per-layer tensors (llama-eval-callback or `cb` names:
`Qcur`, `Kcur`, `V1`/`V2`, `router_probs`, `moe_keep`, `layer_out`) for a short prompt on ryzen CPU and compare one layer
with the dequantized weights. Then write the Loom kernels against the oracle, as for glm-deepseek2/.
