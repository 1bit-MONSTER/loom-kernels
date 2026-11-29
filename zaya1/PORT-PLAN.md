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
# ZAYA1-8B -> loom-serve package: port plan (engine#3322, cl-loom, 2026-11-23)

Kit pattern: loom-skills `reference/lfm2moe-example` (a generator module + a starter.patch on gen_llm.py /
inspect_gguf.py / make_kernel_tests.py). Starter base: loom-skills @618f89e1, skills/loom-port-llm/starter.
The kit lives HERE (private), never in loom-fun/loom-skills.

## What the starter already does for ZAYA
- GQA attention (8 q / 2 kv heads, D 128), KV store + flash/decode attention, scale 1/sqrt(D)
- partial NEOX rope (`rope_dims` 64, theta 5e6) in g_qk_rope_store, with q/k norm OFF (%no_norm)
- MoE with `gate_up_fused` (ffn_gate_up_exps: gate rows then up rows), top-k = 1, decode matvecs + prefill grouped GEMM
- recurrent slots (gen_gdn.SLOT: g_gdn_span / g_gdn_slots / publish) for per-sequence state

## New pieces (gen_zaya.py)
| piece | replaces | per-sequence state |
|---|---|---|
| g_zaya_in_scale: x = (emb + b) * w, then h = rmsnorm(x) * attn_norm.0 | after g_embed | - |
| g_zaya_cca: conv over [slot history (2 raw qk rows) + span rows], grouped conv, q/k mix, per-head rms (eps 1e-24), k_scale; writes %q/%k for g_qk_rope_store | between wq/wk and rope_store | 2 x 1280 f32 |
| g_zaya_prev_h: hprev[t] = h[t-1] in span, slot's stored h for the span's first token; vp2 runs on hprev | before vp2 | 2048 f32 |
| g_zaya_v_pack: v = [vp1 h | vp2 hprev] | before rope_store | - |
| g_zaya_commit: publish the span's last 2 raw qk rows + last h row (slot writer) | after attention | |
| g_zaya_res_norm: x = (y + a_b) * a_w + (x + r_b) * r_w; h = rmsnorm(x) * next_norm | g_post_add_norm (both residuals) | - |
| g_zaya_route: r = gate_inp h + b + eda * r_prev (r_prev buffer t x 256, layer to layer), MLP router, top-1, wts = keep * p[e] | g_moe_route / _tr_live | - |

Slot bytes per layer: (2*1280 + 2048) * 4 = 18,432 B, x 40 layers = 737 KB per sequence.

## Proof order (each against zaya_oracle, multi-token spans + carried state)
1. kernel tests for every new kernel (make_kernel_tests-style, 1 and N tokens, fresh and resumed slot)
2. whole program on gfx1201: greedy tokens vs the fork's CPU graph (llama-cli on ryzen, same GGUF)
3. card + #3158 gate row (token-count precondition, 3-arm accuracy, interleaved speed)
