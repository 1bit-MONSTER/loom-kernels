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
### dec: 256 tokens, device busy 2069.3 ms (8.0832 ms/token), request wall 2352.0 ms

| family | dispatches | ms | ms/token | % of busy |
|---|---|---|---|---|
| other | 290832 | 2069.31 | 8.08322 | 100.0 |

| kernel | family | dispatches | ms | ms/token | % | avg us |
|---|---|---|---|---|---|---|
| g_head_mv_q8 | other | 258 | 670.28 | 2.61830 | 32.4 | 2598.0 |
| g_moe_gu_q4_k_fused_q8_k2048_r2 | other | 10240 | 249.15 | 0.97324 | 12.0 | 24.3 |
| g_zaya_cca | other | 10320 | 148.93 | 0.58177 | 7.2 | 14.4 |
| g_mv_f32_k2048_r1 | other | 10240 | 118.26 | 0.46196 | 5.7 | 11.5 |
| g_quant_q8 | other | 41218 | 107.74 | 0.42087 | 5.2 | 2.6 |
| g_moe_dn_q6_k_q8_k2048_r2 | other | 5120 | 100.28 | 0.39171 | 4.8 | 19.6 |
| g_mv_q4_k_k2048_q8_r1 | other | 20480 | 98.44 | 0.38455 | 4.8 | 4.8 |
| g_mv_q4_k_k1024_q8_r1 | other | 10240 | 71.67 | 0.27997 | 3.5 | 7.0 |
| g_moe_dn_q4_k_q8_k2048_r2 | other | 5120 | 65.74 | 0.25679 | 3.2 | 12.8 |
| g_attention_split | other | 10240 | 62.79 | 0.24526 | 3.0 | 6.1 |
| g_zaya_res_norm | other | 20480 | 51.22 | 0.20007 | 2.5 | 2.5 |
| g_mv_q4_k_k256_r1 | other | 30720 | 43.68 | 0.17061 | 2.1 | 1.4 |
| g_mv_q4_k_k2048_r1 | other | 20480 | 41.76 | 0.16311 | 2.0 | 2.0 |
| g_zaya_pick | other | 10240 | 40.97 | 0.16004 | 2.0 | 4.0 |
| g_qk_rope_store | other | 10240 | 30.04 | 0.11733 | 1.5 | 2.9 |
| g_moe_ggu_q4_k_fused_k2048 | other | 80 | 27.88 | 0.10889 | 1.3 | 348.5 |
| g_zaya_bias_gelu | other | 20480 | 21.49 | 0.08395 | 1.0 | 1.0 |
| g_attention_combine | other | 10240 | 21.03 | 0.08215 | 1.0 | 2.1 |
| g_zaya_prev_h | other | 10320 | 16.70 | 0.06523 | 0.8 | 1.6 |
| g_zaya_r_mix | other | 9984 | 14.49 | 0.05661 | 0.7 | 1.5 |
| g_zaya_commit | other | 10320 | 12.80 | 0.05000 | 0.6 | 1.2 |
| g_moe_gdn_q6_k_k2048 | other | 40 | 10.49 | 0.04099 | 0.5 | 262.4 |
| g_moe_combine | other | 10240 | 9.27 | 0.03620 | 0.4 | 0.9 |
| g_gemm_q4_k_store | other | 240 | 6.15 | 0.02402 | 0.3 | 25.6 |
| g_moe_gdn_q4_k_k2048 | other | 40 | 6.13 | 0.02396 | 0.3 | 153.3 |
| g_attention_flash2_partial | other | 80 | 2.40 | 0.00939 | 0.1 | 30.1 |
| g_mv_q4_k_k256_t4 | other | 160 | 2.38 | 0.00930 | 0.1 | 14.9 |
| g_mv_q4_k_k2048_t4 | other | 160 | 2.35 | 0.00918 | 0.1 | 14.7 |
| g_attention_flash2 | other | 80 | 2.23 | 0.00870 | 0.1 | 27.8 |
| g_embed | other | 258 | 1.77 | 0.00691 | 0.1 | 6.9 |
| g_zaya_in_scale | other | 256 | 1.57 | 0.00612 | 0.1 | 6.1 |
| g_row_scale_f16_tiles | other | 80 | 1.51 | 0.00591 | 0.1 | 18.9 |
| g_mv_f32_k2048_t4 | other | 80 | 1.47 | 0.00574 | 0.1 | 18.4 |
| g_head_select | other | 258 | 1.19 | 0.00464 | 0.1 | 4.6 |
| g_token_info | other | 258 | 0.68 | 0.00264 | 0.0 | 2.6 |
| g_zaya_res_norm_lv | other | 160 | 0.60 | 0.00234 | 0.0 | 3.7 |
| g_zaya_r_mix0 | other | 256 | 0.53 | 0.00206 | 0.0 | 2.1 |
| g_moe_combine_sorted_lv | other | 80 | 0.45 | 0.00176 | 0.0 | 5.6 |
| g_attention_flash2_deep | other | 80 | 0.38 | 0.00149 | 0.0 | 4.8 |
| g_row_scale_f16_live_lv | other | 240 | 0.37 | 0.00146 | 0.0 | 1.6 |
| g_zaya_pick_lv | other | 80 | 0.35 | 0.00137 | 0.0 | 4.4 |
| g_mv_q4_k_k256_t4_r1 | other | 80 | 0.32 | 0.00126 | 0.0 | 4.0 |
| g_moe_bucket | other | 80 | 0.30 | 0.00117 | 0.0 | 3.7 |
| g_qk_rope_store_lv | other | 80 | 0.25 | 0.00099 | 0.0 | 3.2 |
| g_zaya_bias_gelu_lv | other | 160 | 0.19 | 0.00072 | 0.0 | 1.2 |
| g16_attention_split_listed | other | 80 | 0.16 | 0.00064 | 0.0 | 2.0 |
| g_zaya_r_mix_lv | other | 78 | 0.15 | 0.00060 | 0.0 | 2.0 |
| g_attention_fallback_list | other | 2 | 0.14 | 0.00054 | 0.0 | 68.8 |
| g16_attention_combine_listed | other | 80 | 0.12 | 0.00048 | 0.0 | 1.5 |
| g_zaya_in_scale_lv | other | 2 | 0.05 | 0.00018 | 0.0 | 23.0 |
| __command_launch_counts_0 | other | 2 | 0.01 | 0.00002 | 0.0 | 3.0 |
| g_zaya_r_mix0_lv | other | 2 | 0.00 | 0.00002 | 0.0 | 2.1 |
