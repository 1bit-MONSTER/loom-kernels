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
### dec: 256 tokens, device busy 1933.9 ms (7.5545 ms/token), request wall 2102.0 ms

| family | dispatches | ms | ms/token | % of busy |
|---|---|---|---|---|
| other | 290832 | 1933.94 | 7.55446 | 100.0 |

| kernel | family | dispatches | ms | ms/token | % | avg us |
|---|---|---|---|---|---|---|
| g_head_mv_q8 | other | 258 | 618.33 | 2.41537 | 32.0 | 2396.6 |
| g_moe_gu_q4_k_fused_q8_k2048_r2 | other | 10240 | 243.35 | 0.95059 | 12.6 | 23.8 |
| g_mv_f32_k2048_r1 | other | 10240 | 115.84 | 0.45250 | 6.0 | 11.3 |
| g_quant_q8 | other | 41218 | 112.50 | 0.43946 | 5.8 | 2.7 |
| g_moe_dn_q6_k_q8_k2048_r2 | other | 5120 | 100.92 | 0.39423 | 5.2 | 19.7 |
| g_mv_q4_k_k2048_q8_r1 | other | 20480 | 94.55 | 0.36935 | 4.9 | 4.6 |
| g_zaya_cca | other | 10320 | 83.10 | 0.32460 | 4.3 | 8.1 |
| g_mv_q4_k_k1024_q8_r1 | other | 10240 | 67.89 | 0.26520 | 3.5 | 6.6 |
| g_moe_dn_q4_k_q8_k2048_r2 | other | 5120 | 65.36 | 0.25530 | 3.4 | 12.8 |
| g_attention_split | other | 10240 | 60.28 | 0.23548 | 3.1 | 5.9 |
| g_zaya_res_norm | other | 20480 | 48.93 | 0.19113 | 2.5 | 2.4 |
| g_mv_q4_k_k256_r1 | other | 30720 | 44.46 | 0.17366 | 2.3 | 1.4 |
| g_zaya_pick | other | 10240 | 41.27 | 0.16120 | 2.1 | 4.0 |
| g_mv_q4_k_k2048_r1 | other | 20480 | 40.70 | 0.15897 | 2.1 | 2.0 |
| g_qk_rope_store | other | 10240 | 30.89 | 0.12068 | 1.6 | 3.0 |
| g_moe_ggu_q4_k_fused_k2048 | other | 80 | 28.18 | 0.11009 | 1.5 | 352.3 |
| g_zaya_bias_gelu | other | 20480 | 21.38 | 0.08350 | 1.1 | 1.0 |
| g_attention_combine | other | 10240 | 20.87 | 0.08154 | 1.1 | 2.0 |
| g_zaya_prev_h | other | 10320 | 15.42 | 0.06022 | 0.8 | 1.5 |
| g_zaya_r_mix | other | 9984 | 14.70 | 0.05743 | 0.8 | 1.5 |
| g_zaya_commit | other | 10320 | 11.93 | 0.04658 | 0.6 | 1.2 |
| g_moe_gdn_q6_k_k2048 | other | 40 | 10.60 | 0.04139 | 0.5 | 264.9 |
| g_moe_combine | other | 10240 | 8.11 | 0.03168 | 0.4 | 0.8 |
| g_gemm_q4_k_store | other | 240 | 6.13 | 0.02395 | 0.3 | 25.5 |
| g_moe_gdn_q4_k_k2048 | other | 40 | 6.01 | 0.02348 | 0.3 | 150.2 |
| g_attention_flash2_partial | other | 80 | 2.57 | 0.01005 | 0.1 | 32.1 |
| g_mv_q4_k_k256_t4 | other | 160 | 2.42 | 0.00943 | 0.1 | 15.1 |
| g_mv_q4_k_k2048_t4 | other | 160 | 2.40 | 0.00937 | 0.1 | 15.0 |
| g_attention_flash2 | other | 80 | 2.37 | 0.00925 | 0.1 | 29.6 |
| g_embed | other | 258 | 1.72 | 0.00671 | 0.1 | 6.7 |
| g_row_scale_f16_tiles | other | 80 | 1.52 | 0.00596 | 0.1 | 19.1 |
| g_zaya_in_scale | other | 256 | 1.52 | 0.00595 | 0.1 | 5.9 |
| g_mv_f32_k2048_t4 | other | 80 | 1.50 | 0.00585 | 0.1 | 18.7 |
| g_head_select | other | 258 | 1.09 | 0.00424 | 0.1 | 4.2 |
| g_token_info | other | 258 | 0.66 | 0.00256 | 0.0 | 2.5 |
| g_zaya_res_norm_lv | other | 160 | 0.61 | 0.00240 | 0.0 | 3.8 |
| g_zaya_r_mix0 | other | 256 | 0.52 | 0.00205 | 0.0 | 2.1 |
| g_moe_combine_sorted_lv | other | 80 | 0.46 | 0.00178 | 0.0 | 5.7 |
| g_attention_flash2_deep | other | 80 | 0.42 | 0.00162 | 0.0 | 5.2 |
| g_row_scale_f16_live_lv | other | 240 | 0.36 | 0.00140 | 0.0 | 1.5 |
| g_mv_q4_k_k256_t4_r1 | other | 80 | 0.36 | 0.00140 | 0.0 | 4.5 |
| g_zaya_pick_lv | other | 80 | 0.35 | 0.00137 | 0.0 | 4.4 |
| g_moe_bucket | other | 80 | 0.30 | 0.00116 | 0.0 | 3.7 |
| g_qk_rope_store_lv | other | 80 | 0.28 | 0.00111 | 0.0 | 3.5 |
| g_zaya_bias_gelu_lv | other | 160 | 0.18 | 0.00072 | 0.0 | 1.2 |
| g16_attention_split_listed | other | 80 | 0.17 | 0.00065 | 0.0 | 2.1 |
| g_zaya_r_mix_lv | other | 78 | 0.15 | 0.00058 | 0.0 | 1.9 |
| g_attention_fallback_list | other | 2 | 0.14 | 0.00054 | 0.0 | 68.8 |
| g16_attention_combine_listed | other | 80 | 0.13 | 0.00049 | 0.0 | 1.6 |
| g_zaya_in_scale_lv | other | 2 | 0.05 | 0.00018 | 0.0 | 22.7 |
| __command_launch_counts_0 | other | 2 | 0.01 | 0.00005 | 0.0 | 6.0 |
| g_zaya_r_mix0_lv | other | 2 | 0.00 | 0.00002 | 0.0 | 2.1 |
