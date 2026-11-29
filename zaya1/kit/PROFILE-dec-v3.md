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
### dec: 256 tokens, device busy 2516.6 ms (9.8305 ms/token), request wall 2637.0 ms

| family | dispatches | ms | ms/token | % of busy |
|---|---|---|---|---|
| other | 228912 | 2516.60 | 9.83046 | 100.0 |

| kernel | family | dispatches | ms | ms/token | % | avg us |
|---|---|---|---|---|---|---|
| g_head_mv_q8 | other | 258 | 762.38 | 2.97803 | 30.3 | 2954.9 |
| g_zaya_router | other | 9984 | 294.68 | 1.15109 | 11.7 | 29.5 |
| g_moe_gu_q4_k_fused_q8_k2048_r2 | other | 10240 | 273.95 | 1.07010 | 10.9 | 26.8 |
| g_zaya_res_norm | other | 20480 | 152.56 | 0.59595 | 6.1 | 7.4 |
| g_zaya_cca | other | 10320 | 150.61 | 0.58833 | 6.0 | 14.6 |
| g_mv_f32_k2048_r1 | other | 10240 | 130.90 | 0.51134 | 5.2 | 12.8 |
| g_moe_dn_q6_k_q8_k2048_r2 | other | 5120 | 114.90 | 0.44884 | 4.6 | 22.4 |
| g_quant_q8 | other | 41218 | 111.11 | 0.43401 | 4.4 | 2.7 |
| g_mv_q4_k_k2048_q8_r1 | other | 20480 | 104.45 | 0.40801 | 4.2 | 5.1 |
| g_mv_q4_k_k1024_q8_r1 | other | 10240 | 75.42 | 0.29463 | 3.0 | 7.4 |
| g_moe_dn_q4_k_q8_k2048_r2 | other | 5120 | 71.28 | 0.27844 | 2.8 | 13.9 |
| g_attention_split | other | 10240 | 61.07 | 0.23855 | 2.4 | 6.0 |
| g_mv_q4_k_k2048_r1 | other | 20480 | 43.41 | 0.16958 | 1.7 | 2.1 |
| g_moe_ggu_q4_k_fused_k2048 | other | 80 | 28.88 | 0.11280 | 1.1 | 360.9 |
| g_qk_rope_store | other | 10240 | 28.62 | 0.11181 | 1.1 | 2.8 |
| g_attention_combine | other | 10240 | 20.69 | 0.08081 | 0.8 | 2.0 |
| g_zaya_prev_h | other | 10320 | 16.64 | 0.06501 | 0.7 | 1.6 |
| g_zaya_commit | other | 10320 | 13.10 | 0.05119 | 0.5 | 1.3 |
| g_moe_gdn_q6_k_k2048 | other | 40 | 11.47 | 0.04482 | 0.5 | 286.8 |
| g_moe_combine | other | 10240 | 9.19 | 0.03591 | 0.4 | 0.9 |
| g_zaya_router0 | other | 256 | 7.96 | 0.03110 | 0.3 | 31.1 |
| g_moe_gdn_q4_k_k2048 | other | 40 | 6.27 | 0.02450 | 0.2 | 156.8 |
| g_gemm_q4_k_store | other | 240 | 6.13 | 0.02396 | 0.2 | 25.6 |
| g_attention_flash2_partial | other | 80 | 2.42 | 0.00946 | 0.1 | 30.3 |
| g_mv_q4_k_k2048_t4 | other | 160 | 2.37 | 0.00926 | 0.1 | 14.8 |
| g_zaya_router_lv | other | 78 | 2.33 | 0.00910 | 0.1 | 29.9 |
| g_attention_flash2 | other | 80 | 2.13 | 0.00834 | 0.1 | 26.7 |
| g_embed | other | 258 | 1.70 | 0.00663 | 0.1 | 6.6 |
| g_row_scale_f16_tiles | other | 80 | 1.69 | 0.00660 | 0.1 | 21.1 |
| g_zaya_in_scale | other | 256 | 1.51 | 0.00589 | 0.1 | 5.9 |
| g_mv_f32_k2048_t4 | other | 80 | 1.48 | 0.00577 | 0.1 | 18.5 |
| g_zaya_res_norm_lv | other | 160 | 1.31 | 0.00513 | 0.1 | 8.2 |
| g_head_select | other | 258 | 1.07 | 0.00420 | 0.0 | 4.2 |
| g_token_info | other | 258 | 0.59 | 0.00231 | 0.0 | 2.3 |
| g_moe_combine_sorted_lv | other | 80 | 0.46 | 0.00181 | 0.0 | 5.8 |
| g_attention_flash2_deep | other | 80 | 0.38 | 0.00149 | 0.0 | 4.8 |
| g_row_scale_f16_live_lv | other | 240 | 0.36 | 0.00141 | 0.0 | 1.5 |
| g_moe_bucket | other | 80 | 0.30 | 0.00116 | 0.0 | 3.7 |
| g_qk_rope_store_lv | other | 80 | 0.26 | 0.00101 | 0.0 | 3.2 |
| g16_attention_split_listed | other | 80 | 0.16 | 0.00064 | 0.0 | 2.0 |
| g_attention_fallback_list | other | 2 | 0.14 | 0.00053 | 0.0 | 68.2 |
| g16_attention_combine_listed | other | 80 | 0.12 | 0.00049 | 0.0 | 1.6 |
| g_zaya_router0_lv | other | 2 | 0.06 | 0.00024 | 0.0 | 31.0 |
| g_zaya_in_scale_lv | other | 2 | 0.05 | 0.00018 | 0.0 | 23.0 |
| __command_launch_counts_0 | other | 2 | 0.01 | 0.00002 | 0.0 | 3.1 |
