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
### dec: 256 tokens, device busy 1976.8 ms (7.7218 ms/token), request wall 2131.0 ms

| family | dispatches | ms | ms/token | % of busy |
|---|---|---|---|---|
| other | 270608 | 1976.77 | 7.72177 | 100.0 |

| kernel | family | dispatches | ms | ms/token | % | avg us |
|---|---|---|---|---|---|---|
| g_head_mv_q8 | other | 258 | 619.79 | 2.42104 | 31.4 | 2402.3 |
| g_moe_gu_q4_k_fused_q8_k2048_r2 | other | 10240 | 243.67 | 0.95182 | 12.3 | 23.8 |
| g_zaya_res_norm_q8 | other | 20480 | 119.67 | 0.46746 | 6.1 | 5.8 |
| g_mv_f32_k2048_r1 | other | 10240 | 118.10 | 0.46132 | 6.0 | 11.5 |
| g_moe_dn_q6_k_q8_k2048_r2 | other | 5120 | 102.17 | 0.39912 | 5.2 | 20.0 |
| g_mv_q4_k_k2048_q8_r1 | other | 20480 | 95.70 | 0.37383 | 4.8 | 4.7 |
| g_zaya_cca | other | 10320 | 83.99 | 0.32807 | 4.2 | 8.1 |
| g_quant_q8 | other | 20994 | 71.06 | 0.27758 | 3.6 | 3.4 |
| g_mv_q4_k_k1024_q8_r1 | other | 10240 | 70.06 | 0.27368 | 3.5 | 6.8 |
| g_moe_dn_q4_k_q8_k2048_r2 | other | 5120 | 65.64 | 0.25639 | 3.3 | 12.8 |
| g_attention_split | other | 10240 | 59.83 | 0.23372 | 3.0 | 5.8 |
| g_mv_q4_k_k256_r1 | other | 30720 | 44.09 | 0.17222 | 2.2 | 1.4 |
| g_zaya_pick | other | 10240 | 41.44 | 0.16186 | 2.1 | 4.0 |
| g_mv_q4_k_k2048_r1 | other | 20480 | 41.24 | 0.16111 | 2.1 | 2.0 |
| g_qk_rope_store | other | 10240 | 30.43 | 0.11887 | 1.5 | 3.0 |
| g_moe_ggu_q4_k_fused_k2048 | other | 80 | 28.48 | 0.11123 | 1.4 | 355.9 |
| g_attention_combine | other | 10240 | 21.11 | 0.08245 | 1.1 | 2.1 |
| g_zaya_bias_gelu | other | 20480 | 20.99 | 0.08199 | 1.1 | 1.0 |
| g_zaya_prev_h | other | 10320 | 15.49 | 0.06049 | 0.8 | 1.5 |
| g_zaya_r_mix | other | 9984 | 15.12 | 0.05907 | 0.8 | 1.5 |
| g_zaya_commit | other | 10320 | 12.91 | 0.05041 | 0.7 | 1.3 |
| g_moe_gdn_q6_k_k2048 | other | 40 | 10.54 | 0.04115 | 0.5 | 263.4 |
| g_moe_combine | other | 10240 | 9.82 | 0.03837 | 0.5 | 1.0 |
| g_gemm_q4_k_store | other | 240 | 6.10 | 0.02383 | 0.3 | 25.4 |
| g_moe_gdn_q4_k_k2048 | other | 40 | 6.05 | 0.02362 | 0.3 | 151.2 |
| g_mv_q4_k_k256_t4 | other | 160 | 2.56 | 0.00999 | 0.1 | 16.0 |
| g_attention_flash2_partial | other | 80 | 2.48 | 0.00970 | 0.1 | 31.0 |
| g_mv_q4_k_k2048_t4 | other | 160 | 2.48 | 0.00968 | 0.1 | 15.5 |
| g_attention_flash2 | other | 80 | 2.31 | 0.00904 | 0.1 | 28.9 |
| g_embed | other | 258 | 1.77 | 0.00692 | 0.1 | 6.9 |
| g_mv_f32_k2048_t4 | other | 80 | 1.57 | 0.00615 | 0.1 | 19.7 |
| g_zaya_in_scale | other | 256 | 1.51 | 0.00588 | 0.1 | 5.9 |
| g_row_scale_f16_tiles | other | 80 | 1.50 | 0.00588 | 0.1 | 18.8 |
| g_zaya_res_norm_q8_lv | other | 160 | 1.33 | 0.00521 | 0.1 | 8.3 |
| g_head_select | other | 258 | 1.15 | 0.00448 | 0.1 | 4.4 |
| g_token_info | other | 258 | 0.66 | 0.00259 | 0.0 | 2.6 |
| g_zaya_r_mix0 | other | 256 | 0.49 | 0.00192 | 0.0 | 1.9 |
| g_moe_combine_sorted_lv | other | 80 | 0.45 | 0.00176 | 0.0 | 5.6 |
| g_mv_q4_k_k256_t4_r1 | other | 80 | 0.43 | 0.00167 | 0.0 | 5.4 |
| g_attention_flash2_deep | other | 80 | 0.41 | 0.00160 | 0.0 | 5.1 |
| g_row_scale_f16_live_lv | other | 240 | 0.38 | 0.00150 | 0.0 | 1.6 |
| g_zaya_pick_lv | other | 80 | 0.37 | 0.00143 | 0.0 | 4.6 |
| g_moe_bucket | other | 80 | 0.31 | 0.00123 | 0.0 | 3.9 |
| g_qk_rope_store_lv | other | 80 | 0.29 | 0.00114 | 0.0 | 3.6 |
| g_zaya_bias_gelu_lv | other | 160 | 0.19 | 0.00075 | 0.0 | 1.2 |
| g16_attention_split_listed | other | 80 | 0.17 | 0.00065 | 0.0 | 2.1 |
| g_zaya_r_mix_lv | other | 78 | 0.15 | 0.00060 | 0.0 | 2.0 |
| g_attention_fallback_list | other | 2 | 0.14 | 0.00053 | 0.0 | 68.3 |
| g16_attention_combine_listed | other | 80 | 0.13 | 0.00050 | 0.0 | 1.6 |
| g_zaya_in_scale_lv | other | 2 | 0.04 | 0.00018 | 0.0 | 22.4 |
| __command_launch_counts_0 | other | 2 | 0.01 | 0.00005 | 0.0 | 6.4 |
| g_zaya_r_mix0_lv | other | 2 | 0.01 | 0.00003 | 0.0 | 3.9 |
