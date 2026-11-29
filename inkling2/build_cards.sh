#!/bin/sh
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# cl-nvfp4 (engine#3333): rebuild both Inkling-2-Mini Loom cards from the pinned loom-fun card, repo files only.
#   A (default) = splice_armA.py (mxfp8_moe_v2.loom + mxfp8_prefill5.loom) + nosref.py
#   B (opt-in)  = A + gen_nvfp4_dense.py (attention, head) + gen_nvfp4_gemm.py | codebook_free.py + splice_armB.py
#   then package_cards.py (ids, HF-backed weight files, locks, BUILD.json).
# usage: build_cards.sh <loom-fun/unsloth-Inkling-2-Mini-loom@a8354e77 dir> <out dir>   (no GPU; ~1 min)
set -eu
H=$(cd "$(dirname "$0")" && pwd); SRC=$1; OUT=$2; W=$OUT/.parts
[ ! -e "$OUT/armA" ] && [ ! -e "$OUT/armB" ] || { echo "$OUT/armA or armB exists; pick a new out dir"; exit 1; }
mkdir -p "$W"
python3 "$H/splice_armA.py" "$SRC" "$OUT/armA"
python3 "$H/nosref.py" "$OUT/armA/program/llm.loom"
L=$OUT/armA/program/llm.loom
python3 "$H/gen_nvfp4_dense.py" "$L" "$W/dense.body" g_mv_q8_0_k2304_q8_r1 g_mv_q8_0_k2304_t4_q8_r1 g_mv_q8_0_k2304_t8_q8 \
  g_mv_q8_0_k2304_t16_q8 g_mv_q8_0_k2304_pair_t8_q8 g_mv_q8_0_k2304_pair_t16_q8 g_pmv_q8_0_k2304_t4_q8_r1_m3 \
  g_pmv_q8_0_k2304_t4_q8_r1_m5 g_mv_q8_0_k3072_q8_r1 g_mv_q8_0_k3072_t4_q8_r1 g_mv_q8_0_k3072_t8_q8 g_mv_q8_0_k3072_t16_q8
python3 "$H/gen_nvfp4_dense.py" "$L" "$W/head.body" g_head_mv_q8 g_head_mv_t4_q8 g_head_mv_t8_q8 g_head_mv_t16_q8
python3 "$H/gen_nvfp4_gemm.py" "$L" "$W/gemm.body" g_gemm_q8_0_store g_gemm_q8_0_store_m128 g_gemm_q8_0_store_m256 \
  g_gemm_q8_0_store_rdna4 g_gemm_q8_0_store_m128_rdna4 g_gemm_q8_0_store_m256_rdna4
python3 "$H/codebook_free.py" "$W/gemm.body" "$W/gemm_cf.body"
python3 "$H/splice_armB.py" "$OUT/armA" "$OUT/armB" "$W/dense.body" "$W/head.body" "$W/gemm_cf.body"
python3 "$H/package_cards.py" "$OUT/armA" "$OUT/armB" a9955dddd10125865cbd76a720d9530c6be89ab4 0a7dbdf2ef0034cd5cee59ddffcb516f76afa9c9
echo "built $OUT/armA (Inkling-2-Mini) and $OUT/armB (Inkling-2-Mini-nvfp4attn); weights: link parameter/ per model.json"
