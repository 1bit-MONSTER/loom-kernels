#!/usr/bin/env python3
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
"""engine#3221: loom-test case for gen_mla.py's paged MLA kernels. T tokens of one session row (positions 0..T-1) are
stored into a paged arena whose page map is SHUFFLED, then every token attends causally (split + combine); compared
with f64 attention over the f16-rounded rows. Writes OUT/mla_paged.loom-test (+ npy) and OUT/mla_paged.loom.
usage: test_mla_paged.py OUT [T] [LAYER]"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_mla as G  # noqa: E402

out = sys.argv[1]; T = int(sys.argv[2]) if len(sys.argv) > 2 else 100; LAYER = int(sys.argv[3]) if len(sys.argv) > 3 else 1
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(3221)
QH, LAT, PE, ROW, HALF, S = G.QH, G.LAT, G.PE, G.ROW, G.HALF, 16
context = (T + 15) // 16 * 16 + 16
blocks = context // 16
pool = blocks * 16 + 32                      # spare pages so physical != logical
planes = 2 * (LAYER + 1)
# the session's page map: logical page -> a shuffled physical page
phys = rng.permutation(pool // 16)[:blocks].astype(np.int32)
map_off = 64                                 # byte offset of the page map inside origins
origins = np.zeros(map_off // 4 + blocks, np.int32)
rec = np.zeros(5, np.int64); rec[4] = map_off
origins[:10] = rec.view(np.int32)
origins[map_off // 4:] = phys
info = np.zeros((T, 4), np.int32); info[:, 1] = np.arange(T); info[:, 2] = 1
arena_bytes = planes * pool * HALF * 2
ckv = rng.standard_normal((T, LAT)).astype(np.float32)
kpe = rng.standard_normal((T, PE)).astype(np.float32)
q = (rng.standard_normal((T, QH, ROW)) * 0.25).astype(np.float32)
rows = np.concatenate([ckv, kpe], 1).astype(np.float16).astype(np.float64)       # what the cache holds
scale = 1.0 / 16.0
exp_out = np.zeros((T, QH, LAT))
for t in range(T):
    sc = (q[t].astype(np.float64) @ rows[:t + 1].T) * scale                       # [QH][t+1]
    sc -= sc.max(1, keepdims=True); p = np.exp(sc); p /= p.sum(1, keepdims=True)
    exp_out[t] = p @ rows[:t + 1, :LAT]
for k, v in {"mp_origins": origins, "mp_info": info, "mp_ckv": ckv, "mp_kpe": kpe, "mp_q": q,
             "mp_out_e": exp_out.astype(np.float32)}.items():
    np.save(os.path.join(out, k + ".npy"), v)
AB = arena_bytes // 4
case = f"""check.case public @mla_paged_T{T} {{
  %t = check.literal value({T}) : index
  %layer = check.literal value({LAYER}) : index
  %context = check.literal value({context}) : index
  %pool = check.literal value({pool}) : index
  %origins = check.file.read.npy path("mp_origins.npy") : tensor<{origins.size}xi32>
  %info = check.file.read.npy path("mp_info.npy") : tensor<{T}x4xi32>
  %ckv = check.file.read.npy path("mp_ckv.npy") : tensor<{T}x{LAT}xf32>
  %kpe = check.file.read.npy path("mp_kpe.npy") : tensor<{T}x{PE}xf32>
  %q = check.file.read.npy path("mp_q.npy") : tensor<{T}x{QH}x{ROW}xf32>
  %out_e = check.file.read.npy path("mp_out_e.npy") : tensor<{T}x{QH}x{LAT}xf32>
  %arena = check.generate.fill value(0.0) : tensor<{AB}xf32>
  %pacc = check.generate.fill value(0.0) : tensor<{T}x{QH}x{S}x{LAT}xf32>
  %pml = check.generate.fill value(0.0) : tensor<{T}x{QH}x{S}x2xf32>
  %o = check.generate.fill value(0.0) : tensor<{T}x{QH}x{LAT}xf32>
  kernel.launch @g_mla_store[%t](%t, %layer, %context, %pool, %ckv, %kpe, %info, %origins, %arena) : [index](index, index, index, index, tensor<{T}x{LAT}xf32>, tensor<{T}x{PE}xf32>, tensor<{T}x4xi32>, tensor<{origins.size}xi32>, tensor<{AB}xf32>)
  kernel.launch @g_mla_attention_split[%t](%t, %layer, %context, %pool, %q, %info, %origins, %arena, %pacc, %pml) : [index](index, index, index, index, tensor<{T}x{QH}x{ROW}xf32>, tensor<{T}x4xi32>, tensor<{origins.size}xi32>, tensor<{AB}xf32>, tensor<{T}x{QH}x{S}x{LAT}xf32>, tensor<{T}x{QH}x{S}x2xf32>)
  kernel.launch @g_mla_attention_combine[%t](%t, %info, %pacc, %pml, %o) : [index](index, tensor<{T}x4xi32>, tensor<{T}x{QH}x{S}x{LAT}xf32>, tensor<{T}x{QH}x{S}x2xf32>, tensor<{T}x{QH}x{LAT}xf32>)
  check.expect.approximate actual(%o) expected(%out_e) atol(2.0e-4) rtol(2.0e-3) nan(different) : tensor<{T}x{QH}x{LAT}xf32>, tensor<{T}x{QH}x{LAT}xf32>
  check.return
}}
"""
open(os.path.join(out, "mla_paged.loom-test"), "w").write(case)
open(os.path.join(out, "mla_paged.loom"), "w").write(subprocess.run([sys.executable, os.path.join(HERE, "gen_mla.py")],
                                                                    capture_output=True, text=True, check=True).stdout)
print(f"wrote {out}: T={T}, context {context}, pool {pool}, {blocks} pages shuffled, arena {arena_bytes} B")
