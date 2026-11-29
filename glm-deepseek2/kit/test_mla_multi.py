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
"""engine#3221: gen_mla.py paged kernels across sessions and epochs. Two session rows, each with its own shuffled page
map (disjoint physical pages). Epoch 1 stores row 0's history (H0 positions). Epoch 2 packs row 0 resuming at H0 (N0 new
tokens), row 1 starting at 0 (N1 tokens), and one DEAD token (live 0) that must write nothing; then split + combine.
Expected: f64 causal attention per row over its own f16 rows; the dead token's output is 0, and row 1's pages hold
nothing of row 0. usage: test_mla_multi.py OUT [H0 N0 N1]"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_mla as G  # noqa: E402

out = sys.argv[1]
H0, N0, N1 = (int(x) for x in sys.argv[2:5]) if len(sys.argv) > 4 else (37, 5, 20)
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(32211)
QH, LAT, PE, ROW, HALF, S = G.QH, G.LAT, G.PE, G.ROW, G.HALF, 16
LAYER = 3
context = max(H0 + N0, N1) // 16 * 16 + 32
blocks = context // 16
pool = 2 * blocks * 16 + 64
phys = rng.permutation(pool // 16).astype(np.int32)
maps = [phys[:blocks], phys[blocks:2 * blocks]]                 # disjoint pages per row
rec_bytes, map0 = 40, 128
origins = np.zeros(map0 // 4 + 2 * blocks, np.int32)
for r in range(2):
    rec = np.zeros(5, np.int64); rec[4] = map0 + 4 * blocks * r
    origins[r * 10:(r + 1) * 10] = rec.view(np.int32)
    origins[map0 // 4 + r * blocks:map0 // 4 + (r + 1) * blocks] = maps[r]
# full rows of both sessions (what each position's cache row holds)
ckv = [rng.standard_normal((H0 + N0, LAT)).astype(np.float32), rng.standard_normal((N1, LAT)).astype(np.float32)]
kpe = [rng.standard_normal((H0 + N0, PE)).astype(np.float32), rng.standard_normal((N1, PE)).astype(np.float32)]
# epoch 1: row 0, positions 0..H0-1
info1 = np.zeros((H0, 4), np.int32); info1[:, 0] = 0; info1[:, 1] = np.arange(H0); info1[:, 2] = 1
# epoch 2: row 0 at H0..H0+N0-1, row 1 at 0..N1-1, one dead token
T = N0 + N1 + 1
info2 = np.zeros((T, 4), np.int32)
info2[:N0, 0] = 0; info2[:N0, 1] = H0 + np.arange(N0); info2[:N0, 2] = 1
info2[N0:N0 + N1, 0] = 1; info2[N0:N0 + N1, 1] = np.arange(N1); info2[N0:N0 + N1, 2] = 1
info2[T - 1] = [1, 3, 0, 0]                                     # dead: would overwrite row 1 position 3 if it wrote
ckv2 = np.concatenate([ckv[0][H0:], ckv[1], 100 * np.ones((1, LAT), np.float32)])
kpe2 = np.concatenate([kpe[0][H0:], kpe[1], 100 * np.ones((1, PE), np.float32)])
q = (rng.standard_normal((T, QH, ROW)) * 0.25).astype(np.float32)
exp = np.zeros((T, QH, LAT))
for t in range(T - 1):
    r, p = info2[t, 0], info2[t, 1]
    rows = np.concatenate([ckv[r][:p + 1], kpe[r][:p + 1]], 1).astype(np.float16).astype(np.float64)
    sc = (q[t].astype(np.float64) @ rows.T) / 16.0; sc -= sc.max(1, keepdims=True); pr = np.exp(sc); pr /= pr.sum(1, keepdims=True)
    exp[t] = pr @ rows[:, :LAT]
AB = 2 * (LAYER + 1) * pool * HALF * 2 // 4
save = {"o": origins, "i1": info1, "i2": info2, "c1": ckv[0][:H0], "k1": kpe[0][:H0], "c2": ckv2, "k2": kpe2, "q": q,
        "e": exp.astype(np.float32)}
for k, v in save.items():
    np.save(os.path.join(out, f"mm_{k}.npy"), v)
ty = lambda k: f"tensor<{'x'.join(map(str, save[k].shape))}x{'i32' if save[k].dtype == np.int32 else 'f32'}>"
rd = "\n".join(f'  %{k} = check.file.read.npy path("mm_{k}.npy") : {ty(k)}' for k in save)
TA, TP, TM = f"tensor<{AB}xf32>", f"tensor<{T}x{QH}x{S}x{LAT}xf32>", f"tensor<{T}x{QH}x{S}x2xf32>"
case = f"""check.case public @mla_multi_{H0}_{N0}_{N1} {{
  %t1 = check.literal value({H0}) : index
  %t2 = check.literal value({T}) : index
  %layer = check.literal value({LAYER}) : index
  %context = check.literal value({context}) : index
  %pool = check.literal value({pool}) : index
{rd}
  %arena = check.generate.fill value(0.0) : {TA}
  %pacc = check.generate.fill value(0.0) : {TP}
  %pml = check.generate.fill value(0.0) : {TM}
  %ol = check.generate.fill value(0.0) : tensor<{T}x{QH}x{LAT}xf32>
  kernel.launch @g_mla_store[%t1](%t1, %layer, %context, %pool, %c1, %k1, %i1, %o, %arena) : [index](index, index, index, index, {ty('c1')}, {ty('k1')}, {ty('i1')}, {ty('o')}, {TA})
  kernel.launch @g_mla_store[%t2](%t2, %layer, %context, %pool, %c2, %k2, %i2, %o, %arena) : [index](index, index, index, index, {ty('c2')}, {ty('k2')}, {ty('i2')}, {ty('o')}, {TA})
  kernel.launch @g_mla_attention_split[%t2](%t2, %layer, %context, %pool, %q, %i2, %o, %arena, %pacc, %pml) : [index](index, index, index, index, {ty('q')}, {ty('i2')}, {ty('o')}, {TA}, {TP}, {TM})
  kernel.launch @g_mla_attention_combine[%t2](%t2, %i2, %pacc, %pml, %ol) : [index](index, {ty('i2')}, {TP}, {TM}, tensor<{T}x{QH}x{LAT}xf32>)
  check.expect.approximate actual(%ol) expected(%e) atol(2.0e-4) rtol(2.0e-3) nan(different) : tensor<{T}x{QH}x{LAT}xf32>, tensor<{T}x{QH}x{LAT}xf32>
  check.return
}}
"""
open(os.path.join(out, "mla_multi.loom-test"), "w").write(case)
open(os.path.join(out, "mla_all.loom"), "w").write(subprocess.run([sys.executable, os.path.join(HERE, "gen_mla.py")],
                                                                  capture_output=True, text=True, check=True).stdout)
print(f"wrote {out}: H0={H0} N0={N0} N1={N1} (+1 dead), context {context}, pool {pool}, 2 x {blocks} disjoint pages")
