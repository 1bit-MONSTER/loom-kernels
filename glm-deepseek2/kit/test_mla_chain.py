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
"""engine#3221: the whole MLA attention chain of gen_mla.py on ONE block's REAL bytes (k_b, v_b raw Q8_0; norm weights),
T tokens at positions 0..T-1 through a shuffled paged arena, vs f64 numpy of the same maths (mla_absorbed_oracle.py's
definitions; rope NORM, scale 1/16). The plain projections (q_a, q_b, kv_a) are the starter's own matvecs in a package,
so here they are computed in numpy from the dequantized tensors and fed in. Checks q_a norm, the kv prep (c_kv, k_pe),
the query prep + absorb (qcat), and attn_in after v_b.
usage: test_mla_chain.py GGUF OUT [T] [BLOCK]"""
import os
import subprocess
import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_mla as G  # noqa: E402

gpath, out = sys.argv[1], sys.argv[2]
T = int(sys.argv[3]) if len(sys.argv) > 3 else 40
BLK = int(sys.argv[4]) if len(sys.argv) > 4 else 1
os.makedirs(out, exist_ok=True)
QH, LAT, PE, ROW, HALF, S, NOPE, VD, QL = G.QH, G.LAT, G.PE, G.ROW, G.HALF, 16, G.NOPE, G.VDIM, G.QLORA
EPS = 1e-5
Tn = {t.name: t for t in GGUFReader(gpath).tensors}
b = f"blk.{BLK}."
deq = lambda n: dequantize(np.asarray(Tn[b + n].data), Tn[b + n].tensor_type).astype(np.float64).reshape(
    [int(d) for d in reversed(Tn[b + n].shape)])
raw = lambda n: np.asarray(Tn[b + n].data, dtype=np.uint8).reshape(-1).view(np.int8)
assert Tn[b + "attn_k_b.weight"].tensor_type.name == "Q8_0" and Tn[b + "attn_v_b.weight"].tensor_type.name == "Q8_0"
Wqa, Wqb, Wkv = deq("attn_q_a.weight"), deq("attn_q_b.weight"), deq("attn_kv_a_mqa.weight")
nqa, nkv = deq("attn_q_a_norm.weight"), deq("attn_kv_a_norm.weight")
Kb, Vb = deq("attn_k_b.weight"), deq("attn_v_b.weight")          # [20][512][192], [20][256][512]
rng = np.random.default_rng(32210 + BLK)
h = rng.standard_normal((T, 2048))
h = h / np.sqrt((h * h).mean(1, keepdims=True) + EPS)              # an attn_norm-like input


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def rope(x, pos):                                                  # NORM: pairs (2i, 2i+1)
    i = np.arange(PE // 2); f = 1e6 ** (-2.0 * i / PE); a = pos * f
    c, s = np.cos(a), np.sin(a); y = x.copy()
    y[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * s
    y[..., 1::2] = x[..., 0::2] * s + x[..., 1::2] * c
    return y


qa = h @ Wqa.T; qan = rms(qa, nqa); qb = (qan @ Wqb.T).reshape(T, QH, NOPE + PE)
kv = h @ Wkv.T; ckv = rms(kv[:, :LAT], nkv)
pos = np.arange(T)
kpe = np.stack([rope(kv[t, LAT:], pos[t]) for t in range(T)])
qpe = np.stack([rope(qb[t, :, NOPE:], pos[t]) for t in range(T)])
qlat = np.einsum("hlk,thk->thl", Kb, qb[:, :, :NOPE])
qcat = np.concatenate([qlat, qpe], 2)
rows = np.concatenate([ckv, kpe], 1).astype(np.float16).astype(np.float64)
olat = np.zeros((T, QH, LAT))
for t in range(T):
    sc = (qcat[t] @ rows[:t + 1].T) / 16.0; sc -= sc.max(1, keepdims=True); p = np.exp(sc); p /= p.sum(1, keepdims=True)
    olat[t] = p @ rows[:t + 1, :LAT]
attn_in = np.einsum("hvl,thl->thv", Vb, olat)
context = (T + 15) // 16 * 16 + 16; blocks = context // 16; pool = blocks * 16 + 32; LAYER = BLK
phys = rng.permutation(pool // 16)[:blocks].astype(np.int32)
map_off = 64; origins = np.zeros(map_off // 4 + blocks, np.int32)
rec = np.zeros(5, np.int64); rec[4] = map_off; origins[:10] = rec.view(np.int32); origins[map_off // 4:] = phys
info = np.zeros((T, 4), np.int32); info[:, 1] = pos; info[:, 2] = 1
AB = 2 * (LAYER + 1) * pool * HALF * 2 // 4
f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
save = {"qa": f32(qa), "nqa": f32(nqa), "qan_e": f32(qan), "qb": f32(qb), "kv": f32(kv), "nkv": f32(nkv),
        "ckv_e": f32(ckv), "kpe_e": f32(kpe), "qcat_e": f32(qcat), "kb": raw("attn_k_b.weight"), "vb": raw("attn_v_b.weight"),
        "ain_e": f32(attn_in), "origins": origins, "info": info}
for k, v in save.items():
    np.save(os.path.join(out, f"mc_{k}.npy"), v)
ty = lambda k: f"tensor<{'x'.join(map(str, save[k].shape))}x{ {np.float32: 'f32', np.int8: 'i8', np.int32: 'i32'}[save[k].dtype.type] }>"
rd = "\n".join(f'  %{k} = check.file.read.npy path("mc_{k}.npy") : {ty(k)}' for k in save)
T4, TQ, TQB, TROW, TL, TP, TV = (f"tensor<{T}x4xi32>", f"tensor<{T}x{QL}xf32>", f"tensor<{T}x{QH}x{NOPE + PE}xf32>",
                                f"tensor<{T}x{QH}x{ROW}xf32>", f"tensor<{T}x{LAT}xf32>", f"tensor<{T}x{PE}xf32>", f"tensor<{T}x{QH}x{VD}xf32>")
case = f"""check.case public @mla_chain_b{BLK}_T{T} {{
  %t = check.literal value({T}) : index
  %layer = check.literal value({LAYER}) : index
  %context = check.literal value({context}) : index
  %pool = check.literal value({pool}) : index
{rd}
  %qan = check.generate.fill value(0.0) : {TQ}
  %ckv = check.generate.fill value(0.0) : {TL}
  %kpe = check.generate.fill value(0.0) : {TP}
  %qcat = check.generate.fill value(0.0) : {TROW}
  %arena = check.generate.fill value(0.0) : tensor<{AB}xf32>
  %pacc = check.generate.fill value(0.0) : tensor<{T}x{QH}x{S}x{LAT}xf32>
  %pml = check.generate.fill value(0.0) : tensor<{T}x{QH}x{S}x2xf32>
  %olat = check.generate.fill value(0.0) : tensor<{T}x{QH}x{LAT}xf32>
  %ain = check.generate.fill value(0.0) : {TV}
  kernel.launch @g_mla_qa_norm[%t](%t, %qa, %nqa, %qan) : [index](index, {TQ}, {ty('nqa')}, {TQ})
  kernel.launch @g_mla_kv_prep[%t](%t, %kv, %nkv, %info, %ckv, %kpe) : [index](index, {ty('kv')}, {ty('nkv')}, {T4}, {TL}, {TP})
  kernel.launch @g_mla_q_prep[%t](%t, %qb, %info, %qcat) : [index](index, {TQB}, {T4}, {TROW})
  kernel.launch @g_mla_absorb[%t](%t, %qb, %kb, %qcat) : [index](index, {TQB}, {ty('kb')}, {TROW})
  kernel.launch @g_mla_store[%t](%t, %layer, %context, %pool, %ckv, %kpe, %info, %origins, %arena) : [index](index, index, index, index, {TL}, {TP}, {T4}, {ty('origins')}, tensor<{AB}xf32>)
  kernel.launch @g_mla_attention_split[%t](%t, %layer, %context, %pool, %qcat, %info, %origins, %arena, %pacc, %pml) : [index](index, index, index, index, {TROW}, {T4}, {ty('origins')}, tensor<{AB}xf32>, tensor<{T}x{QH}x{S}x{LAT}xf32>, tensor<{T}x{QH}x{S}x2xf32>)
  kernel.launch @g_mla_attention_combine[%t](%t, %info, %pacc, %pml, %olat) : [index](index, {T4}, tensor<{T}x{QH}x{S}x{LAT}xf32>, tensor<{T}x{QH}x{S}x2xf32>, tensor<{T}x{QH}x{LAT}xf32>)
  kernel.launch @g_mla_vb[%t](%t, %olat, %vb, %ain) : [index](index, tensor<{T}x{QH}x{LAT}xf32>, {ty('vb')}, {TV})
  check.expect.approximate actual(%qan) expected(%qan_e) atol(1.0e-4) rtol(1.0e-4) nan(different) : {TQ}, {TQ}
  check.expect.approximate actual(%ckv) expected(%ckv_e) atol(1.0e-4) rtol(1.0e-4) nan(different) : {TL}, {TL}
  check.expect.approximate actual(%kpe) expected(%kpe_e) atol(1.0e-4) rtol(1.0e-4) nan(different) : {TP}, {TP}
  check.expect.approximate actual(%qcat) expected(%qcat_e) atol(1.0e-3) rtol(1.0e-3) nan(different) : {TROW}, {TROW}
  check.expect.approximate actual(%ain) expected(%ain_e) atol(2.0e-3) rtol(5.0e-3) nan(different) : {TV}, {TV}
  check.return
}}
"""
open(os.path.join(out, "mla_chain.loom-test"), "w").write(case)
open(os.path.join(out, "mla_all.loom"), "w").write(subprocess.run([sys.executable, os.path.join(HERE, "gen_mla.py")],
                                                                  capture_output=True, text=True, check=True).stdout)
print(f"wrote {out}: block {BLK}, T={T}, |attn_in| max {np.abs(attn_in).max():.3f}")
