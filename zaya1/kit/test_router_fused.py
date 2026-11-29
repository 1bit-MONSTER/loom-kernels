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
"""engine#3322: loom-test cases for the fused ZAYA router (gen_zaya.router_fused) on the checkpoint's real weights.
Layer 0 (g_zaya_router0, no EDA) and layer 1 (g_zaya_router, EDA), 3 tokens each; reference = zaya_oracle.moe's router
maths in f64 on gguf-py's dequantization. Writes OUT/router.loom-test + npy inputs.
usage: test_router_fused.py GGUF OUT"""
import os
import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import zaya_oracle as Z  # noqa: E402

g, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
T = {t.name: t for t in GGUFReader(g).tensors}
raw = lambda n: np.asarray(T[n].data, dtype=np.uint8).reshape(-1)
f32 = lambda n: np.asarray(T[n].data, dtype=np.float32).reshape(-1)
deq = lambda n: dequantize(np.asarray(T[n].data), T[n].tensor_type).astype(np.float64).reshape([int(d) for d in reversed(T[n].shape)])
rng = np.random.default_rng(3322)
NT, RH, E1 = 3, Z.RH, Z.NE + 1
cases = []
for li, eda in ((0, False), (1, True)):
    b = f"blk.{li}."
    tag = f"zr{li}"
    r_in = (rng.standard_normal((NT, RH)) * 2.0).astype(np.float32)
    rp_in = rng.standard_normal((NT, RH)).astype(np.float32)
    rb = f32(b + "ffn_gate_inp.bias"); fn = f32(b + "ffn_norm.weight")
    g1b, m2b, bias = f32(b + "ffn_gate.bias"), f32(b + "zaya_router_mlp2.bias"), f32(b + "zaya_router_biases.weight")
    G1, M2, M4 = deq(b + "ffn_gate.weight"), deq(b + "zaya_router_mlp2.weight"), deq(b + "zaya_router_mlp4.weight")
    r = r_in.astype(np.float64) + rb
    if eda:
        ev = f32(b + "zaya_router_eda.weight")
        r = r + ev * rp_in
    z = Z.rmsnorm(r, fn.astype(np.float64))
    z1 = Z.gelu(z @ G1.T + g1b); z2 = Z.gelu(z1 @ M2.T + m2b); lg = z2 @ M4.T
    p = np.exp(lg - lg.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    ids, wts = [], []
    for t in range(NT):
        e = int(np.argmax(p[t, :Z.NE] + bias[:Z.NE])); keep = (p[t, e] + bias[e]) > (p[t, Z.NE] + bias[Z.NE])
        ids.append(e); wts.append(p[t, e] if keep else 0.0)
        print(f"layer {li} token {t}: expert {e} keep {keep} p {p[t, e]:.4f}")
    save = {"r": r_in, "rb": rb, "rp": rp_in, "fn": fn, "g1": raw(b + "ffn_gate.weight").view(np.int8), "g1b": g1b,
            "m2": raw(b + "zaya_router_mlp2.weight").view(np.int8), "m2b": m2b, "m4": raw(b + "zaya_router_mlp4.weight").view(np.int8),
            "bias": bias, "rp_e": r.astype(np.float32), "ids_e": np.array(ids, np.int32), "wts_e": np.array(wts, np.float32)}
    if eda:
        save["eda"] = ev
    for k, v in save.items():
        np.save(os.path.join(out, f"{tag}_{k}.npy"), v)
    sh = lambda k: f"tensor<{'x'.join(map(str, save[k].shape))}x{ {np.float32: 'f32', np.int8: 'i8', np.int32: 'i32'}[save[k].dtype.type] }>"
    rd = "\n".join(f'  %{k} = check.file.read.npy path("{tag}_{k}.npy") : {sh(k)}' for k in save)
    order = ["r", "rb"] + (["eda"] if eda else []) + ["rp", "fn", "g1", "g1b", "m2", "m2b", "m4", "bias"]
    name = "g_zaya_router" if eda else "g_zaya_router0"
    cases.append(f"""check.case public @{tag}_fused {{
  %t = check.literal value({NT}) : index
{rd}
  %ids = check.generate.fill value(0) : tensor<{NT}xi32>
  %wts = check.generate.fill value(0.0) : tensor<{NT}xf32>
  kernel.launch @{name}[%t](%t, {", ".join("%" + k for k in order)}, %ids, %wts) : [index](index, {", ".join(sh(k) for k in order)}, tensor<{NT}xi32>, tensor<{NT}xf32>)
  check.expect.equal actual(%ids) expected(%ids_e) : tensor<{NT}xi32>
  check.expect.approximate actual(%wts) expected(%wts_e) atol(1.0e-4) rtol(1.0e-3) nan(different) : tensor<{NT}xf32>, tensor<{NT}xf32>
  check.expect.approximate actual(%rp) expected(%rp_e) atol(1.0e-5) rtol(1.0e-5) nan(different) : tensor<{NT}x{RH}xf32>, tensor<{NT}x{RH}xf32>
  check.return
}}
""")
open(os.path.join(out, "router.loom-test"), "w").write("\n".join(cases))
print("wrote", os.path.join(out, "router.loom-test"))
