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
"""engine#3221: one GLM-4.7-Flash MoE FFN step on the GPU from the checkpoint's own bytes (router F32, routed experts
Q4_K/Q6_K through the id gather, shared expert Q5_K/Q6_K), chained kernel to kernel, against an f64 numpy reference of
llama.cpp's build_moe_ffn (gating SIGMOID, exp_probs_b selection bias, top-4, norm_w, scale 1.8) + the shared expert.
Plus synthetic router arms: exact ties, and the bias choosing experts while the weights stay unbiased.

usage: test_moe_real.py LOOM_RUN WORKDIR GGUF [BLOCK] [SEED]
"""
import os
import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_absorbed_attn as T  # noqa: E402

K, SCALE, FLOOR = 4, 1.7999999523162842, 6.103515625e-5


def sigmoid(v):
    return 1 / (1 + np.exp(-v))


def route_ref(logits, bias):
    p = sigmoid(logits)
    sel = p + bias
    ids = sorted(range(len(sel)), key=lambda e: (-sel[e], e))[:K]
    w = p[ids] / max(p[ids].sum(), FLOOR) * SCALE
    return np.array(ids), w


def main():
    loom_run, work, path = sys.argv[1:4]
    blk = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 3221)
    os.makedirs(work, exist_ok=True)
    t = {x.name: x for x in GGUFReader(path).tensors}
    raw = lambda n: np.asarray(t[f"blk.{blk}.{n}.weight"].data, dtype=np.uint8).reshape(-1)
    deq = lambda n, shape: dequantize(raw(n), t[f"blk.{blk}.{n}.weight"].tensor_type).astype(np.float64).reshape(shape)
    E, D, F = 64, 2048, 1536
    ok = bad = 0

    def chk(name, got, ref, exact=False):
        nonlocal ok, bad
        if exact:
            good, msg = np.array_equal(got, ref), f"got {list(map(int, got))} ref {list(map(int, ref))}"
        else:
            rel = float(np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-30))
            good, msg = rel < T.TOL, f"rel {rel:.2e}"
        ok, bad = (ok + 1, bad) if good else (ok, bad + 1)
        print(f"{'ok  ' if good else 'FAIL'} {name:<44} {msg}")

    def gpu_route(logits, bias):
        ids, w = T.run(loom_run, work, "mla_moe_route_f32", {"mla.experts": E, "mla.heads": K, "mla.scale": SCALE},
                       [logits, bias, np.zeros(K, np.int32), np.zeros(K)], (2, 3))
        return ids.astype(int), w

    # synthetic router arms
    lg = np.zeros(E); lg[[5, 9, 40, 41, 50]] = 2.0                                     # 5-way exact tie for 4 slots
    ids, w = gpu_route(lg, np.zeros(E))
    chk("router: exact ties -> lower ids first", ids, route_ref(lg, np.zeros(E))[0], exact=True)
    lg = rng.standard_normal(E); b = np.zeros(E); b[[3, 7, 11, 13]] = 5.0             # bias forces the pick
    ids, w = gpu_route(lg, b)
    ri, rw = route_ref(lg, b)
    chk("router: bias chooses the experts", ids, ri, exact=True)
    chk("router: weights use UNbiased probs", w, rw)

    # the real step
    gate_inp = np.asarray(t[f"blk.{blk}.ffn_gate_inp.weight"].data, dtype=np.float32).reshape(E, D)
    bias = np.asarray(t[f"blk.{blk}.exp_probs_b.bias"].data, dtype=np.float32).reshape(E)
    x = rng.standard_normal(D)
    lref = gate_inp.astype(np.float64) @ x
    logits = T.run(loom_run, work, "mla_head_project_f32",
                   {"mla.heads": 1, "mla.in": D, "mla.out": E, "mla.x_stride": 0, "mla.y_stride": E},
                   [x, gate_inp, np.zeros(E)], 2)
    chk("router logits (ffn_gate_inp F32)", logits, lref)
    ids, w = gpu_route(logits, bias)
    ri, rw = route_ref(lref, bias.astype(np.float64))
    chk("router ids (real exp_probs_b)", ids, ri, exact=True)
    chk("router weights", w, rw)
    ids32 = ids.astype(np.int32)

    # The kernel is chosen from the tensor's OWN type, and the byte count is checked before any launch: Q4_K_M mixes
    # types per layer (blk 23's ffn_down_exps is Q4_K, blk 1's is Q6_K). Hard-coding Q6_K there read past the end of
    # the buffer and page-faulted the GPU (MODE2 reset on strixhalo, 2026-11-22 14:24) - the kernel trusts the host.
    per = {"Q4_K": 144, "Q5_K": 176, "Q6_K": 210}

    def weights_for(name, n, m, mats):
        ten = t[f"blk.{blk}.{name}.weight"]
        qt = ten.tensor_type.name
        assert qt in per, (name, qt)
        w = raw(name)
        assert w.size == mats * m * (n // 256) * per[qt], (name, qt, w.size, mats, m, n)
        return qt.lower(), w

    def ex(xin, name, n, m, xs):
        fmt, w = weights_for(name, n, m, E)
        return T.run(loom_run, work, f"mla_expert_project_{fmt}_f32",
                     {"mla.heads": K, "mla.in": n, "mla.out": m, "mla.x_stride": xs, "mla.y_stride": m,
                      "mla.experts": E}, [xin, w, ids32, np.zeros(K * m)], 3)

    def hp(xin, name, n, m):
        fmt, w = weights_for(name, n, m, 1)
        return T.run(loom_run, work, f"mla_head_project_{fmt}_f32", {"mla.heads": 1, "mla.in": n, "mla.out": m,
                     "mla.x_stride": 0, "mla.y_stride": m}, [xin, w, np.zeros(m)], 2)

    g = ex(x, "ffn_gate_exps", D, F, 0)
    u = ex(x, "ffn_up_exps", D, F, 0)
    a = T.run(loom_run, work, "mla_swiglu_f32", {"mla.heads": K, "mla.out": F}, [g, u, np.zeros(K * F)], 2)
    eo = ex(a, "ffn_down_exps", F, D, F)
    sg = hp(x, "ffn_gate_shexp", D, F)
    su = hp(x, "ffn_up_shexp", D, F)
    sa = T.run(loom_run, work, "mla_swiglu_f32", {"mla.heads": 1, "mla.out": F}, [sg, su, np.zeros(F)], 2)
    sd = hp(sa, "ffn_down_shexp", F, D)
    y = T.run(loom_run, work, "mla_moe_combine_f32", {"mla.heads": K, "mla.out": D}, [eo, w, sd, np.zeros(D)], 3)

    # f64 reference from dequantized weights
    Wg, Wu, Wd = deq("ffn_gate_exps", (E, F, D)), deq("ffn_up_exps", (E, F, D)), deq("ffn_down_exps", (E, D, F))
    silu = lambda v: v * sigmoid(v)
    eo_ref = np.stack([Wd[e] @ (silu(Wg[e] @ x) * (Wu[e] @ x)) for e in ri])
    chk(f"routed experts (down {t[f'blk.{blk}.ffn_down_exps.weight'].tensor_type.name})", eo.reshape(K, D), eo_ref)
    s_ref = deq("ffn_down_shexp", (D, F)) @ (silu(deq("ffn_gate_shexp", (F, D)) @ x) * (deq("ffn_up_shexp", (F, D)) @ x))
    chk("shared expert (Q5_K / Q6_K)", sd, s_ref)
    chk("MoE FFN output (chained)", y, s_ref + rw @ eo_ref)
    print(f"test_moe_real blk {blk}: {ok} ok, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
