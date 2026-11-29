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
"""engine#3322: ONE ZAYA1-8B decode layer (layer 0) on the GPU from the CHECKPOINT's bytes, vs zaya_oracle on gguf-py's
dequantization of the same tensors. Every K-quant projection runs on the raw tensor through glm-deepseek2's proven
K-quant kernels (wq/wk/vp1/vp2/wo/expert gate_up: Q4_K head or expert gather; expert down: Q6_K gather). The router's
small matrices (256-wide) and the F16 conv are dequantized on the host and run through the f32 kernels. Input: the real
token embeddings with the model input scale; the oracle prefills the first P tokens, the GPU steps token P.
usage: test_layer_real.py LOOM_RUN WORKDIR GGUF [token ids, default "The capital of France is"]"""
import os
import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zaya_oracle as Z  # noqa: E402
from test_layer import run, ZK, GK, ZCFG, GCFG  # noqa: E402

PER = {"Q4_K": 144, "Q5_K": 176, "Q6_K": 210}


def main():
    loom_run, work, gpath = sys.argv[1], sys.argv[2], sys.argv[3]
    ids = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "2,818,5279,529,7001,563").split(",")]
    os.makedirs(work, exist_ok=True)
    t = {x.name: x for x in GGUFReader(gpath).tensors}
    raw = lambda n: np.asarray(t[n].data, dtype=np.uint8).reshape(-1)
    qt = lambda n: t[n].tensor_type.name
    deq = lambda n: dequantize(np.asarray(t[n].data), t[n].tensor_type).astype(np.float64).reshape([int(d) for d in reversed(t[n].shape)])
    p = "blk.0."
    names = {"attn_norm": "attn_norm.weight", "post_attn_norm": "post_attention_norm.weight", "wq": "attn_q.weight",
             "wk": "attn_k.weight", "wo": "attn_output.weight", "vp1": "cca_val_proj1.weight", "vp2": "cca_val_proj2.weight",
             "dw": "ssm_conv1d.weight", "dw_b": "ssm_conv1d.bias", "grp_b": "cca_conv_grp.bias", "k_scale": "cca_k_scale.weight",
             "hs_w": "res_scale_hs.weight", "hs_b": "res_scale_hs.bias", "res_w": "res_scale_res.weight",
             "res_b": "res_scale_res.bias", "hsm_w": "res_scale_hs_mlp.weight", "hsm_b": "res_scale_hs_mlp.bias",
             "rsm_w": "res_scale_res_mlp.weight", "rsm_b": "res_scale_res_mlp.bias", "gate_inp": "ffn_gate_inp.weight",
             "gate_inp_b": "ffn_gate_inp.bias", "ffn_norm": "ffn_norm.weight", "ffn_gate": "ffn_gate.weight",
             "ffn_gate_b": "ffn_gate.bias", "mlp2": "zaya_router_mlp2.weight", "mlp2_b": "zaya_router_mlp2.bias",
             "mlp4": "zaya_router_mlp4.weight", "bias": "zaya_router_biases.weight", "gate_up": "ffn_gate_up_exps.weight",
             "down": "ffn_down_exps.weight"}
    W = {k: deq(p + v) for k, v in names.items() if p + v in t}
    W.setdefault("dw_b", np.zeros(Z.NQK))
    W["grp"] = deq(p + "cca_conv_grp.weight").reshape(2, Z.NG, Z.ICG, Z.ICG)
    W["eda"] = np.zeros(Z.RH)                                                    # layer 0 has no EDA
    emb_t = t["token_embd.weight"]; rows = np.asarray(emb_t.data).reshape(int(emb_t.shape[1]), -1)
    emb = np.stack([dequantize(rows[i], emb_t.tensor_type).astype(np.float64).reshape(-1) for i in ids])
    hs = Z.input_scale(emb, deq("input_hidden_states_scale.weight"), deq("input_hidden_states_scale.bias"))
    P = len(ids) - 1
    _, st, _, _ = Z.layer(hs[:P], W, Z.fresh_state(), 0, None)
    ref, st_ref, r_ref, ch_ref = Z.layer(hs[P:P + 1], W, st, P, None)
    conv_state, prev_cur, kc, vc = st
    zr = lambda root, cfg, bufs, outs: run(loom_run, work, ZK, root, ZCFG, cfg, bufs, outs)
    gr = lambda root, cfg, bufs, outs: run(loom_run, work, GK, root, GCFG, cfg, bufs, outs)

    def proj(x, name, n, m):                                                     # a raw K-quant matrix, one head
        fmt = qt(p + name).lower(); w = raw(p + name)
        assert w.size == m * (n // 256) * PER[qt(p + name)], (name, w.size)
        return gr(f"mla_head_project_{fmt}_f32", {"mla.in": n, "mla.out": m, "mla.y_stride": m}, [x, w, np.zeros(m)], (2,))

    def expert(x, name, n, m, e):                                                # a raw K-quant expert, gathered by id
        fmt = qt(p + name).lower(); w = raw(p + name)
        assert w.size == Z.NE * m * (n // 256) * PER[qt(p + name)], (name, w.size)
        ids_buf = np.array([e], dtype=np.int32)
        return run(loom_run, work, GK, f"mla_expert_project_{fmt}_f32", GCFG,
                   {"mla.heads": 1, "mla.in": n, "mla.out": m, "mla.x_stride": 0, "mla.y_stride": m, "mla.experts": Z.NE},
                   [x, w, ids_buf, np.zeros(m)], (3,))
    ok = bad = 0

    def chk(name, got, refv, tol=2e-3):    # f32 GPU vs f64 oracle on the same dequantized weights
        nonlocal ok, bad
        rel = float(np.abs(got - refv).max() / max(np.abs(refv).max(), 1e-30))
        good = rel < tol
        ok, bad = (ok + 1, bad) if good else (ok, bad + 1)
        print(f"{'ok  ' if good else 'FAIL'} {name:<44} rel {rel:.2e}")

    h = hs[P]
    cur = gr("mla_rmsnorm_w_f32", {"mla.in": Z.H}, [h, W["attn_norm"], np.zeros(Z.H)], (2,))
    qk = np.concatenate([proj(cur, "attn_q.weight", Z.H, Z.NQ), proj(cur, "attn_k.weight", Z.H, Z.NK)])
    conv = zr("zaya_cca_conv_step_f32", {}, [qk, conv_state, W["dw"], W["dw_b"], W["grp"], W["grp_b"], np.zeros(Z.NQK)], (6,))
    mixed = zr("zaya_qk_mix_norm_f32", {}, [conv, qk, W["k_scale"], np.zeros(Z.NQK)], (3,))
    qkr = zr("zaya_rope_neox_f32", {"z.pos": P}, [mixed], (0,))
    v = np.concatenate([proj(cur, "cca_val_proj1.weight", Z.H, Z.NK // 2), proj(prev_cur, "cca_val_proj2.weight", Z.H, Z.NK // 2)])
    chk("V row (Q4_K raw bytes)", v, st_ref[3][-1].reshape(-1))
    chk("K row (Q4_K raw bytes, conv, mix, rope)", qkr[Z.NQ:], st_ref[2][-1].reshape(-1))
    kc2 = np.concatenate([kc.reshape(-1), qkr[Z.NQ:]]); vc2 = np.concatenate([vc.reshape(-1), v])
    att = zr("zaya_attn_decode_f32", {"z.heads": Z.NH, "z.tokens": P + 1}, [qkr[:Z.NQ], kc2, vc2, np.zeros(Z.NQ)], (3,))
    a = proj(att, "attn_output.weight", Z.NQ, Z.H)
    h1 = zr("zaya_res_scale_f32", {"z.out": Z.H}, [a, W["hs_b"], W["hs_w"], h, W["res_b"], W["res_w"], np.zeros(Z.H)], (6,))
    post = gr("mla_rmsnorm_w_f32", {"mla.in": Z.H}, [h1, W["post_attn_norm"], np.zeros(Z.H)], (2,))
    r_out, probs, sel = zr("zaya_router_f32", {}, [post, W["gate_inp"], W["gate_inp_b"], W["eda"], np.zeros(Z.RH), W["ffn_norm"],
                           W["ffn_gate"], W["ffn_gate_b"], W["mlp2"], W["mlp2_b"], W["mlp4"], W["bias"], np.zeros(Z.RH),
                           np.zeros(Z.RH), np.zeros(Z.RH), np.zeros(Z.NE + 1), np.zeros(3)], (12, 15, 16))
    e_ref, k_ref = ch_ref[0]
    same = int(sel[0]) == e_ref and bool(sel[1]) == k_ref
    ok, bad = (ok + 1, bad) if same else (ok, bad + 1)
    print(f"{'ok  ' if same else 'FAIL'} {'expert / keep (real router)':<44} gpu [{int(sel[0])}, {int(sel[1])}] ref [{e_ref}, {int(k_ref)}]")
    gu = expert(post, "ffn_gate_up_exps.weight", Z.H, 2 * Z.EXP_FF, int(sel[0]))
    act = zr("zaya_swiglu_packed_f32", {"z.out": Z.EXP_FF}, [gu, np.zeros(Z.EXP_FF)], (1,))
    y = expert(act, "ffn_down_exps.weight", Z.EXP_FF, Z.H, int(sel[0]))
    m = zr("zaya_moe_finish_f32", {"z.out": Z.H}, [y, sel, np.zeros(Z.H)], (2,))
    h2 = zr("zaya_res_scale_f32", {"z.out": Z.H}, [m, W["hsm_b"], W["hsm_w"], h1, W["rsm_b"], W["rsm_w"], np.zeros(Z.H)], (6,))
    chk("LAYER 0 OUTPUT, real weights, one decode step", h2, ref[0])
    print(f"test_layer_real (ids {ids}, step at P={P}): {ok} ok, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
