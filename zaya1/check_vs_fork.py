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
"""engine#3322: zaya_oracle.py's layer 0 on the checkpoint's REAL weights vs our fork's CPU graph.

The fork side is llama-eval-callback's dump (the fork at the engine pin, CPU build): per named tensor, the elements it
prints (first/last 3 along every dimension) and the full sum. The oracle runs layer 0 in f64 on gguf-py's dequantization
of the same GGUF and the same token ids, and the script compares exactly those printed elements, plus the sum.
The fork computes with quantized activations (q8_K dot products), so agreement is "close", not bitwise.

usage: check_vs_fork.py GGUF EVALCB_LOG TOKEN_IDS(comma list)
"""
import os
import re
import sys

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zaya_oracle as Z  # noqa: E402


def parse_log(path):
    """name -> (shape ne0.., printed numbers in order, sum)"""
    out, cur = {}, None
    for line in open(path):
        m = re.match(r"common_debug_cb_eval:\s+(\S+) = \(f32\).*= \{([0-9, ]+)\}\s*$", line)
        if m:
            cur = m.group(1); out[cur] = [tuple(int(x) for x in m.group(2).split(",")), [], None]; continue
        if cur is None:
            continue
        s = re.match(r"\s*sum = (\S+)", line)
        if s:
            out[cur][2] = float(s.group(1)); cur = None; continue
        out[cur][1] += [float(x) for x in re.findall(r"-?\d+\.\d+(?:e[-+]?\d+)?", line)]
    return out


def printed(a_ggml_order):
    """Elements in the order ggml's debug print shows them: dims outermost..innermost, 3 first + 3 last when > 6."""
    def idx(n):
        return list(range(n)) if n <= 6 else [0, 1, 2, n - 3, n - 2, n - 1]
    a = a_ggml_order
    res = []
    def rec(x, depth):
        if x.ndim == 1:
            res.extend(x[idx(x.shape[0])]); return
        for i in idx(x.shape[0]):
            rec(x[i], depth + 1)
    rec(a, 0)
    return np.array(res)


def main():
    gpath, log, ids = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
    r = GGUFReader(gpath)
    t = {x.name: x for x in r.tensors}

    def deq(name):
        x = t[name]
        return dequantize(np.asarray(x.data), x.tensor_type).astype(np.float64).reshape([int(d) for d in reversed(x.shape)])

    def rows(name, rws):
        x = t[name]; data = np.asarray(x.data).reshape(int(x.shape[1]), -1)
        return np.stack([dequantize(data[i], x.tensor_type).astype(np.float64).reshape(-1) for i in rws])

    p = "blk.0."
    W = {"attn_norm": deq(p + "attn_norm.weight"), "post_attn_norm": deq(p + "post_attention_norm.weight"),
         "wq": deq(p + "attn_q.weight"), "wk": deq(p + "attn_k.weight"), "wo": deq(p + "attn_output.weight"),
         "vp1": deq(p + "cca_val_proj1.weight"), "vp2": deq(p + "cca_val_proj2.weight"),
         "dw": deq(p + "ssm_conv1d.weight"), "dw_b": deq(p + "ssm_conv1d.bias") if p + "ssm_conv1d.bias" in t else 0.0,
         "grp": deq(p + "cca_conv_grp.weight").reshape(2, Z.NG, Z.ICG, Z.ICG), "grp_b": deq(p + "cca_conv_grp.bias"),
         "k_scale": deq(p + "cca_k_scale.weight"),
         "hs_w": deq(p + "res_scale_hs.weight"), "hs_b": deq(p + "res_scale_hs.bias"),
         "res_w": deq(p + "res_scale_res.weight"), "res_b": deq(p + "res_scale_res.bias"),
         "hsm_w": deq(p + "res_scale_hs_mlp.weight"), "hsm_b": deq(p + "res_scale_hs_mlp.bias"),
         "rsm_w": deq(p + "res_scale_res_mlp.weight"), "rsm_b": deq(p + "res_scale_res_mlp.bias"),
         "gate_inp": deq(p + "ffn_gate_inp.weight"), "gate_inp_b": deq(p + "ffn_gate_inp.bias"),
         "eda": np.zeros(Z.RH), "ffn_norm": deq(p + "ffn_norm.weight"),
         "ffn_gate": deq(p + "ffn_gate.weight"), "ffn_gate_b": deq(p + "ffn_gate.bias"),
         "mlp2": deq(p + "zaya_router_mlp2.weight"), "mlp2_b": deq(p + "zaya_router_mlp2.bias"),
         "mlp4": deq(p + "zaya_router_mlp4.weight"), "bias": deq(p + "zaya_router_biases.weight"),
         "gate_up": deq(p + "ffn_gate_up_exps.weight"), "down": deq(p + "ffn_down_exps.weight"),
         "swap_gate_up": os.environ.get("SWAP_GATE_UP") == "1"}
    emb = rows("token_embd.weight", ids)                                         # [T, H]
    T = len(ids)
    # layer 0, instrumented (same maths as zaya_oracle.layer)
    h = Z.input_scale(emb, deq("input_hidden_states_scale.weight"), deq("input_hidden_states_scale.bias"))
    cur = Z.rmsnorm(h, W["attn_norm"])
    q, k, v, _, _ = Z.cca_qkv(cur, W, np.zeros((2, Z.NQK)), np.zeros(Z.H), 0)
    a = Z.attend(q, k, v, W, 0)
    h1 = (a + W["hs_b"]) * W["hs_w"] + (h + W["res_b"]) * W["res_w"]
    m, rr, choice, probs = Z.moe(Z.rmsnorm(h1, W["post_attn_norm"]), W, None)
    h2 = (m + W["hsm_b"]) * W["hsm_w"] + (h1 + W["rsm_b"]) * W["rsm_w"]
    keep = np.array([[1.0 if kp else 0.0] for _, kp in choice])
    post = Z.rmsnorm(h1, W["post_attn_norm"])
    act = []
    for tok, (e, _) in enumerate(choice):                                       # the chosen expert's SwiGLU, per token
        gu = W["gate_up"][e] @ post[tok]
        act.append(Z.silu(gu[:Z.EXP_FF]) * gu[Z.EXP_FF:])
    act = np.array(act).reshape(T, 1, Z.EXP_FF)
    ours = {"embd": emb, "input_hs_scaled": h, "input_norm-0": cur, "V1-0": cur @ W["vp1"].T,
            "Qcur-0": q, "Kcur-0": k, "attn_out-0": a, "residual_post_attn-0": h1,
            "router_probs-0": probs, "moe_keep-0": keep, "ffn_moe_swiglu-0": act, "moe_out-0": m, "layer_out-0": h2}
    if os.environ.get("Q8ACT") == "1":
        # emulate ggml CPU's activation quantization (vec_dot_type q8_K for K-quant weights: blocks of 256, one f32 scale
        # = max|x| / 127, round to nearest) on the expert path only, to tell quantization noise from a maths error
        def q8k(x):
            b = x.reshape(-1, 256); d = np.abs(b).max(1, keepdims=True) / 127.0; d[d == 0] = 1
            return (np.round(b / d) * d).reshape(x.shape)
        outs = []
        for tok, (e, kp) in enumerate(choice):
            gu = W["gate_up"][e] @ q8k(post[tok])
            a8 = Z.silu(gu[:Z.EXP_FF]) * gu[Z.EXP_FF:]
            y = W["down"][e] @ q8k(a8)
            outs.append(probs[tok, e] * y if kp else 0 * y)
        ours["moe_out-0"] = np.array(outs)
        ours["layer_out-0"] = (ours["moe_out-0"] + W["hsm_b"]) * W["hsm_w"] + (h1 + W["rsm_b"]) * W["rsm_w"]
        print("(Q8ACT=1: expert-path activations quantized like ggml's q8_K)")
    ref = parse_log(log)
    bad = 0
    print(f"{'tensor':<22} {'shape(ne)':<16} {'max|d| printed':>14} {'rel':>9} {'sum fork':>14} {'sum ours':>14}")
    for name, arr in ours.items():
        if name not in ref:
            print(f"{name:<22} not in the fork dump"); bad += 1; continue
        ne, nums, ssum = ref[name]
        a_ggml = np.asarray(arr).reshape(tuple(reversed(ne)))                    # numpy [T, ..., ne0] == ggml order
        mine = printed(np.round(a_ggml, 4)) if a_ggml.ndim > 0 else a_ggml
        fork = np.array(nums)
        if mine.shape != fork.shape:
            print(f"{name:<22} printed-element count differs: {mine.shape} vs {fork.shape}"); bad += 1; continue
        d = float(np.abs(mine - fork).max()); scale = float(np.abs(fork).max()) or 1.0
        ok = d / scale < 0.05 and abs(a_ggml.sum() - ssum) <= 0.05 * max(1.0, abs(ssum), np.abs(a_ggml).sum() * 1e-3)
        bad += 0 if ok else 1
        print(f"{name:<22} {str(ne):<16} {d:>14.4f} {d/scale:>9.2e} {ssum:>14.4f} {a_ggml.sum():>14.4f} {'ok' if ok else 'MISMATCH'}")
    print("router choice (expert, kept) per token:", choice)
    print(f"check_vs_fork: {len(ours) - bad} ok, {bad} mismatched")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
