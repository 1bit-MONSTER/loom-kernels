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
"""engine#3322: f64 reference for ONE ZAYA1-8B decoder layer (arch `zaya`), written from our llama.cpp fork's graph
(src/models/zaya.cpp, read 2026-11-22) - the reference Loom kernels for this architecture are checked against.

Shapes (zaya1-8b-Q4_K_M.gguf): hidden 2048, heads 8 / kv 2, head_dim 128 (n_qk = 1280, groups = 10, ic_g = 128),
expert ffn 2048 (16 experts + 1 skip slot, top-1), router hidden 256, rope NEOX on 64 of 128 dims, base 5e6, eps 1e-5.

Model input: h0 = (token_embd rows + input_hidden_states_scale.bias) * input_hidden_states_scale.weight (input_scale).
Per layer (every layer runs both blocks):
  cur = rmsnorm(h) * attn_norm
  CCA:  Qraw = wq cur, Kraw = wk cur; QK = [Qraw | Kraw] (1280)
        depthwise 2-tap causal conv over [state0, state1, QK_t...]: dw[c, t] = sum_k x[c, t+k] * w_dw[c, k] (+ b)
        grouped 2-tap conv (10 groups of 128): grp[t] = sum_tap W_tap[g] dw[t+tap] (+ b)   -> T outputs from T+1
        Q += 0.5 (Qraw + Kraw repeated per gqa group); K += 0.5 (mean_gqa(Qraw) + Kraw)
        Q, K = rmsnorm (eps 1e-24) per head; K *= k_scale[kv]; NEOX rope on dims [0, 64)
        V = [val_proj1 cur_t | val_proj2 cur_{t-1}]   (cur_{t-1}: previous token's normed input, carried state)
        attn = wo softmax(Q K^T / sqrt(128)) V      (GQA, causal)
  h1 = (attn + hs_b) * hs_w + (h + res_b) * res_w
  cur = rmsnorm(h1) * post_attn_norm
  router: r = gate_inp cur (+b) + eda_scale * r_prev_layer;  r_prev <- r
          p = softmax(mlp4 gelu(mlp2 gelu(ffn_gate rmsnorm(r) * ffn_norm)))     (17 = 16 experts + skip)
          e = argmax(p[:16] + bias[:16]); w = p[e] (unbiased)
          keep = (p[e] + bias[e]) > (p[16] + bias[16])          (the skip slot zeroes the output)
  moe = keep * w * down_e( silu(gu[:2048]) * gu[2048:] ),  gu = gate_up_e cur
  h2 = (moe + hsm_b) * hsm_w + (h1 + rsm_b) * rsm_w
State carried per sequence: the last 2 raw QK columns (conv), the previous token's normed input (V2), and the KV cache.
"""
import sys

import numpy as np

H, NH, NKV, D, ROT, EXP_FF, NE, RH = 2048, 8, 2, 128, 64, 2048, 16, 256
NQ, NK = NH * D, NKV * D
NQK, NG = NQ + NK, NH + NKV
ICG = NQK // NG
GQA = NH // NKV
EPS, THETA = 1e-5, 5e6


def rmsnorm(x, w=None, eps=EPS):
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return y * w if w is not None else y


def gelu(x):   # ggml_gelu: tanh approximation
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def silu(x):
    return x / (1 + np.exp(-x))


def rope_neox(x, pos, rot=ROT, theta=THETA):
    """x [..., D]: NEOX pairs (i, i + rot/2) on the first `rot` dims."""
    half = rot // 2
    inv = theta ** (-np.arange(0, half, dtype=np.float64) * 2 / rot)
    c, s = np.cos(pos * inv), np.sin(pos * inv)
    out = x.copy()
    a, b = x[..., :half], x[..., half:rot]
    out[..., :half], out[..., half:rot] = a * c - b * s, a * s + b * c
    return out


def weights(rng):
    g = lambda *s: rng.standard_normal(s) / np.sqrt(s[-1])
    ln = lambda n: 1 + 0.1 * rng.standard_normal(n)
    return {"attn_norm": ln(H), "post_attn_norm": ln(H), "wq": g(NQ, H), "wk": g(NK, H), "wo": g(H, NQ),
            "vp1": g(NK // 2, H), "vp2": g(NK // 2, H), "dw": 0.5 * rng.standard_normal((NQK, 2)),
            "dw_b": 0.1 * rng.standard_normal(NQK), "grp": g(2, NG, ICG, ICG), "grp_b": 0.1 * rng.standard_normal(NQK),
            "k_scale": 1 + 0.2 * rng.standard_normal(NKV),
            "hs_w": ln(H), "hs_b": 0.05 * rng.standard_normal(H), "res_w": ln(H), "res_b": 0.05 * rng.standard_normal(H),
            "hsm_w": ln(H), "hsm_b": 0.05 * rng.standard_normal(H), "rsm_w": ln(H), "rsm_b": 0.05 * rng.standard_normal(H),
            "gate_inp": g(RH, H), "gate_inp_b": 0.1 * rng.standard_normal(RH), "eda": 0.5 * rng.standard_normal(RH),
            "ffn_norm": ln(RH), "ffn_gate": g(RH, RH), "ffn_gate_b": 0.1 * rng.standard_normal(RH),
            "mlp2": g(RH, RH), "mlp2_b": 0.1 * rng.standard_normal(RH), "mlp4": g(NE + 1, RH),
            "bias": 0.05 * rng.standard_normal(NE + 1),
            "gate_up": g(NE, 2 * EXP_FF, H), "down": g(NE, H, EXP_FF)}


def cca_qkv(cur, W, conv_state, prev_cur, pos0):
    """cur [T, H] (normed). conv_state [2, NQK] (the two previous raw QK columns), prev_cur [H].
    Returns Q [T, NH, D], K [T, NKV, D], V [T, NKV, D] and the new (conv_state, prev_cur)."""
    T = cur.shape[0]
    qraw, kraw = cur @ W["wq"].T, cur @ W["wk"].T
    qk = np.concatenate([qraw, kraw], axis=1)                                   # [T, NQK]
    x = np.concatenate([conv_state, qk], axis=0)                                # [T + 2, NQK]
    dw = np.stack([x[t] * W["dw"][:, 0] + x[t + 1] * W["dw"][:, 1] for t in range(T + 1)]) + W["dw_b"]   # [T + 1, NQK]
    dwg = dw.reshape(T + 1, NG, ICG)
    grp = np.stack([sum(np.einsum("goi,gi->go", W["grp"][tap], dwg[t + tap]) for tap in range(2)) for t in range(T)])
    qkc = grp.reshape(T, NQK) + W["grp_b"]
    qpre, kpre = qraw.reshape(T, NH, D), kraw.reshape(T, NKV, D)
    k_rep = np.repeat(kpre, GQA, axis=1)                                        # head h -> kv h // GQA
    q_mean = qpre.reshape(T, NKV, GQA, D).mean(axis=2)
    q = qkc[:, :NQ].reshape(T, NH, D) + 0.5 * (qpre + k_rep)
    k = qkc[:, NQ:].reshape(T, NKV, D) + 0.5 * (q_mean + kpre)
    q, k = rmsnorm(q, eps=1e-24), rmsnorm(k, eps=1e-24) * W["k_scale"][None, :, None]
    q = np.stack([rope_neox(q[t], pos0 + t) for t in range(T)])
    k = np.stack([rope_neox(k[t], pos0 + t) for t in range(T)])
    hs_d = np.concatenate([prev_cur[None], cur[:-1]], axis=0)                   # each token's previous normed input
    v = np.concatenate([cur @ W["vp1"].T, hs_d @ W["vp2"].T], axis=1).reshape(T, NKV, D)
    return q, k, v, x[-2:].copy(), cur[-1].copy()


def attend(q, kc, vc, W, pos0):
    """q [T, NH, D] at positions pos0..; kc/vc [P, NKV, D] the whole cache (P = pos0 + T). Causal GQA, then wo."""
    T, P = q.shape[0], kc.shape[0]
    out = np.zeros((T, NH, D))
    for t in range(T):
        n = pos0 + t + 1
        for h in range(NH):
            s = kc[:n, h // GQA] @ q[t, h] / np.sqrt(D)
            p = np.exp(s - s.max()); p /= p.sum()
            out[t, h] = p @ vc[:n, h // GQA]
    return out.reshape(T, NQ) @ W["wo"].T


def moe(cur, W, r_prev):
    r = cur @ W["gate_inp"].T + W["gate_inp_b"] + (W["eda"] * r_prev if r_prev is not None else 0)
    z = gelu(rmsnorm(r, W["ffn_norm"]) @ W["ffn_gate"].T + W["ffn_gate_b"])
    z = gelu(z @ W["mlp2"].T + W["mlp2_b"])
    logits = z @ W["mlp4"].T
    p = np.exp(logits - logits.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    out = np.zeros_like(cur)
    choice = []
    for t in range(cur.shape[0]):
        e = int(np.argmax(p[t, :NE] + W["bias"][:NE]))
        keep = (p[t, e] + W["bias"][e]) > (p[t, NE] + W["bias"][NE])
        gu = W["gate_up"][e] @ cur[t]
        g_, u_ = (gu[EXP_FF:], gu[:EXP_FF]) if W.get("swap_gate_up") else (gu[:EXP_FF], gu[EXP_FF:])
        y = W["down"][e] @ (silu(g_) * u_)
        out[t] = (p[t, e] * y) if keep else 0.0
        choice.append((e, bool(keep)))
    return out, r, choice, p


def layer(h, W, state, pos0, r_prev=None):
    """h [T, H]. state = (conv_state, prev_cur, k_cache, v_cache). Returns h_out, new state, router state, choices."""
    conv_state, prev_cur, kc, vc = state
    cur = rmsnorm(h, W["attn_norm"])
    q, k, v, conv_state, prev_cur = cca_qkv(cur, W, conv_state, prev_cur, pos0)
    kc, vc = np.concatenate([kc, k]), np.concatenate([vc, v])
    a = attend(q, kc, vc, W, pos0)
    h1 = (a + W["hs_b"]) * W["hs_w"] + (h + W["res_b"]) * W["res_w"]
    m, r, choice, _ = moe(rmsnorm(h1, W["post_attn_norm"]), W, r_prev)
    h2 = (m + W["hsm_b"]) * W["hsm_w"] + (h1 + W["rsm_b"]) * W["rsm_w"]
    return h2, (conv_state, prev_cur, kc, vc), r, choice


def input_scale(emb, w, b):
    """Before layer 0 (model level, not per layer): h0 = (token_embd rows + input_hidden_states_scale.bias) *
    input_hidden_states_scale.weight. Found by checking against the fork's dump (input_hs_scaled), 2026-11-23."""
    return (emb + b) * w


def fresh_state():
    return np.zeros((2, NQK)), np.zeros(H), np.zeros((0, NKV, D)), np.zeros((0, NKV, D))


def self_test():
    rng = np.random.default_rng(3322)
    W = weights(rng)
    T = 6
    h = rng.standard_normal((T, H))
    r_prev = rng.standard_normal((T, RH))
    ok = bad = 0

    def chk(name, cond, detail=""):
        nonlocal ok, bad
        ok, bad = (ok + 1, bad) if cond else (ok, bad + 1)
        print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}")

    # 1. prefill of T tokens == T single-token decode steps carrying the state (conv, previous hidden, KV)
    seq, _, r_seq, ch_seq = layer(h, W, fresh_state(), 0, r_prev)
    st, steps = fresh_state(), []
    for t in range(T):
        y, st, _, _ = layer(h[t:t + 1], W, st, t, r_prev[t:t + 1])
        steps.append(y[0])
    rel = float(np.abs(np.stack(steps) - seq).max() / np.abs(seq).max())
    chk("prefill == step-by-step decode with carried state", rel < 1e-12, f"rel {rel:.1e}")
    # 2. causality: changing a later token does not change earlier outputs
    h2 = h.copy(); h2[-1] += 1.0
    seq2, _, _, _ = layer(h2, W, fresh_state(), 0, r_prev)
    chk("causal: tokens before the changed one are unchanged", np.allclose(seq2[:-1], seq[:-1], rtol=0, atol=1e-12))
    chk("and the changed token's output moves", not np.allclose(seq2[-1], seq[-1]))
    # 3. the conv state matters. It only reaches Q and K, so the step needs earlier keys to attend over (at position 0 a
    # single key gets softmax weight 1 and the output is V whatever Q and K are): prefill 3 tokens, then step the 4th
    # with the carried conv state vs a perturbed one
    _, st3, _, _ = layer(h[:3], W, fresh_state(), 0, r_prev[:3])
    st3b = (st3[0] + rng.standard_normal(st3[0].shape),) + st3[1:]
    ya, _, _, _ = layer(h[3:4], W, st3, 3, r_prev[3:4]); yb, _, _, _ = layer(h[3:4], W, st3b, 3, r_prev[3:4])
    chk("conv state is not a no-op (step after 3 tokens)", not np.allclose(ya, yb))
    # 4. the skip slot: a huge skip bias zeroes the MoE output (h2 then = residual path only)
    Ws = dict(W, bias=np.concatenate([W["bias"][:NE], [10.0]]))
    _, _, _, ch_skip = layer(h, Ws, fresh_state(), 0, r_prev)
    chk("a dominant skip slot keeps no expert", all(not k for _, k in ch_skip))
    chk("with the real bias some tokens keep an expert", any(k for _, k in ch_seq), f"choices {ch_seq}")
    # 5. EDA: the previous layer's router state changes the routing input
    _, _, r_no, _ = layer(h, W, fresh_state(), 0, None)
    chk("EDA (previous router state) is not a no-op", not np.allclose(r_no, r_seq))
    # 6. residual scales: unit scales + zero biases change the answer (they are learned, not identity)
    Wu = dict(W, **{k: np.ones(H) for k in ("hs_w", "res_w", "hsm_w", "rsm_w")},
              **{k: np.zeros(H) for k in ("hs_b", "res_b", "hsm_b", "rsm_b")})
    su, _, _, _ = layer(h, Wu, fresh_state(), 0, r_prev)
    chk("residual scales are not identity", not np.allclose(su, seq))
    # 7. NEOX rope pairs (i, i+32) on 64 of 128 dims: dims >= 64 are untouched, and NORM pairing would differ
    x = rng.standard_normal(D)
    chk("rope leaves dims >= 64 alone", np.array_equal(rope_neox(x, 7)[ROT:], x[ROT:]))
    print(f"zaya_oracle self-test: {ok} ok, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(self_test())
