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
"""engine#3221: reference for ONE absorbed-MLA attention decode step at GLM-4.7-Flash's shapes.

Replaces mla_oracle.py's block(), which modelled a 512->576 "up projection" that is not a tensor in this checkpoint.
The tensors and shapes below are the GGUF's own (blk.1, GLM-4.7-Flash-Q4_K_M.gguf):

  attn_q_a       2048 -> 768          attn_q_a_norm  w[768]
  attn_q_b        768 -> 20*(192+64)  (per head: 192 nope + 64 rope)
  attn_kv_a_mqa  2048 -> 576          (512 latent c_kv + 64 shared k_pe)
  attn_kv_a_norm w[512]               (on c_kv only; k_pe goes to rope untouched)
  attn_k_b       20 x (192 -> 512)    (absorbed into the query)
  attn_v_b       20 x (512 -> 256)    (applied to each head's latent output)
  attn_output    20*256=5120 -> 2048

The KV cache holds 576 per token (head_count_kv 1): rmsnorm(c_kv)*w || rope(k_pe). Attention runs in latent space:
  q_lat[h]  = k_b[h]^T-applied q_nope[h]            (512)
  score[h,t]= (q_lat[h] . c[t] + q_pe[h] . k_pe[t]) * scale
  o_lat[h]  = sum_t softmax(score[h])_t * c[t]      (512)
  o[h]      = v_b[h] o_lat[h]                       (256)
The self-test proves this equals the naive form that materialises per-head K = [k_b c ; k_pe] and V = v_b c, which is
the property that makes the absorbed cache legal. Weights are f32 here; the checkpoint stores Q8_0/Q4_K, so a kernel
check against THIS oracle is a maths check, and the quantised paths need their own dequant arm.

Settled from the GGUF and llama.cpp's deepseek2 graph (src/models/deepseek2.cpp, llama-model.cpp rope table):
rope is LLAMA_ROPE_TYPE_NORM (adjacent pairs = interleaved=True here), theta 1e6 on the 64 rope dims; the GGUF has no
rope.scaling keys, so freq_scale = 1 and mscale = attn_factor = 1, i.e. kq_scale = 1/sqrt(key_length_mla = 256);
rms eps 1e-5. (Read from an upstream llama.cpp checkout, ryzen ~/hyperloom-9070xt/llama.cpp; re-check at the fork pin.)
"""
import sys

import numpy as np

HIDDEN, Q_LORA, KV_LORA, ROPE, NOPE, V_DIM, HEADS = 2048, 768, 512, 64, 192, 256, 20
EPS = 1e-5  # deepseek2.attention.layer_norm_rms_epsilon


def rmsnorm(v, w, eps=EPS):
    return v / np.sqrt(np.mean(v * v) + eps) * w


def rope(x, pos, theta=1e6, interleaved=True):
    """Rotate the last dim of x (even length) by position pos. interleaved=True pairs (0,1),(2,3)...; False = neox."""
    d = x.shape[-1]
    inv = theta ** (-np.arange(0, d, 2, dtype=np.float64) / d)
    c, s = np.cos(pos * inv), np.sin(pos * inv)
    if interleaved:
        a, b = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2], out[..., 1::2] = a * c - b * s, a * s + b * c
        return out
    a, b = x[..., : d // 2], x[..., d // 2:]
    return np.concatenate([a * c - b * s, a * s + b * c], axis=-1)


def kv_entry(h, W, pos):
    """One token's 576-wide cache row from its normed hidden state h."""
    kv = W["kv_a_mqa"] @ h
    return np.concatenate([rmsnorm(kv[:KV_LORA], W["kv_a_norm"]), rope(kv[KV_LORA:], pos)])


def query(h, W, pos):
    q = W["q_b"] @ rmsnorm(W["q_a"] @ h, W["q_a_norm"])
    q = q.reshape(HEADS, NOPE + ROPE)
    return q[:, :NOPE], rope(q[:, NOPE:], pos)


def attend_absorbed(h, cache, W, pos, scale):
    q_nope, q_pe = query(h, W, pos)
    c, k_pe = cache[:, :KV_LORA], cache[:, KV_LORA:]
    q_lat = np.einsum("hnl,hn->hl", W["k_b"], q_nope)          # k_b[h]: [NOPE][KV_LORA]
    score = (q_lat @ c.T + q_pe @ k_pe.T) * scale               # [HEADS][T]
    p = np.exp(score - score.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    o_lat = p @ c                                               # [HEADS][KV_LORA]
    o = np.einsum("hvl,hl->hv", W["v_b"], o_lat)                # v_b[h]: [V_DIM][KV_LORA]
    return W["out"] @ o.reshape(-1)


def attend_naive(h, cache, W, pos, scale):
    q_nope, q_pe = query(h, W, pos)
    c, k_pe = cache[:, :KV_LORA], cache[:, KV_LORA:]
    outs = []
    for hd in range(HEADS):
        k = np.concatenate([c @ W["k_b"][hd].T, k_pe], axis=1)  # [T][NOPE+ROPE]
        v = c @ W["v_b"][hd].T                                  # [T][V_DIM]
        s = k @ np.concatenate([q_nope[hd], q_pe[hd]]) * scale
        p = np.exp(s - s.max())
        outs.append((p / p.sum()) @ v)
    return W["out"] @ np.concatenate(outs)


def weights(rng):
    g = lambda *s: rng.standard_normal(s) / np.sqrt(s[-1])
    return {"q_a": g(Q_LORA, HIDDEN), "q_a_norm": 1 + 0.1 * rng.standard_normal(Q_LORA),
            "q_b": g(HEADS * (NOPE + ROPE), Q_LORA), "kv_a_mqa": g(KV_LORA + ROPE, HIDDEN),
            "kv_a_norm": 1 + 0.1 * rng.standard_normal(KV_LORA), "k_b": g(HEADS, NOPE, KV_LORA),
            "v_b": g(HEADS, V_DIM, KV_LORA), "out": g(HIDDEN, HEADS * V_DIM)}


def self_test():
    rng = np.random.default_rng(3221)
    W = weights(rng)
    T = 7
    hs = rng.standard_normal((T + 1, HIDDEN))
    cache = np.stack([kv_entry(hs[t], W, t) for t in range(T + 1)])
    scale = 1 / np.sqrt(NOPE + ROPE)
    a = attend_absorbed(hs[T], cache, W, T, scale)
    b = attend_naive(hs[T], cache, W, T, scale)
    ok = bad = 0

    def chk(name, cond, detail=""):
        nonlocal ok, bad
        ok, bad = (ok + 1, bad) if cond else (ok, bad + 1)
        print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}")

    chk("cache row is 576 wide", cache.shape == (T + 1, KV_LORA + ROPE))
    chk("output is hidden wide", a.shape == (HIDDEN,))
    rel = float(np.abs(a - b).max() / np.abs(b).max())
    chk("absorbed == naive (the cache layout is legal)", rel < 1e-10, f"rel {rel:.2e}")
    # the norm weight must matter: dropping it (the old oracle's form) changes the answer
    W0 = dict(W, kv_a_norm=np.ones(KV_LORA))
    c0 = np.stack([kv_entry(hs[t], W0, t) for t in range(T + 1)])
    d = float(np.abs(attend_absorbed(hs[T], c0, W0, T, scale) - a).max() / np.abs(a).max())
    chk("kv_a_norm weight is not a no-op", d > 1e-3, f"rel {d:.2e}")
    # rope only on k_pe: the latent half of the cache must not depend on position
    chk("c_kv half is position-independent", np.allclose(kv_entry(hs[0], W, 0)[:KV_LORA], kv_entry(hs[0], W, 5)[:KV_LORA]))
    chk("k_pe half is position-dependent", not np.allclose(kv_entry(hs[0], W, 0)[KV_LORA:], kv_entry(hs[0], W, 5)[KV_LORA:]))
    # the rope variant is an open question: show the two pairings really differ, so a wrong one cannot pass silently
    x = rng.standard_normal(ROPE)
    chk("interleaved vs neox rope differ", not np.allclose(rope(x, 3, interleaved=True), rope(x, 3, interleaved=False)))
    print(f"mla_absorbed_oracle self-test: {ok} ok, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(self_test())
