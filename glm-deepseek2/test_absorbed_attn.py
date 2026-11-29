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
"""engine#3221: run mla_absorbed_attn_f32.loom stage by stage with loom-run on one GPU and compare every stage, and the
chained result, with mla_absorbed_oracle.py (f64). Random weights at GLM-4.7-Flash's real shapes, GGUF memory layouts.

usage: test_absorbed_attn.py LOOM_RUN WORKDIR [T]
"""
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mla_absorbed_oracle as O  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
KFILE = os.environ.get("MLA_LOOM", os.path.join(HERE, "mla_absorbed_attn_f32.loom"))  # override: mutation checks
TOL = 1e-4  # max |d| / max |ref|, f32 kernel vs f64 reference


def run(loom_run, work, root, cfg, bufs, out_index):
    args = [loom_run, KFILE, "--device=amdgpu", f"--root={root}", "--output-max-element-count=100000000"]
    full = {"mla.heads": 1, "mla.in": 4, "mla.out": 4, "mla.x_stride": 0, "mla.y_stride": 4, "mla.tokens": 1,
            "mla.width": 4, "mla.latent": 4, "mla.scale": 1.0, "mla.x_offset": 0, "mla.y_offset": 0, "mla.pos": 0,
            "mla.log_theta": float(np.log(1e6)), "mla.eps": O.EPS, "mla.experts": 1}
    full.update(cfg)
    args += [f"--config={k}={v}" for k, v in full.items()]
    for i, b in enumerate(bufs):
        p = os.path.join(work, f"{root}_{i}.npy")
        np.save(p, (b if getattr(b, "dtype", None) in (np.uint8, np.int32) else np.ascontiguousarray(b, dtype=np.float32)).reshape(-1))
        args.append(f"--kernel-input-buffer=@{p}")
    r = subprocess.run(args, capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        sys.exit(f"{root}: loom-run rc={r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}")
    blocks = re.split(r"binding\[(\d+)\]: hal.buffer_view\n", r.stdout)
    got = {int(blocks[i]): blocks[i + 1] for i in range(1, len(blocks), 2)}
    def parse(i):
        vals = got[i].strip().split("\n")[0].split("=", 1)[1].split()
        if "..." in vals:
            sys.exit(f"{root}: loom-run truncated the output buffer")
        return np.array([float(v) for v in vals], dtype=np.float64)
    return [parse(i) for i in out_index] if isinstance(out_index, tuple) else parse(out_index)


def rope_ggml_f32(x, pos, theta=1e6):
    """NORM rope with ggml's f32 angle (rope_cache_init: freq *= theta_scale in float, angle = pos * freq in float),
    trig in f64. Far into the context the f32 angle, not the trig, is the error; this is the bar ggml itself meets."""
    d = x.shape[-1]
    ts, freq, f = np.float32(theta ** (-2.0 / d)), np.empty(d // 2, np.float32), np.float32(1.0)
    for k in range(d // 2):
        freq[k] = f
        f = np.float32(f * ts)
    ang = (np.float32(pos) * freq).astype(np.float64)
    c, s = np.cos(ang), np.sin(ang)
    a, b = x[0::2], x[1::2]
    out = np.empty_like(x)
    out[0::2], out[1::2] = a * c - b * s, a * s + b * c
    return out


def main():
    loom_run, work = sys.argv[1], sys.argv[2]
    T = int(sys.argv[3]) if len(sys.argv) > 3 else 9
    os.makedirs(work, exist_ok=True)
    rng = np.random.default_rng(32211)
    W = O.weights(rng)
    H, L, R, NP, V = O.HEADS, O.KV_LORA, O.ROPE, O.NOPE, O.V_DIM
    D = L + R
    hs = rng.standard_normal((T, O.HIDDEN))
    cache = np.stack([O.kv_entry(hs[t], W, t) for t in range(T)])
    pos = T - 1
    scale = 1 / np.sqrt(NP + R)
    q_nope, q_pe = O.query(hs[pos], W, pos)
    ok = bad = 0

    def chk(name, got, ref):
        nonlocal ok, bad
        rel = float(np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-30))
        good = got.shape == ref.shape and rel < TOL
        ok, bad = (ok + 1, bad) if good else (ok, bad + 1)
        print(f"{'ok  ' if good else 'FAIL'} {name:<40} rel {rel:.2e}")
        return got

    # stage 0: the front of the block on the GPU, from this token's normed hidden state
    h = hs[pos]
    proj1 = {"mla.heads": 1, "mla.x_stride": 0}
    kv = run(loom_run, work, "mla_head_project_f32", dict(proj1, **{"mla.in": O.HIDDEN, "mla.out": D, "mla.y_stride": D}),
             [h, W["kv_a_mqa"], np.zeros(D)], 2)
    chk("kv_a_mqa 2048->576", kv, W["kv_a_mqa"] @ h)
    c_kv = run(loom_run, work, "mla_rmsnorm_w_f32", {"mla.in": L}, [kv, W["kv_a_norm"], np.zeros(L)], 2)
    chk("kv_a_norm (rmsnorm * w) on c_kv", c_kv, cache[pos, :L])
    rope_k = {"mla.heads": 1, "mla.width": R, "mla.x_stride": 0, "mla.x_offset": L, "mla.y_stride": 0,
              "mla.y_offset": L, "mla.pos": pos}
    row = run(loom_run, work, "mla_rope_norm_f32", rope_k, [kv, np.concatenate([c_kv, np.zeros(R)])], 1)
    chk("cache row [c_kv | rope(k_pe)]", row, cache[pos])
    qa = run(loom_run, work, "mla_head_project_f32", dict(proj1, **{"mla.in": O.HIDDEN, "mla.out": O.Q_LORA,
             "mla.y_stride": O.Q_LORA}), [h, W["q_a"], np.zeros(O.Q_LORA)], 2)
    chk("q_a 2048->768", qa, W["q_a"] @ h)
    qn = run(loom_run, work, "mla_rmsnorm_w_f32", {"mla.in": O.Q_LORA}, [qa, W["q_a_norm"], np.zeros(O.Q_LORA)], 2)
    chk("q_a_norm (rmsnorm * w)", qn, O.rmsnorm(W["q_a"] @ h, W["q_a_norm"]))
    qbuf = run(loom_run, work, "mla_head_project_f32", dict(proj1, **{"mla.in": O.Q_LORA, "mla.out": H * (NP + R),
               "mla.y_stride": H * (NP + R)}), [qn, W["q_b"], np.zeros(H * (NP + R))], 2)
    chk("q_b 768->5120", qbuf.reshape(H, -1)[:, :NP], q_nope)
    rope_q = {"mla.heads": H, "mla.width": R, "mla.x_stride": NP + R, "mla.x_offset": NP, "mla.y_stride": D,
              "mla.y_offset": L, "mla.pos": pos}
    y0 = run(loom_run, work, "mla_rope_norm_f32", rope_q, [qbuf, np.zeros(H * D)], 1).reshape(H, D)
    chk("rope(q_pe) into qcat", y0[:, L:], q_pe)
    # rope far out in the context: f32 angle = pos * freq loses bits as pos grows; measure it rather than assume
    for far in (4096, 131071, 202751):
        xr = rng.standard_normal(R)
        got = run(loom_run, work, "mla_rope_norm_f32", dict(rope_k, **{"mla.x_offset": 0, "mla.y_offset": 0, "mla.pos": far}),
                  [xr, np.zeros(R)], 1)
        ref = O.rope(xr, far)
        ours = float(np.abs(got - ref).max() / np.abs(ref).max())
        ggml = float(np.abs(rope_ggml_f32(xr, far) - ref).max() / np.abs(ref).max())
        # bar: no worse than ggml's own f32 rope on the same vector (2x, the two round freq differently) + TOL floor
        good = ours <= 2 * ggml + TOL
        ok, bad = (ok + 1, bad) if good else (ok, bad + 1)
        print(f"{'ok  ' if good else 'FAIL'} rope at pos {far:<6} vs f64: ours {ours:.2e}, ggml-f32 {ggml:.2e}")
    cache = cache.copy(); cache[pos] = row                              # this token's row is the GPU's own

    # stage 1: absorb k_b into the query. Kernel x = q_b's output [h][192 nope | 64 rope], reads the nope part.
    k_b_gguf = np.transpose(W["k_b"], (0, 2, 1))                        # oracle [h][n][l] -> GGUF [h][l][n]
    q_lat_ref = np.einsum("hnl,hn->hl", W["k_b"], q_nope)
    qcat = run(loom_run, work, "mla_head_project_f32",
               {"mla.heads": H, "mla.in": NP, "mla.out": L, "mla.x_stride": NP + R, "mla.y_stride": D},
               [qbuf, k_b_gguf, y0], 2).reshape(H, D)
    chk("k_b absorb (q_lat)", qcat[:, :L], q_lat_ref)
    chk("q_pe untouched in qcat", qcat[:, L:], q_pe)

    # stage 2: scores, one 576-wide dot per (t, h)
    s_ref = (q_lat_ref @ cache[:, :L].T + q_pe @ cache[:, L:].T) * scale
    s = run(loom_run, work, "mla_scores_f32", {"mla.heads": H, "mla.tokens": T, "mla.width": D, "mla.scale": scale},
            [qcat, cache, np.zeros(H * T)], 2).reshape(H, T)
    chk("scores", s, s_ref)

    # stage 3: softmax over tokens, weighted sum of the latent half
    p = np.exp(s_ref - s_ref.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    o_lat_ref = p @ cache[:, :L]
    o_lat = run(loom_run, work, "mla_softmax_wsum_f32",
                {"mla.heads": H, "mla.tokens": T, "mla.width": D, "mla.latent": L},
                [s, cache, np.zeros(H * L)], 2).reshape(H, L)
    chk("softmax + latent weighted sum", o_lat, o_lat_ref)

    # stage 4: v_b per head (GGUF layout already [h][v][l])
    o_ref = np.einsum("hvl,hl->hv", W["v_b"], o_lat_ref)
    o = run(loom_run, work, "mla_head_project_f32",
            {"mla.heads": H, "mla.in": L, "mla.out": V, "mla.x_stride": L, "mla.y_stride": V},
            [o_lat, W["v_b"], np.zeros(H * V)], 2).reshape(H, V)
    chk("v_b per head", o, o_ref)

    # stage 5: attn_output 5120 -> 2048, the same kernel with one head
    y = run(loom_run, work, "mla_head_project_f32",
            {"mla.heads": 1, "mla.in": H * V, "mla.out": O.HIDDEN, "mla.x_stride": 0, "mla.y_stride": O.HIDDEN},
            [o.reshape(-1), W["out"], np.zeros(O.HIDDEN)], 2)
    a = O.attend_absorbed(hs[pos], cache, W, pos, scale)
    b = O.attend_naive(hs[pos], cache, W, pos, scale)
    chk("chained GPU == oracle absorbed", y, a)
    chk("chained GPU == naive (kv_b materialised)", y, b)
    print(f"test_absorbed_attn T={T}: {ok} ok, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
