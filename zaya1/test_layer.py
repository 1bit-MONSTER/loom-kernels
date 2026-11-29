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
"""engine#3322: ONE ZAYA1 decode layer on the GPU, kernel to kernel, vs zaya_oracle.layer stepping the same token with
the same carried state (conv state, previous normed input, KV cache from the oracle's own prefill of the first P tokens).
All maths is in Loom kernels (zaya_cca_f32.loom + glm-deepseek2's norm/projection kernels); the host only concatenates
buffers and appends the new K/V row to the cache. f32 random weights at ZAYA1-8B's shapes.
usage: test_layer.py LOOM_RUN WORKDIR [P]"""
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zaya_oracle as Z  # noqa: E402

ZK = os.path.join(HERE, "zaya_cca_f32.loom")
GK = os.path.join(HERE, "..", "glm-deepseek2", "mla_absorbed_attn_f32.loom")
ZCFG = {"z.nqk": Z.NQK, "z.icg": Z.ICG, "z.heads": Z.NG, "z.pos": 0, "z.log_theta": float(np.log(Z.THETA)),
        "z.hidden": Z.H, "z.rh": Z.RH, "z.ne1": Z.NE + 1, "z.tokens": 1, "z.d": Z.D, "z.gqa": Z.GQA, "z.in": 4,
        "z.out": 4, "z.experts": Z.NE}
GCFG = {"mla.heads": 1, "mla.in": 4, "mla.out": 4, "mla.x_stride": 0, "mla.y_stride": 4, "mla.tokens": 1, "mla.width": 4,
        "mla.latent": 4, "mla.scale": 1.0, "mla.x_offset": 0, "mla.y_offset": 0, "mla.pos": 0, "mla.log_theta": 1.0,
        "mla.eps": Z.EPS, "mla.experts": 1}


def run(loom_run, work, kfile, root, base, cfg, bufs, outs):
    full = dict(base); full.update(cfg)
    args = [loom_run, kfile, "--device=amdgpu", f"--root={root}", "--output-max-element-count=1000000000"]
    args += [f"--config={k}={v}" for k, v in full.items()]
    for i, b in enumerate(bufs):
        p = os.path.join(work, f"{root}_{i}.npy")
        # raw quantized bytes (uint8) and id lists (int32) keep their dtype; everything else is f32
        keep = getattr(b, "dtype", None) in (np.uint8, np.int32)
        np.save(p, (np.ascontiguousarray(b) if keep else np.ascontiguousarray(b, dtype=np.float32)).reshape(-1))
        args.append(f"--kernel-input-buffer=@{p}")
    r = subprocess.run(args, capture_output=True, text=True, timeout=900)
    if r.returncode:
        sys.exit(f"{root}: rc {r.returncode}\n{r.stderr[-3000:]}")
    blocks = re.split(r"binding\[(\d+)\]: hal.buffer_view\n", r.stdout)
    got = {int(blocks[i]): blocks[i + 1] for i in range(1, len(blocks), 2)}
    res = [np.array([float(v) for v in got[o].strip().split("\n")[0].split("=", 1)[1].split()]) for o in outs]
    return res[0] if len(res) == 1 else res


def main():
    loom_run, work = sys.argv[1], sys.argv[2]
    P = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    os.makedirs(work, exist_ok=True)
    rng = np.random.default_rng(33222)
    W = Z.weights(rng)
    hs = rng.standard_normal((P + 1, Z.H))
    r_prev = rng.standard_normal((P + 1, Z.RH))
    _, st, _, _ = Z.layer(hs[:P], W, Z.fresh_state(), 0, r_prev[:P])            # the oracle's own prefill -> state
    ref, st_ref, r_ref, ch_ref = Z.layer(hs[P:P + 1], W, st, P, r_prev[P:P + 1])  # the step the GPU must reproduce
    conv_state, prev_cur, kc, vc = st
    zr = lambda root, cfg, bufs, outs: run(loom_run, work, ZK, root, ZCFG, cfg, bufs, outs)
    gr = lambda root, cfg, bufs, outs: run(loom_run, work, GK, root, GCFG, cfg, bufs, outs)
    proj = lambda x, w, n, m: gr("mla_head_project_f32", {"mla.in": n, "mla.out": m, "mla.y_stride": m}, [x, w, np.zeros(m)], (2,))
    ok = bad = 0

    def chk(name, got, refv, tol=1e-4):
        nonlocal ok, bad
        rel = float(np.abs(got - refv).max() / max(np.abs(refv).max(), 1e-30))
        good = rel < tol
        ok, bad = (ok + 1, bad) if good else (ok, bad + 1)
        print(f"{'ok  ' if good else 'FAIL'} {name:<40} rel {rel:.2e}")

    h = hs[P]
    cur = gr("mla_rmsnorm_w_f32", {"mla.in": Z.H}, [h, W["attn_norm"], np.zeros(Z.H)], (2,))
    chk("attn_norm", cur, Z.rmsnorm(h, W["attn_norm"]))
    qk = np.concatenate([proj(cur, W["wq"], Z.H, Z.NQ), proj(cur, W["wk"], Z.H, Z.NK)])     # host concat (layout only)
    conv = zr("zaya_cca_conv_step_f32", {}, [qk, conv_state, W["dw"], W["dw_b"], W["grp"], W["grp_b"], np.zeros(Z.NQK)], (6,))
    mixed = zr("zaya_qk_mix_norm_f32", {}, [conv, qk, W["k_scale"], np.zeros(Z.NQK)], (3,))
    qkr = zr("zaya_rope_neox_f32", {"z.pos": P}, [mixed], (0,))
    new_state = zr("zaya_cca_state_shift_f32", {}, [conv_state, qk], (0,))
    chk("conv state after the step", new_state.reshape(2, -1), st_ref[0])
    v = np.concatenate([proj(cur, W["vp1"], Z.H, Z.NK // 2), proj(prev_cur, W["vp2"], Z.H, Z.NK // 2)])
    chk("V = [vp1 cur | vp2 prev_cur]", v, st_ref[3][-1].reshape(-1))
    chk("K row appended to the cache", qkr[Z.NQ:], st_ref[2][-1].reshape(-1))
    kc2 = np.concatenate([kc.reshape(-1), qkr[Z.NQ:]]); vc2 = np.concatenate([vc.reshape(-1), v])  # host append
    att = zr("zaya_attn_decode_f32", {"z.heads": Z.NH, "z.tokens": P + 1}, [qkr[:Z.NQ], kc2, vc2, np.zeros(Z.NQ)], (3,))
    a = proj(att, W["wo"], Z.NQ, Z.H)
    h1 = zr("zaya_res_scale_f32", {"z.out": Z.H}, [a, W["hs_b"], W["hs_w"], h, W["res_b"], W["res_w"], np.zeros(Z.H)], (6,))
    post = gr("mla_rmsnorm_w_f32", {"mla.in": Z.H}, [h1, W["post_attn_norm"], np.zeros(Z.H)], (2,))
    r_out, probs, sel = zr("zaya_router_f32", {}, [post, W["gate_inp"], W["gate_inp_b"], W["eda"], r_prev[P], W["ffn_norm"],
                           W["ffn_gate"], W["ffn_gate_b"], W["mlp2"], W["mlp2_b"], W["mlp4"], W["bias"], np.zeros(Z.RH),
                           np.zeros(Z.RH), np.zeros(Z.RH), np.zeros(Z.NE + 1), np.zeros(3)], (12, 15, 16))
    chk("router state (next layer's EDA input)", r_out, r_ref[0])
    e_ref, k_ref = ch_ref[0]
    same = int(sel[0]) == e_ref and bool(sel[1]) == k_ref
    ok, bad = (ok + 1, bad) if same else (ok, bad + 1)
    print(f"{'ok  ' if same else 'FAIL'} {'expert / keep':<40} gpu [{int(sel[0])}, {int(sel[1])}] ref [{e_ref}, {int(k_ref)}]")
    gu = zr("zaya_expert_project_f32", {"z.in": Z.H, "z.out": 2 * Z.EXP_FF}, [post, W["gate_up"], sel, np.zeros(2 * Z.EXP_FF)], (3,))
    act = zr("zaya_swiglu_packed_f32", {"z.out": Z.EXP_FF}, [gu, np.zeros(Z.EXP_FF)], (1,))
    y = zr("zaya_expert_project_f32", {"z.in": Z.EXP_FF, "z.out": Z.H}, [act, W["down"], sel, np.zeros(Z.H)], (3,))
    m = zr("zaya_moe_finish_f32", {"z.out": Z.H}, [y, sel, np.zeros(Z.H)], (2,))
    h2 = zr("zaya_res_scale_f32", {"z.out": Z.H}, [m, W["hsm_b"], W["hsm_w"], h1, W["rsm_b"], W["rsm_w"], np.zeros(Z.H)], (6,))
    chk("LAYER OUTPUT (one decode step, chained)", h2, ref[0])
    print(f"test_layer P={P}: {ok} ok, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
