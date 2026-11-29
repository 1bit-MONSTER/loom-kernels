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
"""engine#3322: zaya_cca_f32.loom vs zaya_oracle.cca_qkv for one decode token with a carried state.
usage: test_cca.py LOOM_RUN WORKDIR [POS]"""
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zaya_oracle as Z  # noqa: E402

KFILE = os.environ.get("ZAYA_LOOM", os.path.join(HERE, "zaya_cca_f32.loom"))
TOL = 1e-4


def run(loom_run, work, root, cfg, bufs, outs):
    full = {"z.nqk": Z.NQK, "z.icg": Z.ICG, "z.heads": Z.NG, "z.pos": 0, "z.log_theta": float(np.log(Z.THETA))}
    full.update(cfg)
    args = [loom_run, KFILE, "--device=amdgpu", f"--root={root}", "--output-max-element-count=100000000"]
    args += [f"--config={k}={v}" for k, v in full.items()]
    for i, b in enumerate(bufs):
        p = os.path.join(work, f"{root}_{i}.npy"); np.save(p, np.ascontiguousarray(b, dtype=np.float32).reshape(-1))
        args.append(f"--kernel-input-buffer=@{p}")
    r = subprocess.run(args, capture_output=True, text=True, timeout=600)
    if r.returncode:
        sys.exit(f"{root}: rc {r.returncode}\n{r.stderr[-3000:]}")
    blocks = re.split(r"binding\[(\d+)\]: hal.buffer_view\n", r.stdout)
    got = {int(blocks[i]): blocks[i + 1] for i in range(1, len(blocks), 2)}
    return [np.array([float(v) for v in got[o].strip().split("\n")[0].split("=", 1)[1].split()]) for o in outs]


def main():
    loom_run, work = sys.argv[1], sys.argv[2]
    pos = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    os.makedirs(work, exist_ok=True)
    rng = np.random.default_rng(3322)
    W = Z.weights(rng)
    cur = rng.standard_normal((1, Z.H))
    state = rng.standard_normal((2, Z.NQK))
    q, k, v, new_state, _ = Z.cca_qkv(cur, W, state.copy(), np.zeros(Z.H), pos)
    qk = np.concatenate([cur @ W["wq"].T, cur @ W["wk"].T], axis=1)[0]
    ok = bad = 0

    def chk(name, got, ref):
        nonlocal ok, bad
        rel = float(np.abs(got - ref).max() / np.abs(ref).max())
        good = rel < TOL
        ok, bad = (ok + 1, bad) if good else (ok, bad + 1)
        print(f"{'ok  ' if good else 'FAIL'} {name:<36} rel {rel:.2e}")

    # stage 1: both convs
    conv, = run(loom_run, work, "zaya_cca_conv_step_f32", {},
                [qk, state, W["dw"], W["dw_b"], W["grp"], W["grp_b"], np.zeros(Z.NQK)], (6,))
    x = np.concatenate([state, qk[None]], axis=0)
    dw = np.stack([x[t] * W["dw"][:, 0] + x[t + 1] * W["dw"][:, 1] for t in range(2)]) + W["dw_b"]
    dwg = dw.reshape(2, Z.NG, Z.ICG)
    conv_ref = (sum(np.einsum("goi,gi->go", W["grp"][tap], dwg[tap]) for tap in range(2))).reshape(-1) + W["grp_b"]
    chk("depthwise + grouped conv (one step)", conv, conv_ref)
    # stage 2: mix + per-head rms + k_scale
    mixed, = run(loom_run, work, "zaya_qk_mix_norm_f32", {}, [conv, qk, W["k_scale"], np.zeros(Z.NQK)], (3,))
    # pre-rope reference (the oracle's cca_qkv before its rope step)
    qpre, kpre = qk[:Z.NQ].reshape(Z.NH, Z.D), qk[Z.NQ:].reshape(Z.NKV, Z.D)
    qm = conv_ref[:Z.NQ].reshape(Z.NH, Z.D) + 0.5 * (qpre + np.repeat(kpre, Z.GQA, axis=0))
    km = conv_ref[Z.NQ:].reshape(Z.NKV, Z.D) + 0.5 * (qpre.reshape(Z.NKV, Z.GQA, Z.D).mean(1) + kpre)
    pre = np.concatenate([Z.rmsnorm(qm, eps=1e-24).reshape(-1),
                          (Z.rmsnorm(km, eps=1e-24) * W["k_scale"][:, None]).reshape(-1)])
    chk("mix + per-head rms + k_scale (pre-rope)", mixed, pre)
    # stage 3: NEOX rope in place on all 10 heads. Far out the f32 angle runs out of bits, so the bar is ggml's own f32
    # NEOX rope against f64 on the same values (as for GLM, engine#3221), plus TOL.
    roped, = run(loom_run, work, "zaya_rope_neox_f32", {"z.pos": pos}, [mixed], (0,))
    ref64 = np.concatenate([q.reshape(-1), k.reshape(-1)])
    half = Z.ROT // 2
    f = np.float32(1.0); ts = np.float32(Z.THETA ** (-2.0 / Z.ROT)); fr = np.empty(half, np.float32)
    for i in range(half):
        fr[i] = f; f = np.float32(f * ts)
    ang = (np.float32(pos) * fr).astype(np.float64); c, sn = np.cos(ang), np.sin(ang)
    g = mixed.reshape(Z.NG, Z.D).copy(); a_, b_ = g[:, :half].copy(), g[:, half:Z.ROT].copy()
    g[:, :half], g[:, half:Z.ROT] = a_ * c - b_ * sn, a_ * sn + b_ * c
    ggml_err = float(np.abs(g.reshape(-1) - ref64).max() / np.abs(ref64).max())
    ours = float(np.abs(roped - ref64).max() / np.abs(ref64).max())
    good = ours <= 2 * ggml_err + TOL
    ok, bad = (ok + 1, bad) if good else (ok, bad + 1)
    print(f"{'ok  ' if good else 'FAIL'} {'q|k after NEOX rope vs f64':<36} ours {ours:.2e}, ggml-f32 {ggml_err:.2e}")
    # state shift
    st, = run(loom_run, work, "zaya_cca_state_shift_f32", {}, [state, qk], (0,))
    chk("state shift (s0 <- s1, s1 <- qk)", st.reshape(2, -1), new_state)
    print(f"test_cca pos={pos}: {ok} ok, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
