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
"""cl-nvfp4 (engine#3333): g_moe_dn_mxfp8_q8_k1152_r4 (mxfp8_moe.loom) with loom-run on the PUBLISHED Inkling-2-Mini
layer-20 MXFP8 down experts 0-3 (F8_E4M3 + UE8M0 per 32, bytes as in the safetensors), vs
  (a) exact oracle: the same q8 activations (g_quant_q8 bit for bit) x the MXFP8 dequant, f64;
  (b) f64 with unquantized activations.
usage: test_mxfp8_dn.py LOOM_RUN KERNEL_LOOM W_BYTES W_SCALES [tokens] [seed]
"""
import os, re, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_nvfp4_dn import quant_q8  # noqa: E402

K, N, EXPERTS = 1152, 2304, 4


def e4m3(b):
    b = b.astype(np.int64)
    s, e, m = (b >> 7) & 1, (b >> 3) & 15, b & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7))
    v = np.where((b & 0x7F) == 0x7F, np.nan, v)
    return np.where(s == 1, -v, v)


def dequant_mxfp8(wb, sb, rows, k):
    w = e4m3(wb).reshape(rows, k // 32, 32)
    s = 2.0 ** (sb.astype(np.int64).reshape(rows, k // 32) - 127)
    return (w * s[:, :, None]).reshape(rows, k)


def run_loom(args, out_binding):
    r = subprocess.run(args, capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        sys.exit(f"loom-run rc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    blocks = re.split(r"binding\[(\d+)\]: hal.buffer_view\n", r.stdout)
    got = {int(blocks[i]): blocks[i + 1] for i in range(1, len(blocks), 2)}
    vals = got[out_binding].strip().split("\n")[0].split("=", 1)[1].split()
    if "..." in vals:
        sys.exit("loom-run truncated the output")
    return np.array([int(v) for v in vals], np.uint8).view(np.float32).astype(np.float64)


def main():
    loom_run, kfile, wpath, spath = sys.argv[1:5]
    T = int(sys.argv[5]) if len(sys.argv) > 5 else 16
    rng = np.random.default_rng(int(sys.argv[6]) if len(sys.argv) > 6 else 5)
    work = os.path.join(os.path.dirname(os.path.abspath(wpath)), "work"); os.makedirs(work, exist_ok=True)
    w = np.fromfile(wpath, np.uint8); s = np.fromfile(spath, np.uint8)
    assert w.size == EXPERTS * N * K and s.size == EXPERTS * N * K // 32
    ids = rng.integers(0, EXPERTS, T).astype(np.int32)
    x = (rng.standard_normal((T, K)) * rng.uniform(0.01, 3.0, (T, 1))).astype(np.float32)
    x[0, :32] = 0.0
    xq, q, da = quant_q8(x)
    p = {}
    for n, a in (("ids", ids.view(np.uint8)), ("x", xq), ("w", w), ("s", s), ("y", np.zeros(T * N * 4, np.uint8))):
        p[n] = os.path.join(work, f"mxdn_{n}.npy"); np.save(p[n], a)
    args = [loom_run, kfile, "--device=amdgpu", "--root=g_moe_dn_mxfp8_q8_k1152_r4",
            f"--workgroup-count={T},{N // 4},1", "--output-max-element-count=100000000",
            f"--kernel-input-value=i32={N}", f"--kernel-input-value=i32={T}"]
    args += [f"--kernel-input-buffer=@{p[n]}" for n in ("ids", "x", "w", "s", "y")]
    y = run_loom(args, 4).reshape(T, N)
    wd = [dequant_mxfp8(w[e * N * K:(e + 1) * N * K], s[e * N * K // 32:(e + 1) * N * K // 32], N, K)
          for e in range(EXPERTS)]
    assert all(np.isfinite(x_).all() for x_ in wd)
    xdq = (q.reshape(T, K // 32, 32) * da[:, :, None]).reshape(T, K)
    exact = np.stack([wd[ids[t]] @ xdq[t] for t in range(T)])
    full = np.stack([wd[ids[t]] @ x[t].astype(np.float64) for t in range(T)])
    sc = np.abs(exact).max()
    e1, e2 = np.abs(y - exact).max() / sc, np.abs(y - full).max() / sc
    print(f"g_moe_dn_mxfp8_q8_k1152_r4 T={T} ids={np.bincount(ids, minlength=EXPERTS).tolist()}: max|d|/max|ref| "
          f"vs exact-q8 oracle {e1:.2e}, vs f64 unquantized {e2:.2e}")
    ok = e1 < 1e-5
    print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
