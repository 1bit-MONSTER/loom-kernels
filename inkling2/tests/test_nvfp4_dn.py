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
"""cl-nvfp4: run the loom-fun Inkling-2-Mini card's NVFP4 MoE down kernel (g_moe_dn_nvfp4_q8_k1152_r4) with loom-run on
REAL layer-0 expert bytes (unsloth UD-Q4_K_XL = the published modelopt NVFP4, repacked losslessly) and compare with
  (a) an exact oracle: the same q8_1 activations (emulated bit for bit) x ggml's NVFP4 dequant, accumulated in f64;
  (b) the f64 product with the unquantized activations (what the q8 activation step costs).
usage: test_nvfp4_dn.py LOOM_RUN LLM_LOOM WEIGHTS(4 experts) [rows] [seed]
"""
import os, re, subprocess, sys
import numpy as np

K, N, EXPERTS = 1152, 2304, 4
ROW_BYTES, BLOCK = 648, 36
KV = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.float64)  # kvalues_mxfp4 (2 x E2M1)


def ue4m3_half(b):
    b = b.astype(np.int64)
    e, m = (b >> 3) & 15, b & 7
    raw = np.where(e == 0, m * 2.0 ** -9, (1 + m / 8.0) * 2.0 ** (e - 7))
    return np.where((b == 0) | (b == 0x7F), 0.0, raw * 0.5)


def dequant_nvfp4(raw, rows, k):
    blk = raw.reshape(rows, k // 64, 36)
    s = ue4m3_half(blk[:, :, :4])                       # [rows, nb, 4]
    q = blk[:, :, 4:].reshape(rows, k // 64, 4, 8)
    codes = np.concatenate([q & 15, q >> 4], axis=3)    # [rows, nb, 4, 16]
    return (KV[codes] * s[:, :, :, None]).reshape(rows, k)


def quant_q8(x):
    """g_quant_q8 bit for bit: d = amax/127 (f32), q = round(x/d) (half away from zero), meta = (f16(d) as f32, sum q)."""
    t, k = x.shape
    g = x.reshape(t, k // 32, 32).astype(np.float32)
    amax = np.abs(g).max(axis=2)
    d = (amax / np.float32(127.0)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        sc = (g / d[:, :, None]).astype(np.float32)
    q = np.where(amax[:, :, None] != 0, np.sign(sc) * np.floor(np.abs(sc) + 0.5), 0).astype(np.int8)
    da = d.astype(np.float16).astype(np.float32)
    meta = np.stack([da, q.astype(np.int32).sum(axis=2).astype(np.float32)], axis=2)
    buf = np.concatenate([q.reshape(-1).view(np.uint8), meta.reshape(-1).view(np.uint8)])
    return buf, q.astype(np.float64), da.astype(np.float64)


def main():
    loom_run, llm, wpath = sys.argv[1:4]
    T = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 7)
    work = os.path.join(os.path.dirname(os.path.abspath(wpath)), "work")
    os.makedirs(work, exist_ok=True)
    w = np.fromfile(wpath, np.uint8)
    assert w.size == EXPERTS * N * ROW_BYTES
    ids = rng.integers(0, EXPERTS, T).astype(np.int32)
    x = (rng.standard_normal((T, K)) * rng.uniform(0.01, 3.0, (T, 1))).astype(np.float32)
    x[0, :32] = 0.0                                     # an all-zero group (d = 0 path)
    xq, q, da = quant_q8(x)
    paths = {}
    for name, arr in (("ids", ids.view(np.uint8)), ("x", xq), ("w", w), ("y", np.zeros(T * N * 4, np.uint8))):
        paths[name] = os.path.join(work, f"dn_{name}.npy"); np.save(paths[name], arr)
    args = [loom_run, llm, "--device=amdgpu", "--root=g_moe_dn_nvfp4_q8_k1152_r4",
            f"--workgroup-count={T},{N // 4},1", "--output-max-element-count=100000000",
            f"--kernel-input-value=i32={N}", f"--kernel-input-value=i32={T}"]
    args += [f"--kernel-input-buffer=@{paths[n]}" for n in ("ids", "x", "w", "y")]
    r = subprocess.run(args, capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        sys.exit(f"loom-run rc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    blocks = re.split(r"binding\[(\d+)\]: hal.buffer_view\n", r.stdout)
    got = {int(blocks[i]): blocks[i + 1] for i in range(1, len(blocks), 2)}
    vals = got[3].strip().split("\n")[0].split("=", 1)[1].split()
    if "..." in vals:
        sys.exit("loom-run truncated the output")
    yb = np.array([int(v) for v in vals], np.uint8) if all(v.lstrip("-").isdigit() for v in vals[:8]) else None
    y = yb.view(np.float32).reshape(T, N).astype(np.float64) if yb is not None else np.array(vals, float).reshape(T, N)
    wd = [dequant_nvfp4(w[e * N * ROW_BYTES:(e + 1) * N * ROW_BYTES], N, K) for e in range(EXPERTS)]
    xdq = (q.reshape(T, K // 32, 32) * da[:, :, None]).reshape(T, K)
    exact = np.stack([wd[ids[t]] @ xdq[t] for t in range(T)])
    full = np.stack([wd[ids[t]] @ x[t].astype(np.float64) for t in range(T)])
    scale = np.abs(exact).max()
    e_exact = np.abs(y - exact).max() / scale
    e_full = np.abs(y - full).max() / scale
    print(f"g_moe_dn_nvfp4_q8_k1152_r4 T={T} ids={np.bincount(ids, minlength=EXPERTS).tolist()}: "
          f"max|d|/max|ref| vs exact-q8 oracle {e_exact:.2e}, vs f64 unquantized {e_full:.2e}")
    ok = e_exact < 1e-5
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
