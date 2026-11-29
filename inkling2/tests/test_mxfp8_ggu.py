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
"""cl-nvfp4 (engine#3333): prefill GEMM g_moe_ggu_mxfp8_fused_f16o_k2304 (published interleaved MXFP8 w13 + SITU) on
layer-20 experts 0-3. T tokens x 8 routed slots bucketed by expert into 128-row tiles (rowmap = assignment or -1, like
g_moe_bucket); x f16 per token with (scale, inverse). Oracle f64; bar = f16 output + afn logistic.
usage: test_mxfp8_ggu.py LOOM_RUN KERNEL_LOOM W13_BYTES W13_SCALES [tokens] [seed]"""
import os, re, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_mxfp8_dn import dequant_mxfp8  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_nvfp4_dn import dequant_nvfp4  # noqa: E402
FMT = os.environ.get("FMT", "mxfp8")  # nvfp4: the card's own kernel on GGUF NVFP4 bytes + per-expert .scale (spath)
from test_nvfp4_gu import situ  # noqa: E402

K, F, EXPERTS, SLOTS = 2304, 1152, 4, 8


def main():
    loom_run, kfile, wpath, spath = sys.argv[1:5]
    T = int(sys.argv[5]) if len(sys.argv) > 5 else 40
    rng = np.random.default_rng(int(sys.argv[6]) if len(sys.argv) > 6 else 21)
    work = os.path.join(os.path.dirname(os.path.abspath(wpath)), "work"); os.makedirs(work, exist_ok=True)
    w = np.fromfile(wpath, np.uint8); s = np.fromfile(spath, np.uint8)
    E = 2 * F * K
    if FMT == "nvfp4": s = np.fromfile(spath, np.float32)
    ids = rng.integers(0, EXPERTS, (T, SLOTS))
    tiles, rowmap = [], []
    for e in range(EXPERTS):
        a = [t * SLOTS + j for t in range(T) for j in range(SLOTS) if ids[t, j] == e]
        for c in range(0, len(a), 128):
            chunk = a[c:c + 128]; tiles.append((e, len(chunk))); rowmap += chunk + [-1] * (128 - len(chunk))
    R = 128 * len(tiles)
    x = (rng.standard_normal((T, K)) * 0.5).astype(np.float16)
    inv = rng.uniform(0.5, 2.0, T).astype(np.float32)
    sc = np.stack([1.0 / inv, inv], axis=1).astype(np.float32)
    p = {}
    for n, a in (("ti", np.array(tiles, np.int32).view(np.uint8)), ("rm", np.array(rowmap, np.int32).view(np.uint8)),
                 ("x", x.view(np.uint8)), ("sc", sc.view(np.uint8)), ("w", w), ("s", s),
                 ("y", np.zeros(R * F * 2, np.uint8)), ("so", np.zeros(R * 8, np.uint8))):
        p[n] = os.path.join(work, f"ggu_{n}.npy"); np.save(p[n], a.reshape(-1))
    args = [loom_run, kfile, "--device=amdgpu", "--root=g_moe_ggu_mxfp8_fused_f16o_k2304" if FMT == "mxfp8" else "--root=g_moe_ggu_nvfp4_fused_sc_f16o_k2304",
            f"--workgroup-count={F // 64},{R // 128},1", "--output-max-element-count=100000000",
            f"--kernel-input-value=i32={R}", f"--kernel-input-value=i32={K}", f"--kernel-input-value=i32={F}",
            f"--kernel-input-value=i32={T}"] + ([f"--kernel-input-value=i32={int(s.max())}"] if FMT == "mxfp8" else [])
    args += [f"--kernel-input-buffer=@{p[n]}" for n in ("ti", "rm", "x", "sc", "w", "w", "s", "y", "so")]
    r = subprocess.run(args, capture_output=True, text=True, timeout=3000)
    if r.returncode != 0:
        sys.exit(f"loom-run rc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    blocks = re.split(r"binding\[(\d+)\]: hal.buffer_view\n", r.stdout)
    got = {int(blocks[i]): blocks[i + 1] for i in range(1, len(blocks), 2)}
    vals = got[7].strip().split("\n")[0].split("=", 1)[1].split()
    assert "..." not in vals
    y = np.array([int(v) for v in vals], np.uint8).view(np.float16).reshape(R, F).astype(np.float64)
    if FMT == "nvfp4":
        RB = K // 64 * 36
        wd = [dequant_nvfp4(w[e * 2 * F * RB:(e + 1) * 2 * F * RB], 2 * F, K) * float(s[e]) for e in range(EXPERTS)]
    else:
        wd = [dequant_mxfp8(w[e * E:(e + 1) * E], s[e * E // 32:(e + 1) * E // 32], 2 * F, K) for e in range(EXPERTS)]
    ref = np.zeros((R, F)); live = np.array(rowmap) >= 0
    for i, a in enumerate(rowmap):
        if a < 0: continue
        t = a // SLOTS; e = tiles[i // 128][0]
        h = (wd[e] @ x[t].astype(np.float64)) * inv[t]
        ref[i] = situ(h[0::2], h[1::2]) if FMT == "mxfp8" else situ(h[:F], h[F:])
    d = np.abs(y[live] - ref[live]).max() / np.abs(ref[live]).max()
    eq = (y[live] == ref[live].astype(np.float16).astype(np.float64)).mean()
    ok = d < 2e-3
    print(f"g_moe_ggu_{FMT} T={T} rows={R} tiles={tiles}: max|d|/max|ref| {d:.2e}, "
          f"f16-equal {eq*100:.2f} % -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
