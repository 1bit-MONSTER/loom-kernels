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
"""cl-nvfp4 (engine#3333): prefill GEMM g_moe_gdn_mxfp8_f16o_k1152 on the PUBLISHED layer-20 MXFP8 down experts.
Row tiles of 128 sorted rows, each tile one expert (tile_info = expert, live rows); x f16 [rows][1152], per-row
(scale, inverse); y f16 [rows][2304] = inverse * W_e x. Oracle in f64; bar = f16 output rounding.
usage: test_mxfp8_gdn.py LOOM_RUN KERNEL_LOOM W2_BYTES W2_SCALES [seed]"""
import os, re, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_mxfp8_dn import dequant_mxfp8  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_nvfp4_dn import dequant_nvfp4  # noqa: E402
FMT = os.environ.get("FMT", "mxfp8")  # nvfp4: the card's own kernel on GGUF NVFP4 bytes + per-expert .scale (spath)

K, N, EXPERTS = 1152, 2304, 4


def main():
    loom_run, kfile, wpath, spath = sys.argv[1:5]
    rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 3)
    work = os.path.join(os.path.dirname(os.path.abspath(wpath)), "work"); os.makedirs(work, exist_ok=True)
    w = np.fromfile(wpath, np.uint8); s = np.fromfile(spath, np.uint8)
    if FMT == "nvfp4": s = np.fromfile(spath, np.float32)
    tiles = [(1, 128), (3, 100), (0, 37)]
    R = 128 * len(tiles)
    sref = int(s.max()) if FMT == "mxfp8" else 0
    ti = np.array(tiles, np.int32)
    x = (rng.standard_normal((R, K)) * 0.5).astype(np.float16)
    inv = rng.uniform(0.5, 2.0, R).astype(np.float32)
    sc = np.stack([1.0 / inv, inv], axis=1).astype(np.float32)
    p = {}
    for n, a in (("ti", ti.view(np.uint8)), ("rm", np.zeros(R * 4, np.uint8)), ("x", x.view(np.uint8)),
                 ("sc", sc.view(np.uint8)), ("w", w), ("s", s), ("y", np.zeros(R * N * 2, np.uint8))):
        p[n] = os.path.join(work, f"gdn_{n}.npy"); np.save(p[n], a.reshape(-1))
    args = [loom_run, kfile, "--device=amdgpu", f"--root=g_moe_gdn_{FMT}_f16o_k1152" if FMT == "mxfp8" else "--root=g_moe_gdn_nvfp4_sc_f16o_k1152",
            f"--workgroup-count={N // 128},{R // 128},1", "--output-max-element-count=100000000",
            f"--kernel-input-value=i32={R}", f"--kernel-input-value=i32={K}", f"--kernel-input-value=i32={N}",
            f"--kernel-input-value=i32={R}"] + ([f"--kernel-input-value=i32={sref}"] if FMT == "mxfp8" else [])
    args += [f"--kernel-input-buffer=@{p[n]}" for n in (("ti", "rm", "x", "sc", "w", "s", "y"))]
    r = subprocess.run(args, capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        sys.exit(f"loom-run rc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    blocks = re.split(r"binding\[(\d+)\]: hal.buffer_view\n", r.stdout)
    got = {int(blocks[i]): blocks[i + 1] for i in range(1, len(blocks), 2)}
    vals = got[6].strip().split("\n")[0].split("=", 1)[1].split()
    assert "..." not in vals
    y = np.array([int(v) for v in vals], np.uint8).view(np.float16).reshape(R, N).astype(np.float64)
    if FMT == "nvfp4":
        RB = K // 64 * 36
        wd = [dequant_nvfp4(w[e * N * RB:(e + 1) * N * RB], N, K) * float(s[e]) for e in range(EXPERTS)]
    else:
        wd = [dequant_mxfp8(w[e * N * K:(e + 1) * N * K], s[e * N * K // 32:(e + 1) * N * K // 32], N, K)
              for e in range(EXPERTS)]
    worst, exact_share = 0.0, []
    for t, (e, live) in enumerate(tiles):
        rows = slice(128 * t, 128 * t + live)
        ref = (x[rows].astype(np.float64) @ wd[e].T) * inv[rows, None]
        d = np.abs(y[rows] - ref).max() / np.abs(ref).max()
        worst = max(worst, d)
        exact_share.append((y[rows] == ref.astype(np.float16).astype(np.float64)).mean())
        print(f"  tile {t} expert {e} live {live}: max|d|/max|ref| {d:.2e}, f16-equal to rounded oracle "
              f"{exact_share[-1]*100:.2f} %")
    ok = worst < 1e-3 and min(exact_share) > 0.98
    print(f"g_moe_gdn_{FMT} sref={sref}: worst {worst:.2e} -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
