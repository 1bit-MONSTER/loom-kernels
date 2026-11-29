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
"""cl-nvfp4 (engine#3333): dense NVFP4 prefill GEMM (gen_nvfp4_gemm.py) on a real Inkling-2-Mini BF16 matrix re-quantized
to an NVFP4 blob: y[r][n] = inverse[r] * sum_k x16[r][k] * W[n][k] (f32 out), vs an f64 oracle on the same f16 inputs and
the blob's dequant. Tile sizes are read from the kernel's launch config.
usage: test_nvfp4_gemm.py LOOM_RUN KERNEL_LOOM KERNEL BF16_MATRIX N K ROWS [seed]"""
import os, re, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conv_nvfp4_attn import quant_rows  # noqa: E402
from test_nvfp4_dn import dequant_nvfp4  # noqa: E402
from test_mxfp8_dn import run_loom  # noqa: E402


def main():
    loom_run, kfile, kname, mpath = sys.argv[1:5]
    N, K, R = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
    rng = np.random.default_rng(int(sys.argv[8]) if len(sys.argv) > 8 else 8)
    kt = re.search(r'(?ms)export\("' + kname + r'"\).*?\} launch', open(kfile).read()).group(0)
    consts = dict(re.findall(r"%(\w+) = index\.constant (\d+) : index", kt))
    rt = int(consts[re.search(r"%row_tiles = index\.div %rows, %(\w+)", kt).group(1)])
    ot = int(consts[re.search(r"%out_tiles = index\.div %n, %(\w+)", kt).group(1)])
    bf = np.fromfile(mpath, np.uint16).astype(np.uint32) << 16
    W = bf.view(np.float32).reshape(N, K).astype(np.float64)
    g = np.abs(W).max() / (6 * 448); blk, _ = quant_rows(W, g)
    blob = np.concatenate([np.frombuffer(struct.pack("<fIII", g, N, K, 0x34465056) + b"\0" * 48, np.uint8), blk.astype(np.uint8).reshape(-1)])
    Wd = dequant_nvfp4(blk.astype(np.uint8).reshape(-1), N, K) * g
    x = (rng.standard_normal((R, K)) * 0.7).astype(np.float16)
    inv = rng.uniform(0.5, 2.0, R).astype(np.float32)
    sc = np.stack([1.0 / inv, inv], axis=1).astype(np.float32)
    work = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work"); os.makedirs(work, exist_ok=True)
    p = {}
    for n, a in (("x", x.view(np.uint8)), ("s", sc.view(np.uint8)), ("w", blob), ("y", np.zeros(R * N * 4, np.uint8))):
        p[n] = os.path.join(work, f"nvg_{kname}_{n}.npy"); np.save(p[n], a.reshape(-1))
    args = [loom_run, kfile, "--device=amdgpu", f"--root={kname}", f"--workgroup-count={N // ot},{R // rt},1",
            "--output-max-element-count=100000000"] + [f"--kernel-input-value=i32={v}" for v in (R, K, N)]
    args += [f"--kernel-input-buffer=@{p[n]}" for n in ("x", "s", "w", "y")]
    y = run_loom(args, 3).reshape(R, N)
    ref = (x.astype(np.float64) @ Wd.T) * inv[:, None]
    e = np.abs(y - ref).max() / np.abs(ref).max()
    ok = e < 1e-5
    print(f"{kname} rows={R} [{N}x{K}] tiles {rt}x{ot}: max|d|/max|ref| {e:.2e} -> {'PASS' if ok else 'FAIL'}"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
