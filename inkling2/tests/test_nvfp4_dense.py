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
"""cl-nvfp4 (engine#3333) speed arm: a single-weight dense NVFP4 decode matvec (gen_nvfp4_dense.py) on a REAL Inkling-2-Mini
BF16 matrix re-quantized by conv_nvfp4_attn.quant_rows (blob = 64-byte header + ggml NVFP4 rows), vs the exact oracle:
the kernel's own q8 activations (bit for bit) x the blob's dequant, f64. Geometry (rows/WG, tokens/group) is read from the
kernel's launch config text. usage: test_nvfp4_dense.py LOOM_RUN KERNEL_LOOM KERNEL BF16_MATRIX ROWS K [tokens] [seed]"""
import os, re, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conv_nvfp4_attn import quant_rows  # noqa: E402
from test_nvfp4_dn import dequant_nvfp4, quant_q8  # noqa: E402
from test_mxfp8_dn import run_loom  # noqa: E402


def main():
    loom_run, kfile, kname, mpath = sys.argv[1:5]
    N, K = int(sys.argv[5]), int(sys.argv[6])
    T = int(sys.argv[7]) if len(sys.argv) > 7 else 1
    rng = np.random.default_rng(int(sys.argv[8]) if len(sys.argv) > 8 else 4)
    src = open(kfile).read()
    kt = re.search(r'(?ms)^kernel\.def export\("' + kname + r'"\).*?\} launch', src).group(0)
    rows_per = int(re.search(r"%rows_per = index\.constant (\d+)", kt).group(1))
    tg = int(re.search(r"%tg = index\.constant (\d+)", kt).group(1))
    bf = np.fromfile(mpath, np.uint16).astype(np.uint32) << 16
    W = bf.view(np.float32).reshape(N, K).astype(np.float64)
    g = np.abs(W).max() / (6 * 448)
    blk, _ = quant_rows(W, g)
    blob = np.concatenate([np.frombuffer(struct.pack("<fIII", g, N, K, 0x34465056) + b"\0" * 48, np.uint8),
                           blk.astype(np.uint8).reshape(-1)])
    Wd = dequant_nvfp4(blk.astype(np.uint8).reshape(-1), N, K) * g
    x = (rng.standard_normal((T, K)) * rng.uniform(0.05, 3.0, (T, 1))).astype(np.float32)
    xq, q, da = quant_q8(x)
    work = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work"); os.makedirs(work, exist_ok=True)
    p = {}
    for n, a in (("x", xq), ("w", blob), ("y", np.zeros(T * N * 4, np.uint8))):
        p[n] = os.path.join(work, f"nvd_{kname}_{n}.npy"); np.save(p[n], a)
    args = [loom_run, kfile, "--device=amdgpu", f"--root={kname}",
            f"--workgroup-count={(T + tg - 1) // tg},{N // rows_per},1", "--output-max-element-count=100000000",
            f"--kernel-input-value=i32={N}", f"--kernel-input-value=i32={T}", "--kernel-input-value=i32=0"]
    args += [f"--kernel-input-buffer=@{p[n]}" for n in ("x", "w", "y")]
    y = run_loom(args, 2).reshape(T, N)
    xdq = (q.reshape(T, K // 32, 32) * da[:, :, None]).reshape(T, K)
    exact = xdq @ Wd.T
    full = x.astype(np.float64) @ W.T
    e1 = np.abs(y - exact).max() / np.abs(exact).max()
    e2 = np.abs(y - full).max() / np.abs(full).max()
    ok = e1 < 1e-5
    print(f"{kname} T={T} [{N}x{K}]: max|d|/max|ref| vs exact oracle {e1:.2e}; vs BF16 weights + f32 activations {e2:.2e} -> "
          f"{'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
