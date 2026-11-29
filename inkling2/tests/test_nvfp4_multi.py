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
"""cl-nvfp4 (engine#3333): multi-weight dense NVFP4 decode kernels (pair: 2 weights, one n; pmv mM: M weights, own n each)
on real L0 attn_q BF16 rows re-quantized per weight (each its own global scale), vs the exact q8 oracle.
usage: test_nvfp4_multi.py LOOM_RUN KERNEL_LOOM KERNEL n1[,n2,...] [tokens] [seed]"""
import os, re, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conv_nvfp4_attn import quant_rows  # noqa: E402
from test_nvfp4_dn import dequant_nvfp4, quant_q8  # noqa: E402
from test_mxfp8_dn import run_loom  # noqa: E402
K = 2304


def main():
    loom_run, kfile, kname = sys.argv[1:4]
    ns = [int(v) for v in sys.argv[4].split(",")]
    T = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    rng = np.random.default_rng(int(sys.argv[6]) if len(sys.argv) > 6 else 6)
    src = open(kfile).read()
    kt = re.search(r'(?ms)^kernel\.def export\("' + kname + r'"\).*?\} launch', src).group(0)
    rows_per = int(re.search(r"%rows_per = index\.constant (\d+)", kt).group(1))
    tg = int(re.search(r"%tg = index\.constant (\d+)", kt).group(1))
    pair = "_pair_" in kname
    bf = np.fromfile(os.environ.get("WQ0_BF16", os.path.expanduser("~/tmp-cl-nvfp4/hdr/wq0.bin")), np.uint16).astype(np.uint32) << 16
    WQ = bf.view(np.float32).reshape(3072, K).astype(np.float64)
    blobs, Wds, start = [], [], 0
    for i, n in enumerate(ns):
        W = np.roll(WQ, -start, axis=0)[:n] * (1 + 0.5 * i)   # distinct rows + magnitudes per weight
        start += 517
        g = np.abs(W).max() / (6 * 448); blk, _ = quant_rows(W, g)
        blobs.append(np.concatenate([np.frombuffer(struct.pack("<fIII", g, n, K, 0x34465056) + b"\0" * 48, np.uint8),
                                     blk.astype(np.uint8).reshape(-1)]))
        Wds.append(dequant_nvfp4(blk.astype(np.uint8).reshape(-1), n, K) * g)
    x = (rng.standard_normal((T, K)) * rng.uniform(0.05, 3.0, (T, 1))).astype(np.float32)
    xq, q, da = quant_q8(x)
    work = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work"); os.makedirs(work, exist_ok=True)
    def save(n, a):
        pth = os.path.join(work, f"nvm_{kname}_{n}.npy"); np.save(pth, a); return pth
    bufs = [save("x", xq)] + [save(f"w{i}", b) for i, b in enumerate(blobs)] + [save(f"y{i}", np.zeros(T * n * 4, np.uint8)) for i, n in enumerate(ns)]
    rg = ns[0] // rows_per if pair else sum(n // rows_per for n in ns)
    scal = [ns[0]] if pair else ns
    args = [loom_run, kfile, "--device=amdgpu", f"--root={kname}", f"--workgroup-count={(T + tg - 1) // tg},{rg},1",
            "--output-max-element-count=100000000"] + [f"--kernel-input-value=i32={v}" for v in scal + [T, 0]]
    args += [f"--kernel-input-buffer=@{b}" for b in bufs]
    xdq = (q.reshape(T, K // 32, 32) * da[:, :, None]).reshape(T, K)
    worst = 0.0
    for i, n in enumerate(ns):
        y = run_loom(args, 1 + len(ns) + i).reshape(T, n)
        ex = xdq @ Wds[i].T; e = np.abs(y - ex).max() / np.abs(ex).max(); worst = max(worst, e)
        print(f"  weight {i} n={n}: {e:.2e}")
    ok = worst < 1e-5
    print(f"{kname} T={T} n={ns}: worst {worst:.2e} -> {'PASS' if ok else 'FAIL'}"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
