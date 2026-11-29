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
"""cl-nvfp4 (engine#3333): g_moe_gu_mxfp8_fused_q8_k2304_r4 on the PUBLISHED layer-20 MXFP8 w13 experts 0-3
(interleaved gate/up rows as in the safetensors), vs the exact q8 oracle and f64 unquantized; SITU in f64.
usage: test_mxfp8_gu.py LOOM_RUN KERNEL_LOOM W13_BYTES W13_SCALES [tokens] [seed]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_nvfp4_dn import quant_q8  # noqa: E402
from test_nvfp4_gu import situ  # noqa: E402
from test_mxfp8_dn import dequant_mxfp8, run_loom  # noqa: E402

K, F, EXPERTS, SLOTS = 2304, 1152, 4, 8


def main():
    loom_run, kfile, wpath, spath = sys.argv[1:5]
    T = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    rng = np.random.default_rng(int(sys.argv[6]) if len(sys.argv) > 6 else 9)
    work = os.path.join(os.path.dirname(os.path.abspath(wpath)), "work"); os.makedirs(work, exist_ok=True)
    w = np.fromfile(wpath, np.uint8); s = np.fromfile(spath, np.uint8)
    assert w.size == EXPERTS * 2 * F * K and s.size == EXPERTS * 2 * F * K // 32
    R = T * SLOTS
    ids = np.stack([rng.choice(EXPERTS, SLOTS) for _ in range(T)]).reshape(-1).astype(np.int32)
    x = (rng.standard_normal((T, K)) * rng.uniform(0.05, 4.0, (T, 1))).astype(np.float32)
    xq, q, da = quant_q8(x)
    p = {}
    for n, a in (("ids", ids.view(np.uint8)), ("x", xq), ("w", w), ("s", s), ("y", np.zeros(R * F * 4, np.uint8))):
        p[n] = os.path.join(work, f"mxgu_{n}.npy"); np.save(p[n], a)
    args = [loom_run, kfile, "--device=amdgpu", "--root=g_moe_gu_mxfp8_fused_q8_k2304_r4",
            f"--workgroup-count={R},{F // 4},1", "--output-max-element-count=100000000",
            f"--kernel-input-value=i32={F}", f"--kernel-input-value=i32={R}"]
    args += [f"--kernel-input-buffer=@{p[n]}" for n in ("ids", "x", "w", "s", "y")]
    y = run_loom(args, 4).reshape(R, F)
    E = 2 * F * K
    wd = [dequant_mxfp8(w[e * E:(e + 1) * E], s[e * E // 32:(e + 1) * E // 32], 2 * F, K) for e in range(EXPERTS)]
    xdq = (q.reshape(T, K // 32, 32) * da[:, :, None]).reshape(T, K)
    def ref(xin):
        out = np.empty((R, F))
        for t in range(R):
            h = wd[ids[t]] @ xin[t // SLOTS]
            out[t] = situ(h[0::2], h[1::2])   # published layout: row 2i = gate i, 2i+1 = up i
        return out
    exact, full = ref(xdq), ref(x.astype(np.float64))
    sc = np.abs(exact).max()
    e1, e2 = np.abs(y - exact).max() / sc, np.abs(y - full).max() / sc
    print(f"g_moe_gu_mxfp8_fused_q8_k2304_r4 tokens={T} slots={R}: max|d|/max|ref| vs exact-q8 oracle {e1:.2e}, "
          f"vs f64 unquantized {e2:.2e}")
    ok = e1 < 1e-5
    print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
