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
"""cl-nvfp4: the card's routed gate_up decode kernel g_moe_gu_nvfp4_fused_sc_q8_k2304_r4 (NVFP4 gate+up rows of one
expert, per-expert global scale, SITU) on REAL layer-0 expert bytes + the GGUF's real per-expert .scale, vs
  (a) exact oracle: same q8 activations x ggml NVFP4 dequant (f64), x scale, SITU in f64 (llama.cpp's inkling2 form:
      beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb), beta 4, lb 25);
  (b) the same with unquantized activations.
One input row per token, shared by its 8 routed slots (x row = slot / 8), like top-8 routing.
usage: test_nvfp4_gu.py LOOM_RUN LLM_LOOM WEIGHTS(4 experts) SCALE(128 f32) [tokens] [seed]
"""
import os, re, subprocess, sys
import numpy as np
from test_nvfp4_dn import dequant_nvfp4, quant_q8

K, F, EXPERTS, SLOTS = 2304, 1152, 4, 8
ROW_BYTES = 1296
BETA, LB = 4.0, 25.0


def situ(g, u):
    sig = 1.0 / (1.0 + np.exp(-g))
    return BETA * np.tanh(g / BETA) * sig * LB * np.tanh(u / LB)


def main():
    loom_run, llm, wpath, spath = sys.argv[1:5]
    T = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    rng = np.random.default_rng(int(sys.argv[6]) if len(sys.argv) > 6 else 11)
    work = os.path.join(os.path.dirname(os.path.abspath(wpath)), "work"); os.makedirs(work, exist_ok=True)
    w = np.fromfile(wpath, np.uint8); assert w.size == EXPERTS * 2 * F * ROW_BYTES
    gscale = np.fromfile(spath, np.float32); assert gscale.size == 128
    R = T * SLOTS
    ids = np.stack([rng.choice(EXPERTS, SLOTS, replace=True) for _ in range(T)]).reshape(-1).astype(np.int32)
    x = (rng.standard_normal((T, K)) * rng.uniform(0.05, 4.0, (T, 1))).astype(np.float32)
    xq, q, da = quant_q8(x)
    p = {}
    for n, a in (("ids", ids.view(np.uint8)), ("x", xq), ("w", w), ("s", gscale.view(np.uint8)),
                 ("y", np.zeros(R * F * 4, np.uint8))):
        p[n] = os.path.join(work, f"gu_{n}.npy"); np.save(p[n], a)
    args = [loom_run, llm, "--device=amdgpu", "--root=g_moe_gu_nvfp4_fused_sc_q8_k2304_r4",
            f"--workgroup-count={R},{F // 4},1", "--output-max-element-count=100000000",
            f"--kernel-input-value=i32={F}", f"--kernel-input-value=i32={R}"]
    args += [f"--kernel-input-buffer=@{p[n]}" for n in ("ids", "x", "w", "w", "s", "y")]
    r = subprocess.run(args, capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        sys.exit(f"loom-run rc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    blocks = re.split(r"binding\[(\d+)\]: hal.buffer_view\n", r.stdout)
    got = {int(blocks[i]): blocks[i + 1] for i in range(1, len(blocks), 2)}
    vals = got[5].strip().split("\n")[0].split("=", 1)[1].split()
    if "..." in vals:
        sys.exit("loom-run truncated the output")
    y = np.array([int(v) for v in vals], np.uint8).view(np.float32).reshape(R, F).astype(np.float64)
    wd = [dequant_nvfp4(w[e * 2 * F * ROW_BYTES:(e + 1) * 2 * F * ROW_BYTES], 2 * F, K) for e in range(EXPERTS)]
    xdq = (q.reshape(T, K // 32, 32) * da[:, :, None]).reshape(T, K)
    def ref(xin):
        out = np.empty((R, F))
        for s in range(R):
            e = ids[s]; h = wd[e] @ xin[s // SLOTS] * float(gscale[e])
            out[s] = situ(h[:F], h[F:])
        return out
    exact, full = ref(xdq), ref(x.astype(np.float64))
    sc = np.abs(exact).max()
    e1, e2 = np.abs(y - exact).max() / sc, np.abs(y - full).max() / sc
    print(f"g_moe_gu_nvfp4_fused_sc_q8_k2304_r4 tokens={T} slots={R}: max|d|/max|ref| vs exact-q8 oracle {e1:.2e}, "
          f"vs f64 unquantized {e2:.2e}")
    ok = e1 < 1e-5  # f32 kernel + afn logistic vs f64
    print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
