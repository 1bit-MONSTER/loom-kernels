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
"""cl-nvfp4 (engine#3333): device-free self-test of inkling2/ (no GPU, no network, numpy only).
  1. conv_nvfp4_attn.quant_rows: packed ggml block_nvfp4 rows decode (ggml convention) to exactly the quantizer's values,
     on random rows incl. an all-zero group and an outlier; relative L2 error in the expected NVFP4 range.
  2. E4M3 (MXFP8 payload) and UE4M3 (NVFP4 scale) decoders against hand-checked values.
  3. The inlined UE4M3 decode the prefill GEMMs use (gen_nvfp4_gemm.py) equals the reference decode for all 127 codes.
  4. With CARD=<pinned loom-fun card dir> (a8354e77): every generator runs on its llm.loom and its own assertions hold
     (skipped, not passed, without it).
Exit 0 = pass, 1 = fail, 77 = only the CARD part could not run (still prints the rest)."""
import os, re, struct, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG); sys.path.insert(0, HERE)
fails = []
def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"  {detail}")); ok or fails.append(name)

# 1. quantizer round trip
from conv_nvfp4_attn import quant_rows  # noqa: E402
from test_nvfp4_dn import dequant_nvfp4  # noqa: E402
rng = np.random.default_rng(1)
w = rng.standard_normal((32, 256)) * 0.03; w[2, :16] = 0; w[7, 5] = 0.9
g = np.abs(w).max() / (6 * 448)
blk, val = quant_rows(w, g)
dq = dequant_nvfp4(blk.astype(np.uint8).reshape(-1), 32, 256) * g
check("quant_rows: packed blocks decode to the quantizer's own values", np.abs(dq - val).max() <= 1e-15 * np.abs(val).max(),
      f"max |d| {np.abs(dq - val).max()}")
check("quant_rows: an all-zero 16-group stays zero", not val[2, :16].any())
rel = np.linalg.norm(val - w) / np.linalg.norm(w)
check("quant_rows: NVFP4 rel L2 error in the expected range (0.05-0.12)", 0.05 < rel < 0.12, f"{rel:.3f}")

# 2. decoders
from test_mxfp8_dn import e4m3  # noqa: E402
from test_nvfp4_dn import ue4m3_half  # noqa: E402
cases = {0x00: 0.0, 0x38: 1.0, 0x40: 2.0, 0xB8: -1.0, 0x7E: 448.0, 0x01: 2.0 ** -9, 0x08: 2.0 ** -6}
got = {k: float(e4m3(np.array([k]))[0]) for k in cases}
check("E4M3 decode: 0, 1, 2, -1, 448, min subnormal, min normal", got == cases, str(got))
check("UE4M3 decode (x0.5, ggml): 0x38 -> 0.5, 0x7F -> 0", float(ue4m3_half(np.array([0x38]))[0]) == 0.5 and
      float(ue4m3_half(np.array([0x7F]))[0]) == 0.0)

# 3. the GEMMs' inlined UE4M3 (bit trick: x<8 -> x*2^-10, else bits((x+952)<<20); 0x7F -> 0) == the reference
def inlined(x):
    xm = x & 127
    if x == 127: return 0.0
    if xm < 8: return xm * 0.0009765625
    return struct.unpack("<f", struct.pack("<I", (xm + 952) << 20))[0]
ref = ue4m3_half(np.arange(128))
check("inlined UE4M3 decode == reference for all 128 codes", all(inlined(x) == ref[x] for x in range(128)))

# 4. generators on the pinned card (optional)
card = os.environ.get("CARD")
skipped = False
if not card:
    print("skip generators on the card: set CARD=<loom-fun/unsloth-Inkling-2-Mini-loom@a8354e77 dir>"); skipped = True
else:
    llm = os.path.join(card, "program", "llm.loom")
    with tempfile.TemporaryDirectory() as td:
        runs = [
            ["gen_nvfp4_dense.py", llm, f"{td}/d.body", "g_mv_q8_0_k2304_q8_r1", "g_mv_q8_0_k2304_pair_t8_q8",
             "g_pmv_q8_0_k2304_t4_q8_r1_m5", "g_mv_q8_0_k3072_t16_q8", "g_head_mv_q8"],
            ["gen_nvfp4_gemm.py", llm, f"{td}/g.body", "g_gemm_q8_0_store", "g_gemm_q8_0_store_m128", "g_gemm_q8_0_store_m256"],
        ]
        for r in runs:
            p = subprocess.run([sys.executable, os.path.join(PKG, r[0])] + r[1:], capture_output=True, text=True)
            check(f"{r[0]} on the card (its own assertions)", p.returncode == 0, p.stderr[-300:])
        g_body = open(f"{td}/g.body").read() if os.path.exists(f"{td}/g.body") else ""
        check("gen_nvfp4_gemm: no generic-helper call left in target-qualified kernels", "func.call @g_ue4m3_to_f32" not in g_body)
if fails:
    print(f"selftest: {len(fails)} FAILED"); sys.exit(1)
print("selftest: all passed" + (" (generators skipped: no CARD)" if skipped else "")); sys.exit(77 if skipped else 0)
