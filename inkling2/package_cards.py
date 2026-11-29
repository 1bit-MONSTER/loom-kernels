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
"""cl-nvfp4 (engine#3333; owner decision 23 Nov): name and lock the two Inkling-2-Mini Loom cards.
  A (DEFAULT, as published): id Inkling-2-Mini           - L20-23 experts native MXFP8
  B (OPT-IN, speed):         id Inkling-2-Mini-nvfp4attn - + attention/head NVFP4, labelled with its measured cost
The extra weights come from our two HF repos (published 23 Nov under the owner's standing HF word):
  1bit-MONSTER/Inkling-2-Mini-MXFP8-experts   - the 16 MXFP8 expert tensors, byte-identical to the checkpoint's
  1bit-MONSTER/Inkling-2-Mini-NVFP4-attention - the NVFP4 attention + head blobs (B only)
Also writes BUILD.json beside each model.json: the loom-kernels commit the card's programs were generated from
(env LK_COMMIT, default = this checkout's HEAD), the stock card it was spliced from, and the splice steps.
usage: package_cards.py <card A dir> <card B dir> <mxfp8 repo revision> <nvfp4 repo revision>"""
import json, os, subprocess, sys

A_DIR, B_DIR, MX_REV, NV_REV = sys.argv[1:5]
MX = {"path": "parameter/Inkling-2-Mini-MXFP8-experts.safetensors", "format": "safetensors",
      "origin": "@mxfp8/Inkling-2-Mini-MXFP8-experts.safetensors", "size": 4204267656,
      "sha256": "3ef844b57270b474d15377aff110778f89a69db452bf7644198250adc8688367"}
NV = {"path": "parameter/Inkling-2-Mini-nvfp4-attention.gguf", "format": "gguf",
      "origin": "@nvfp4/Inkling-2-Mini-nvfp4-attention.gguf", "size": 622844480,
      "sha256": "028ac1cbab596e412cbcddfa6a80075ef26129337efb2c6294d1f67e3a604ff7"}
ORIG = {"mxfp8": ("1bit-MONSTER/Inkling-2-Mini-MXFP8-experts", MX_REV),
        "nvfp4": ("1bit-MONSTER/Inkling-2-Mini-NVFP4-attention", NV_REV)}
COST = ("speed variant, OPT-IN: attention + output head re-quantized BF16 -> NVFP4; vs the HF reference mean KLD "
        "0.018259 (default 0.004583), top-1 95.07 % (97.99 %), PPL +1.1 %; decode +14 / +20 % at 0.7k / 5.6k ctx, "
        "prefill -3.9 % (engine#3333)")


def fix(d, mid, name, extra):
    mp = f"{d}/model.json"; m = json.load(open(mp))
    m["model"]["id"], m["model"]["name"] = mid, name
    files = m["variants"]["gguf"]["services"]["chat"]["parameters"]["model"]["files"]
    # drop earlier extra files (the full published safetensors / the local blob) and add the repo-backed ones
    files[:] = [f for f in files if f["format"] != "safetensors" and "nvfp4" not in f["path"]]
    files += [{k: f[k] for k in ("path", "format", "origin")} for f in extra]
    m["origins"].pop("published", None)
    used = {f["origin"].split("/")[0][1:] for f in extra}
    for k in used:
        m["origins"][k] = {"kind": "hf", "repository": ORIG[k][0], "revision": ORIG[k][1]}
    json.dump(m, open(mp, "w"), indent=1)
    lp = f"{d}/model.json.lock"; lk = json.load(open(lp))
    lk["origins"].pop("published", None)
    for k in used:
        lk["origins"][k] = {"requested": {"kind": "hf", "repository": ORIG[k][0], "revision": ORIG[k][1]},
                            "resolved": {"revision": ORIG[k][1]}}
    lk["files"] = [f for f in lk["files"] if not f["origin"].startswith(("@published/", "@local/", "@mxfp8/", "@nvfp4/"))]
    lk["files"] += [{"origin": f["origin"], "size": f["size"], "sha256": f["sha256"]} for f in extra]
    json.dump(lk, open(lp, "w"), indent=1)


LK = os.environ.get("LK_COMMIT") or subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse",
                                                     "HEAD"], capture_output=True, text=True).stdout.strip()


def build(d, steps):
    json.dump({"kernels": {"repository": "1bit-MONSTER/loom-kernels", "commit": LK, "dir": "inkling2/"},
               "base_card": "loom-fun/unsloth-Inkling-2-Mini-loom@a8354e77", "steps": steps}, open(f"{d}/BUILD.json", "w"), indent=1)


fix(A_DIR, "Inkling-2-Mini", "Inkling-2-Mini (Loom; routed experts as published: NVFP4 L0-19, MXFP8 L20-23)", [MX])
fix(B_DIR, "Inkling-2-Mini-nvfp4attn", "Inkling-2-Mini nvfp4attn (Loom; " + COST + ")", [MX, NV])
build(A_DIR, ["splice_armA.py (MOE_LOOM=mxfp8_moe_v2.loom, PREFILL_LOOM=gen_mxfp8_prefill.py output)", "package_cards.py"])
build(B_DIR, ["splice_armA.py", "gen_nvfp4_dense.py + gen_nvfp4_gemm.py", "splice_armB.py", "package_cards.py"])
print("ok", LK)
