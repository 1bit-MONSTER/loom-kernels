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
"""cl-nvfp4 (engine#3333) arm A: the loom-fun Inkling-2-Mini card (a8354e77) with layers 20-23's routed experts read
as PUBLISHED MXFP8 from thinkingmachines/Inkling-2-Mini @ b85c3cfa (model-00001-of-00001.safetensors, sha256
65e60f51...) through a new parameter scope "published" (launch binding 1 of llm_advance / llm_verify), on the MXFP8
kernels in mx/mxfp8_moe.loom (decode) and mx/mxfp8_prefill4.loom (prefill). Everything else is the card unchanged.
usage: splice_armA.py <card dir> <out dir>"""
import json, os, re, shutil, sys

src, out = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
shutil.copytree(src, out, ignore=shutil.ignore_patterns(".git", "parameter"))
SREF = {20: (117, 118), 21: (117, 118), 22: (118, 118), 23: (118, 118)}  # max UE8M0 of w13 / w2 at b85c3cfa
STEP = {44: 20, 45: 21, 46: 22, 47: 23}
GU, GUS, DN, DNS = 679477248, 21233664, 339738624, 10616832

def kernels(path):
    t = open(path).read()
    t = re.sub(r"(?m)^(target\.decl|amdgpu\.target)[^\n]*\n", "", t)
    return t

p = os.path.join(out, "program", "llm.loom")
llm = open(p).read()
n = {"def": 0, "ggu": 0, "ggu64": 0, "gdn": 0, "gdn64": 0, "gu": 0, "dn": 0}
for step, L in STEP.items():
    gs, ds = SREF[L]
    od = (f'  %m_gu_{step} = command.parameter %weights, "blk.{L}.ffn_gate_up_exps.weight" : view<721944576xi8>\n'
          f'  %m_dn_{step} = command.parameter %weights, "blk.{L}.ffn_down_exps.weight" : view<360972288xi8>\n')
    P = f"model.llm.layers.{L}.mlp.experts"
    nd = (f'  %m_gu_{step} = command.parameter %weights, "{P}.w13_weight" : view<{GU}xi8>\n'
          f'  %m_gus_{step} = command.parameter %weights, "{P}.w13_weight_scale" : view<{GUS}xi8>\n'
          f'  %m_dn_{step} = command.parameter %weights, "{P}.w2_weight" : view<{DN}xi8>\n'
          f'  %m_dns_{step} = command.parameter %weights, "{P}.w2_weight_scale" : view<{DNS}xi8>\n'
          f'  %sref_gu_{step} = scalar.constant {gs} : i32\n  %sref_dn_{step} = scalar.constant {ds} : i32\n')
    c = llm.count(od); assert c == 2, (step, c); llm = llm.replace(od, nd); n["def"] += c
    vg, vd = f"view<{GU}xi8>", f"view<{DN}xi8>"
    sg, sd = f"view<{GUS}xi8>", f"view<{DNS}xi8>"
    reps = [
        ("ggu", rf"@g_moe_ggu_q8_0_fused_f16o_k2304\[(?P<g>[^\]]*)\]\(%max_rows, %nH, %nFE, %t, %tile_info, %rowmap, %h16, %s_h, %m_gu_{step}, %m_gu_{step}, %act16, %s_rows\) : \[index, index\]\(index, index, index, index, buffer, buffer, buffer, buffer, view<721944576xi8>, view<721944576xi8>, buffer, buffer\)",
         rf"@g_moe_ggu_mxfp8_fused_f16o_k2304[\g<g>](%max_rows, %nH, %nFE, %t, %sref_gu_{step}, %tile_info, %rowmap, %h16, %s_h, %m_gu_{step}, %m_gu_{step}, %m_gus_{step}, %act16, %s_rows) : [index, index](index, index, index, index, i32, buffer, buffer, buffer, buffer, {vg}, {vg}, {sg}, buffer, buffer)"),
        ("ggu64", rf"@g_moe_ggu_q8_0_fused_f16o_k2304_s64\[(?P<g>[^\]]*)\]\(%max_rows, %nH, %nFE, %t, %tile_info64, %split_meta, %rowmap, %h16, %s_h, %m_gu_{step}, %m_gu_{step}, %act16, %s_rows\) : \[index, index\]\(index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<721944576xi8>, view<721944576xi8>, buffer, buffer\)",
         rf"@g_moe_ggu_mxfp8_fused_f16o_k2304_s64[\g<g>](%max_rows, %nH, %nFE, %t, %sref_gu_{step}, %tile_info64, %split_meta, %rowmap, %h16, %s_h, %m_gu_{step}, %m_gu_{step}, %m_gus_{step}, %act16, %s_rows) : [index, index](index, index, index, index, i32, buffer, buffer, buffer, buffer, buffer, {vg}, {vg}, {sg}, buffer, buffer)"),
        ("gdn", rf"@g_moe_gdn_q8_0_f16o_k1152\[(?P<g>[^\]]*)\]\(%max_rows, %nFE, %nH, %max_rows, %tile_info, %rowmap, %act16, %s_rows, %m_dn_{step}, %ys_sorted\) : \[index, index\]\(index, index, index, index, buffer, buffer, buffer, buffer, view<360972288xi8>, buffer\)",
         rf"@g_moe_gdn_mxfp8_f16o_k1152[\g<g>](%max_rows, %nFE, %nH, %max_rows, %sref_dn_{step}, %tile_info, %rowmap, %act16, %s_rows, %m_dn_{step}, %m_dns_{step}, %ys_sorted) : [index, index](index, index, index, index, i32, buffer, buffer, buffer, buffer, {vd}, {sd}, buffer)"),
        ("gdn64", rf"@g_moe_gdn_q8_0_f16o_k1152_s64\[(?P<g>[^\]]*)\]\(%max_rows, %nFE, %nH, %max_rows, %tile_info64, %split_meta, %rowmap, %act16, %s_rows, %m_dn_{step}, %ys_sorted\) : \[index, index\]\(index, index, index, index, buffer, buffer, buffer, buffer, buffer, view<360972288xi8>, buffer\)",
         rf"@g_moe_gdn_mxfp8_f16o_k1152_s64[\g<g>](%max_rows, %nFE, %nH, %max_rows, %sref_dn_{step}, %tile_info64, %split_meta, %rowmap, %act16, %s_rows, %m_dn_{step}, %m_dns_{step}, %ys_sorted) : [index, index](index, index, index, index, i32, buffer, buffer, buffer, buffer, buffer, {vd}, {sd}, buffer)"),
        ("gu", rf"@g_moe_gu_q8_0_fused_q8_k2304_r4\[(?P<g>[^\]]*)\]\(%nFE, %ta, %ids, %h16q, %m_gu_{step}, %m_gu_{step}, %act\) : \[index, index\]\(index, index, buffer, buffer, view<721944576xi8>, view<721944576xi8>, buffer\)",
         rf"@g_moe_gu_mxfp8_fused_q8_k2304_r4[\g<g>](%nFE, %ta, %ids, %h16q, %m_gu_{step}, %m_gus_{step}, %act) : [index, index](index, index, buffer, buffer, {vg}, {sg}, buffer)"),
        ("dn", rf"@g_moe_dn_q8_0_q8_k1152_r4\[(?P<g>[^\]]*)\]\(%nH, %ta, %ids, %actq, %m_dn_{step}, %ys\) : \[index, index\]\(index, index, buffer, buffer, view<360972288xi8>, buffer\)",
         rf"@g_moe_dn_mxfp8_q8_k1152_r4[\g<g>](%nH, %ta, %ids, %actq, %m_dn_{step}, %m_dns_{step}, %ys) : [index, index](index, index, buffer, buffer, {vd}, {sd}, buffer)"),
    ]
    for key, pat, rep in reps:
        llm, c = re.subn(pat, rep, llm); assert c == 2, (step, key, c); n[key] += c
assert not re.search(r"%m_(gu|dn)_4[4-7]\b[^\n]*view<(721944576|360972288)xi8>", llm), "a Q8_0 use of blk.20-23 experts is left"
# kernels must precede the command defs (a dynamic encoding layout after them fails ENCODING/004)
# decode kernels (no encodings) before the commands; the PREFILL GEMMs (plain kernel.def with dynamic encoding layouts)
# beside the card's own routed GEMMs, i.e. before every target-qualified kernel: a plain encoding kernel AFTER a
# target-qualified one fails registration ("source value %N has no target remap") once a command references it.
dec = "\n// ---- cl-nvfp4: native MXFP8 routed decode (engine#3333) ----\n" + kernels(os.environ.get("MOE_LOOM", os.path.join(HERE, "mxfp8_moe_v2.loom")))
pre = "// ---- cl-nvfp4: native MXFP8 routed prefill GEMMs (engine#3333) ----\n" + kernels(os.environ.get("PREFILL_LOOM", os.path.join(HERE, "mxfp8_prefill5.loom"))) + "\n"
i = llm.index("\ncommand.def ")
llm = llm[:i] + "\n" + dec + llm[i:]
j = llm.index('kernel.def export("g_moe_gdn_q8_0_f16o_k1152")')
llm = llm[:j] + pre + llm[j:]
open(p, "w").write(llm)

mp = os.path.join(out, "model.json")
m = json.load(open(mp))
m["model"]["name"] = "Inkling-2-Mini (Loom port, GGUF + published MXFP8 experts L20-23; cl-nvfp4 arm A)"
m["variants"]["gguf"]["services"]["chat"]["parameters"]["model"]["files"].append({
    "path": "parameter/model-00001-of-00001.safetensors", "format": "safetensors",
    "origin": "@published/model-00001-of-00001.safetensors"})
m["origins"]["published"] = {"kind": "hf", "repository": "thinkingmachines/Inkling-2-Mini",
                             "revision": "b85c3cfa615fc413cc9af3379f491b963f3b586a"}
json.dump(m, open(mp, "w"), indent=1)
print("ok", n)
