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
"""cl-nvfp4 (engine#3333) SPEED ARM B: arm A3 (loom-fun card + published MXFP8 experts L20-23) with the target model's
attention matrices (attn_q/k/v/rel/gate/output) and output head read as NVFP4 re-quantized from the published BF16
(conv_nvfp4_attn.py -> parameter/nvfp4-attn.gguf, a third file of the `model` scope, tensors `nvfp4.<name>`), on the
dense NVFP4 kernels (gen_nvfp4_dense.py / gen_nvfp4_gemm.py). Only launches inside llm_advance / llm_verify whose weight
arguments are ALL converted target tensors change; the drafter's own weights and its proposal head stay Q8_0.
usage: splice_armB.py <arm A3 card dir> <out dir> <dense.body> <head.body> <gemm.body>"""
import json, os, re, shutil, sys

src, out, dense_b, head_b, gemm_b = sys.argv[1:6]
shutil.copytree(src, out, ignore=shutil.ignore_patterns(".git", "parameter"))
KINDS = ("attn_q", "attn_k", "attn_v", "attn_rel", "attn_gate", "attn_output")
# ONLY=attention|head converts just that part (the rest stays the card's Q8_0): speed/accuracy split arms
ONLY = os.environ.get("ONLY", "")
SHAPE = {"attn_q": (3072, 2304), "attn_k": (1024, 2304), "attn_v": (1024, 2304), "attn_rel": (384, 2304),
         "attn_gate": (3072, 2304), "attn_output": (2304, 3072), "output": (201024, 2304)}
NB = {k: 64 + r * c // 64 * 36 for k, (r, c) in SHAPE.items()}
p = os.path.join(out, "program", "llm.loom")
llm = open(p).read()

def conv_cmd(body, stats):
    conv = {}   # var -> (kind, old view, new view)
    def d(m):
        var, name, kind, oldv = m.group(1), m.group(2), (m.group(3) or "output"), m.group(4)
        conv[var] = (kind, oldv, f"view<{NB[kind]}xi8>")
        stats["defs"] += 1
        return f'%{var} = command.parameter %weights, "nvfp4.{name}" : view<{NB[kind]}xi8>'
    pat = {"attention": r'(blk\.\d+\.(' + "|".join(KINDS) + r')\.weight)', "head": r'(()output\.weight)'}.get(ONLY,
           r'(blk\.\d+\.(' + "|".join(KINDS) + r')\.weight|output\.weight)')
    body = re.sub(r'%(\w+) = command\.parameter %weights, "' + pat + r'" : (view<\d+xi8>)', d, body)
    sels = {}
    def l(m):
        line = m.group(0)
        args = re.search(r"\]?\((.*?)\) : ", line)
        used = [v for v in conv if re.search(r"%" + v + r"\b", line)]
        if not used:
            return line
        weights = re.findall(r"%(\w+)", args.group(1)) if args else []
        nk = m.group(1)
        new_line = line
        for v in used:   # resize the view types of the converted weights (positional: same order in args and types)
            new_line = new_line
        # rebuild type list positionally
        head_args, tail = line.split(" : ", 1)
        arglist = re.search(r"\((.*)\)\s*$", head_args).group(1) if head_args.rstrip().endswith(")") else None
        names = [a.strip() for a in arglist.split(",")] if arglist else []
        tm = re.search(r"(\[.*?\])?\((.*)\)\s*$", tail)
        types = [t.strip() for t in tm.group(2).split(",")]
        assert len(types) == len(names), line
        types = [conv[n[1:]][2] if n[1:] in conv else t for n, t in zip(names, types)]
        if any(n[1:] in conv for n in names) and any(t.startswith("view<") and n[1:] not in conv for n, t in zip(names, types)):
            raise SystemExit(f"mixed converted/unconverted weights in: {line[:200]}")
        if nk.startswith("sel"):     # prefill template: switch to its NVFP4 twin (made below, keyed by view size)
            size = conv[used[0]][2]
            nn = f"nv{nk}_{NB_SIZE(size)}"; sels[(nk, size)] = nn
        else:
            nn = nk.replace("_q8_0_", "_nvfp4_") if "_q8_0_" in nk else nk.replace("g_head_mv", "g_head_mv_nvfp4")
            assert nn != nk, nk
        stats[nk] = stats.get(nk, 0) + 1
        new_head = head_args.replace("@" + nk, "@" + nn, 1)
        new_tail = tail[:tm.start(2)] + ", ".join(types) + tail[tm.end(2):]
        return new_head + " : " + new_tail
    body = re.sub(r"(?m)^ *(?:kernel\.launch|template\.apply<) ?@(\w+)[^\n]*$", lambda m: l(m), body)
    return body, sels

NB_SIZE = lambda v: re.search(r"\d+", v).group(0)
stats = {"defs": 0}; all_sels = {}
for cmd in ("llm_advance", "llm_verify"):
    s0 = llm.index(f"command.def public target(@device) @{cmd}()")
    s1 = llm.index("\ncommand.def ", s0 + 10)
    body, sels = conv_cmd(llm[s0:s1], stats)
    llm = llm[:s0] + body + llm[s1:]; all_sels.update(sels)
# NVFP4 twins of the prefill templates, one per (selector, weight size): same args, the weight view resized, NVFP4 kernels
tw = []
for (sel, size), nn in sorted(all_sels.items()):
    decl = re.search(r"template\.decl @" + sel + r"\((.*)\)\n", llm).group(1)
    decl2 = re.sub(r"view<\d+xi8>", size, decl)
    kern = re.search(r"kernel\.launch @(g_gemm_q8_0_store\w*)\[", llm[llm.index(f"template.def<@{sel}> target(@rdna3)"):]).group(1)
    k3 = kern.replace("_q8_0_", "_nvfp4_")
    ar = ", ".join(a.split(":")[0].strip() for a in decl2.split(", ") if a.split(":")[0].strip().startswith("%a"))
    ty = ", ".join(a.split(":", 1)[1].strip() for a in decl2.split(", ") if a.split(":")[0].strip().startswith("%a"))
    tw.append(f"template.decl @{nn}({decl2})\n")
    for tgt, kk in (("rdna3", k3), ("rdna4", k3 + "_rdna4")):
        tw.append(f"template.def<@{nn}> target(@{tgt}) @{nn}_{tgt}({decl2}) {{\n"
                  f"  kernel.launch @{kk}[%g0, %g1]({ar}) : [index, index]({ty})\n  template.return\n}}\n")
gemm = open(gemm_b).read()
j = llm.index('kernel.def target(@rdna3) export("g_gemm_q8_0_store")')
llm = llm[:j] + gemm + "\n" + llm[j:]
j = llm.index("template.decl @sel1_g_gemm_q8_0_store_m256(")
llm = llm[:j] + "".join(tw) + llm[j:]
dh = open(dense_b).read() + "\n" + open(head_b).read()
i = llm.index("\ncommand.def ")
llm = llm[:i] + "\n// ---- cl-nvfp4: dense NVFP4 attention + head kernels (speed arm B, engine#3333) ----\n" + dh + llm[i:]
open(p, "w").write(llm)
mp = os.path.join(out, "model.json"); m = json.load(open(mp))
m["model"]["name"] = "Inkling-2-Mini (Loom port; published MXFP8 L20-23 + NVFP4-requantized attention/head; cl-nvfp4 speed arm B)"
m["variants"]["gguf"]["services"]["chat"]["parameters"]["model"]["files"].append(
    {"path": "parameter/nvfp4-attn.gguf", "format": "gguf", "origin": "@local/nvfp4-attn.gguf"})
json.dump(m, open(mp, "w"), indent=1)
print("ok", stats, "template twins", len(all_sels))
