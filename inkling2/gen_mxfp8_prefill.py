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
"""cl-nvfp4 (engine#3333): derive the MXFP8 routed prefill GEMMs from the loom-fun card's Q8_0 ones (programs by loom-fun - Jeremy Fowers, Daniel Holanda - MIT):
g_moe_gdn_q8_0_f16o_k1152(_s64) -> g_moe_gdn_mxfp8_f16o_k1152(_s64), g_moe_ggu_q8_0_fused_f16o_k2304(_s64) ->
g_moe_ggu_mxfp8_fused_f16o_k2304(_s64). Only the weight source changes: published E4M3 rows + UE8M0 scale rows
(second buffer %ws, launch scalar %sref); ggu reads the published INTERLEAVED w13 (gate row 2i, up row 2i+1). Each
staged 16-value piece = extf(e4m3) * 2^(s - sref) in f16 (exact while s - sref in [-14, 15]); 2^(sref - 127) is folded
into the per-row inverse, which the card applies before SITU / the store. Tiles, MMA schedule, epilogue: the card's.
usage: gen_mxfp8_prefill.py <out.loom> <kernel text>..."""
import re, sys

HELPER = '''
// 2^(s - sref) as f16 (exact for s - sref in [-24, 15]; clamped outside, where the staged value would round).
func.def inline @mx_scale_f16(%s: i8, %sref: i32) -> (f16) {
  %si = scalar.extui %s : i8 to i32
  %d = scalar.subi %si, %sref : i32
  %lo = scalar.constant -24 : i32
  %hi = scalar.constant 15 : i32
  %d1 = scalar.maxsi %d, %lo : i32
  %d2 = scalar.minsi %d1, %hi : i32
  %bias = scalar.constant 127 : i32
  %e = scalar.addi %d2, %bias : i32
  %c23 = scalar.constant 23 : i32
  %bits = scalar.shli %e, %c23 : i32
  %f = scalar.bitcast %bits : i32 to f32
  %h = scalar.fptrunc %f : f32 to f16
  func.return %h : f16
}
'''


def must(k, old, new):
    assert old in k, old
    return k.replace(old, new)


def convert(k):
    name = re.search(r'export\("(g_moe_g(?:gu|dn)_q8_0\w*)"\)', k).group(1)
    gu = "_ggu_" in name
    new = name.replace("_q8_0_", "_mxfp8_")
    k = k.replace(name, new)
    k = must(k, "%xrows_arg: index, %tile_info: buffer", "%xrows_arg: index, %sref: i32, %tile_info: buffer")
    k = must(k, "%w2: buffer, %y: buffer" if gu else "%w: buffer, %y: buffer",
             "%w2: buffer, %ws: buffer, %y: buffer" if gu else "%w: buffer, %ws: buffer, %y: buffer")
    eb, wb, sb = ("5640192", "5308416", "165888") if gu else ("2820096", "2654208", "82944")
    k = must(k, f"  %expert_bytes = index.constant {eb} : offset\n  %expert_off = index.scale %expert, %expert_bytes : index, offset -> offset\n",
             f"  %expert_bytes = index.constant {wb} : offset\n  %expert_off = index.scale %expert, %expert_bytes : index, offset -> offset\n"
             f"  %sexpert_bytes = index.constant {sb} : offset\n  %sexpert_off = index.scale %expert, %sexpert_bytes : index, offset -> offset\n")
    k = must(k, "  %row_bytes = index.scale %blocks, %block_bytes : index, offset -> offset\n",
             "  %row_bytes = index.cast %k : index to offset\n  %s_row_bytes = index.cast %blocks : index to offset\n")
    if gu:
        k = must(k, "  %w_row_origin0 = index.scale %w_out_row, %row_bytes : index, offset -> offset\n",
                 "  %c2_pub = index.constant 2 : index\n  %w_pub_row = index.mul %w_out_row, %c2_pub : index\n"
                 "  %w_row_origin0 = index.scale %w_pub_row, %row_bytes : index, offset -> offset\n")
        k = must(k, "  %up_bytes = index.constant 2820096 : offset\n  %w2_row_origin = index.add %w_row_origin, %up_bytes : offset\n",
                 "  %w2_row_origin = index.add %w_row_origin, %row_bytes : offset\n"
                 "  %s_row_origin0 = index.scale %w_pub_row, %s_row_bytes : index, offset -> offset\n"
                 "  %s_row_origin = index.add %s_row_origin0, %sexpert_off : offset\n"
                 "  %s2_row_origin = index.add %s_row_origin, %s_row_bytes : offset\n")
    else:
        k = must(k, "  %w_row_origin = index.add %w_row_origin0, %expert_off : offset\n",
                 "  %w_row_origin = index.add %w_row_origin0, %expert_off : offset\n"
                 "  %s_row_origin0 = index.scale %w_out_row, %s_row_bytes : index, offset -> offset\n"
                 "  %s_row_origin = index.add %s_row_origin0, %sexpert_off : offset\n")
    load = re.compile(
        r"(?P<i> +)%(?P<p>dq\d_\d[pn])_block = index.div %(?P<col>\w+), %c32 : index\n"
        r"(?:.*\n)(?:.*\n)"
        r" +%(?P=p)_block_origin = index.add %(?P<base>w2?_row_origin), %(?P=p)_block_add : offset\n"
        r"(?:.*\n){3}"
        r" +%(?P=p)_scale_view = buffer.view %(?P<buf>w2?)\[.*\n"
        r" +%(?P=p)_code_view = .*\n"
        r" +%(?P=p)_scale_half = .*\n")
    def load_sub(m):
        i, p, col, base, buf = m["i"], m["p"], m["col"], m["base"], m["buf"]
        sbase = "s2_row_origin" if base == "w2_row_origin" else "s_row_origin"
        return (f"{i}%{p}_block = index.div %{col}, %c32 : index\n"
                f"{i}%{p}_col_bytes = index.cast %{col} : index to offset\n"
                f"{i}%{p}_code_origin = index.add %{base}, %{p}_col_bytes : offset\n"
                f"{i}%{p}_sblock_bytes = index.cast %{p}_block : index to offset\n"
                f"{i}%{p}_scale_origin = index.add %{sbase}, %{p}_sblock_bytes : offset\n"
                f"{i}%{p}_scale_view = buffer.view %ws[%{p}_scale_origin] : buffer -> view<1xi8>\n"
                f"{i}%{p}_code_view = buffer.view %{buf}[%{p}_code_origin] : buffer -> view<16xi8>\n"
                f"{i}%{p}_sbyte = view.load %{p}_scale_view[0] : view<1xi8> -> i8\n"
                f"{i}%{p}_scale_half = func.call @mx_scale_f16(%{p}_sbyte, %sref) : (i8, i32) -> (f16)\n")
    k, nload = load.subn(load_sub, k)
    stage = re.compile(r" +%(?P<p>dq\d_\d)_block = index.div %\w+, %c32 : index\n(?:.*\n){5} +%(?P=p)_code_origin = .*\n"
                       r" +%(?P=p)_scale_view = .*\n +%(?P=p)_code_view = .*\n( +//.*\n)?")
    k, nstage = stage.subn("", k)
    deq = re.compile(r"(?P<i> +)%(?P<p>dq\d_\d)_values = vector.sitofp %(?P<c>\w+) : vector<16xi8> to vector<16xf16>\n")
    k, ndeq = deq.subn(lambda m: (f"{m['i']}%{m['p']}_f8 = vector.bitcast %{m['c']} : vector<16xi8> to vector<16xf8E4M3>\n"
                                  f"{m['i']}%{m['p']}_values = vector.extf %{m['p']}_f8 : vector<16xf8E4M3> to vector<16xf16>\n"), k)
    k, ninv = re.subn(r"(?P<i> +)%inverse16 = vector.splat %inverse : vector<16xf32>\n",
                      lambda m: (f"{m['i']}%c23_post = scalar.constant 23 : i32\n"
                                 f"{m['i']}%post_bits = scalar.shli %sref, %c23_post : i32\n"
                                 f"{m['i']}%post = scalar.bitcast %post_bits : i32 to f32\n"
                                 f"{m['i']}%inverse_post = scalar.mulf %inverse, %post : f32\n"
                                 f"{m['i']}%inverse16 = vector.splat %inverse_post : vector<16xf32>\n"), k)
    assert nload == 2 * nstage == 2 * ndeq and nload in (4, 8) and ninv == 1, (new, nload, nstage, ndeq, ninv)
    assert "_scale_half = view.load" not in k and "%up_bytes" not in k, new
    body = k.split("launch(", 1)[1]
    assert "%block_bytes, " not in body and "%block_bytes :" not in body.replace("%block_bytes = index.constant 34 : offset", ""), new
    return new, k.rstrip() + "\n"


out = []
for path in sys.argv[2:]:
    name, text = convert(open(path).read())
    out.append(text); print("ok", name)
hdr = open("mxfp8_moe.loom").read().split("// Down projection:")[0]
open(sys.argv[1], "w").write(hdr + "\n\n".join(out) + HELPER)
