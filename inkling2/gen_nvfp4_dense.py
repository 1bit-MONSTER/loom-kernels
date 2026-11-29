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
"""cl-nvfp4 (engine#3333) SPEED ARM: derive dense NVFP4 decode matvecs from the loom-fun Inkling-2-Mini card's Q8_0 ones
(programs by loom-fun - Jeremy Fowers, Daniel Holanda - MIT). Same launch signature, tiling, reductions and q8_1 activations; only the weight source changes:
  - weight = conv_nvfp4_attn.py blob: 64-byte header (f32 global scale first) + ggml block_nvfp4 rows (36 B / 64 values)
  - per 32-value group: the card's own @g_nvfp4_icodes (signed E2M1 codes as int8 + the two UE4M3 half-scales), the
    global scale folded into both sub-scales; the 8-step dot4 chain restarts at its 5th step, so the 16-value halves
    are scaled separately: d = (lo * sc0 + hi * sc1) * d_x   (the card's routed NVFP4 kernels do the same).
usage: gen_nvfp4_dense.py <llm.loom> <out.loom> <kernel>..."""
import re, sys

ICODES = re.compile(
    r"(?P<i> +)%wq(?P<W>\d+), %sc(?P=W) = scf\.if (?P<cond>%\w+) -> \(vector<32xi8>, f32\) \{\n"
    r" +%v, %a = func\.call @g_q8_0_icodes\((?P<buf>%\w+), (?P<org>%\w+), %within\) : \(buffer, offset, index\) -> \(vector<32xi8>, f32\)\n"
    r" +scf\.yield %v, %a : vector<32xi8>, f32\n"
    r" +\} else \{\n"
    r" +scf\.yield %zero32i8, %zero_f : vector<32xi8>, f32\n"
    r" +\}\n")
SCALE = re.compile(
    r"(?P<i> +)%ie(?P<W>\d+)_(?P<T>\d+) = vector\.extract %ac(?P=T)_7_(?P=W)\[0\] : vector<1xi32> -> i32\n"
    r" +%df(?P=W)_(?P=T) = scalar\.sitofp %ie(?P=W)_(?P=T) : i32 to f32\n"
    r" +%wd(?P=W)_(?P=T) = scalar\.mulf %sc(?P=W), %da(?P=T) : f32\n"
    r" +%(?P<pa>pa\w*) = scalar\.mulf %wd(?P=W)_(?P=T), %df(?P=W)_(?P=T) : f32\n")
SPLIT = re.compile(r"(%ac(?P<T>\d+)_4_(?P<W>\d+) = vector\.dot4i<s8s8> %wk(?P=W)_4, %qk(?P=T)_4_(?P=W), )%ac(?P=T)_3_(?P=W)( :)")


def icodes_sub(m):
    i, W, cond, buf, org = m["i"], m["W"], m["cond"], m["buf"], m["org"]
    j = i + "  "
    return (f"{i}%wq{W}, %sc{W}, %mn{W} = scf.if {cond} -> (vector<32xi8>, f32, f32) {{\n"
            f"{j}%ho{W} = index.add {org}, %nv_hdr : offset\n"
            f"{j}%v, %a, %b = func.call @g_nvfp4_icodes({buf}, %ho{W}, %within) : (buffer, offset, index) -> (vector<32xi8>, f32, f32)\n"
            f"{j}%gsv = buffer.view {buf}[%zero] : buffer -> view<1xf32>\n"
            f"{j}%gs = view.load %gsv[0] : view<1xf32> -> f32\n"
            f"{j}%ag = scalar.mulf %a, %gs : f32\n"
            f"{j}%bg = scalar.mulf %b, %gs : f32\n"
            f"{j}scf.yield %v, %ag, %bg : vector<32xi8>, f32, f32\n"
            f"{i}}} else {{\n"
            f"{j}scf.yield %zero32i8, %zero_f, %zero_f : vector<32xi8>, f32, f32\n"
            f"{i}}}\n")


def scale_sub(m):
    i, W, T = m["i"], m["W"], m["T"]
    return (f"{i}%ie{W}_{T} = vector.extract %ac{T}_7_{W}[0] : vector<1xi32> -> i32\n"
            f"{i}%iel{W}_{T} = vector.extract %ac{T}_3_{W}[0] : vector<1xi32> -> i32\n"
            f"{i}%df{W}_{T} = scalar.sitofp %ie{W}_{T} : i32 to f32\n"
            f"{i}%dfl{W}_{T} = scalar.sitofp %iel{W}_{T} : i32 to f32\n"
            f"{i}%plo{W}_{T} = scalar.mulf %dfl{W}_{T}, %sc{W} : f32\n"
            f"{i}%pq{W}_{T} = scalar.fmaf %df{W}_{T}, %mn{W}, %plo{W}_{T} : f32\n"
            f"{i}%{m['pa']} = scalar.mulf %pq{W}_{T}, %da{T} : f32\n")


def convert(text, name):
    m = re.search(r'(?ms)^kernel\.def export\("' + re.escape(name) + r'"\).*?(?=^(?:kernel|func|command|template)\.def )', text)
    assert m, name
    k = m.group(0)
    new = name.replace("_q8_0_", "_nvfp4_") if "_q8_0_" in name else name.replace("g_head_mv", "g_head_mv_nvfp4")
    assert new != name, name
    k = k.replace(f'"{name}"', f'"{new}"').replace(f"@{name}(", f"@{new}(")
    rb = {"2448": "1296", "3264": "1728"}
    k, n1 = re.subn(r"%row_bytes = index\.constant (2448|3264) : offset", lambda mm: f"%row_bytes = index.constant {rb[mm.group(1)]} : offset", k)
    k, n2 = re.subn(r"%block_bytes = index\.constant 34 : offset", "%block_bytes = index.constant 36 : offset", k)
    k, n3 = re.subn(r"%cgpb = index\.constant 1 : index", "%cgpb = index.constant 2 : index", k)
    k, n4 = re.subn(r"(\n  %zero = index\.constant 0 : offset\n)", r"\1  %nv_hdr = index.constant 64 : offset\n", k, count=1)
    k, ni = ICODES.subn(icodes_sub, k)
    k, ns = SPLIT.subn(lambda mm: mm.group(1) + "%zero1i" + mm.group(4), k)
    k, nc = SCALE.subn(scale_sub, k)
    nd = len(re.findall(r"vector\.dot4i<s8s8>", k))
    assert (n1, n2, n3, n4) == (1, 1, 1, 1), (name, n1, n2, n3, n4)
    assert ni >= 1 and ns == nc and nd == 8 * nc, (name, ni, ns, nc, nd)
    assert "g_q8_0_icodes" not in k and "%wd" not in k.replace("%wd_", ""), name
    return new, k, (ni, nc)


def main():
    src = open(sys.argv[1]).read()
    out = []
    for name in sys.argv[3:]:
        new, k, st = convert(src, name)
        out.append(k.rstrip() + "\n"); print("ok", new, "weights", st[0], "dot chains", st[1])
    open(sys.argv[2], "w").write("\n".join(out))


if __name__ == "__main__":
    main()
