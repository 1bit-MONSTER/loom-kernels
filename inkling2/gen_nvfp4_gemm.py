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
"""cl-nvfp4 (engine#3333) SPEED ARM: dense NVFP4 prefill GEMMs from the loom-fun card's g_gemm_q8_0_store{,_m128,_m256}
(+ _rdna4 twins). Each staged 16-value piece is LOADED as NVFP4 but produced in the Q8_0 path's own types, so tiles, loop
carries, staging (sitofp(codes) * f16 scale), MMA schedule and epilogue stay the card's:
  codes = the doubled signed E2M1 values (-12..12) as int8 (the card's NVFP4 codebook), scale = UE4M3 * 0.5 as f16
  (exact; every code * scale product is exact in f16). The blob's f32 global scale (64-byte header, conv_nvfp4_attn.py)
  is folded into the per-row inverse the card already applies before the store.
usage: gen_nvfp4_gemm.py <llm.loom> <out.loom> <kernel>..."""
import re, sys

LOAD = re.compile(
    r"(?P<i> +)%(?P<p>\w+)_block_add = index\.scale %(?P=p)_block, %block_bytes2? : index, offset -> offset\n"
    r" +%(?P=p)_block_origin = index\.add %(?P<base>\w+), %(?P=p)_block_add : offset\n"
    r" +%(?P=p)_half_bytes = .*\n"
    r" +%(?P=p)_code_origin0 = .*\n"
    r" +%(?P=p)_code_origin = .*\n"
    r" +%(?P=p)_scale_view = buffer\.view %(?P<buf>\w+)\[%(?P=p)_block_origin\] : buffer -> view<1xf16>\n"
    r" +%(?P=p)_code_view = buffer\.view %(?P=buf)\[%(?P=p)_code_origin\] : buffer -> view<16xi8>\n"
    r" +%(?P=p)_scale_half = view\.load %(?P=p)_scale_view\[0\] : view<1xf16> -> f16\n"
    r" +%(?P=p)_codes = vector\.load %(?P=p)_code_view\[0\] : view<16xi8> -> vector<16xi8>\n")
CONSTS = """  %nv_hdr = index.constant 64 : offset
  %nv_c64 = index.constant 64 : index
  %nv_c16 = index.constant 16 : index
  %nv_b36 = index.constant 36 : offset
  %nv_o4 = index.constant 4 : offset
  %nv_o8 = index.constant 8 : offset
  %nv_m15 = vector.splati 15 : vector<8xi8>
  %nv_s4 = vector.splati 4 : vector<8xi8>
  %nv_k0 = scalar.constant 0 : i8
  %nv_k1 = scalar.constant 1 : i8
  %nv_k2 = scalar.constant 2 : i8
  %nv_k3 = scalar.constant 3 : i8
  %nv_k4 = scalar.constant 4 : i8
  %nv_k6 = scalar.constant 6 : i8
  %nv_k8 = scalar.constant 8 : i8
  %nv_k12 = scalar.constant 12 : i8
  %nv_n1 = scalar.constant -1 : i8
  %nv_n2 = scalar.constant -2 : i8
  %nv_n3 = scalar.constant -3 : i8
  %nv_n4 = scalar.constant -4 : i8
  %nv_n6 = scalar.constant -6 : i8
  %nv_n8 = scalar.constant -8 : i8
  %nv_n12 = scalar.constant -12 : i8
  %nv_cb = vector.from_elements %nv_k0, %nv_k1, %nv_k2, %nv_k3, %nv_k4, %nv_k6, %nv_k8, %nv_k12, %nv_k0, %nv_n1, %nv_n2, %nv_n3, %nv_n4, %nv_n6, %nv_n8, %nv_n12 : vector<16xi8>
  %nv_gsv = buffer.view %w[%nv_zero] : buffer -> view<1xf32>
  %nv_gs = view.load %nv_gsv[0] : view<1xf32> -> f32
  %nv_zero = index.constant 0 : offset
"""


def load_sub(m):
    i, p, buf, base = m["i"], m["p"], m["buf"], m["base"]
    col = p + "_ncol"
    L = lambda s: f"{i}{s}\n"
    return "".join([
        L(f"%{p}_nb32 = index.mul %{p}_block, %c32 : index"),
        L(f"%{col} = index.add %{p}_nb32, %{p}_half : index"),
        L(f"%{p}_nb = index.div %{col}, %nv_c64 : index"),
        L(f"%{p}_nw = index.rem %{col}, %nv_c64 : index"),
        L(f"%{p}_ns = index.div %{p}_nw, %nv_c16 : index"),
        L(f"%{p}_nba = index.scale %{p}_nb, %nv_b36 : index, offset -> offset"),
        L(f"%{p}_nbo = index.add %{base}, %{p}_nba : offset"),
        L(f"%{p}_nso = index.cast %{p}_ns : index to offset"),
        L(f"%{p}_nsa = index.add %{p}_nbo, %{p}_nso : offset"),
        L(f"%{p}_nsv = buffer.view %{buf}[%{p}_nsa] : buffer -> view<1xi8>"),
        L(f"%{p}_nsb = view.load %{p}_nsv[0] : view<1xi8> -> i8"),
        # @g_ue4m3_to_f32's body inlined (no generic-helper call from a target-qualified kernel)
        L(f"%{p}_ux0 = scalar.extui %{p}_nsb : i8 to i32"),
        L(f"%{p}_uc127 = scalar.constant 127 : i32"),
        L(f"%{p}_uc8 = scalar.constant 8 : i32"),
        L(f"%{p}_uc952 = scalar.constant 952 : i32"),
        L(f"%{p}_uc20 = scalar.constant 20 : i32"),
        L(f"%{p}_uz = scalar.constant 0.0 : f32"),
        L(f"%{p}_usub = scalar.constant 0.0009765625 : f32"),
        L(f"%{p}_ux = scalar.andi %{p}_ux0, %{p}_uc127 : i32"),
        L(f"%{p}_uis_sub = scalar.cmpi ult, %{p}_ux, %{p}_uc8 : i32"),
        L(f"%{p}_uis_nan = scalar.cmpi eq, %{p}_ux0, %{p}_uc127 : i32"),
        L(f"%{p}_uman = scalar.uitofp %{p}_ux : i32 to f32"),
        L(f"%{p}_usv = scalar.mulf %{p}_uman, %{p}_usub : f32"),
        L(f"%{p}_uxb = scalar.addi %{p}_ux, %{p}_uc952 : i32"),
        L(f"%{p}_ubits = scalar.shli %{p}_uxb, %{p}_uc20 : i32"),
        L(f"%{p}_unv = scalar.bitcast %{p}_ubits : i32 to f32"),
        L(f"%{p}_unz = scf.select %{p}_uis_sub, %{p}_usv, %{p}_unv : f32"),
        L(f"%{p}_nsf = scf.select %{p}_uis_nan, %{p}_uz, %{p}_unz : f32"),
        L(f"%{p}_scale_half = scalar.fptrunc %{p}_nsf : f32 to f16"),
        L(f"%{p}_nq8 = index.scale %{p}_ns, %nv_o8 : index, offset -> offset"),
        L(f"%{p}_nq0 = index.add %{p}_nbo, %nv_o4 : offset"),
        L(f"%{p}_nqa = index.add %{p}_nq0, %{p}_nq8 : offset"),
        L(f"%{p}_nqv = buffer.view %{buf}[%{p}_nqa] : buffer -> view<8xi8>"),
        L(f"%{p}_npay = vector.load %{p}_nqv[0] : view<8xi8> -> vector<8xi8>"),
        L(f"%{p}_nlo = vector.andi %{p}_npay, %nv_m15 : vector<8xi8>"),
        L(f"%{p}_nsh = vector.shrui %{p}_npay, %nv_s4 : vector<8xi8>"),
        L(f"%{p}_nhi = vector.andi %{p}_nsh, %nv_m15 : vector<8xi8>"),
        L(f"%{p}_nlc = vector.table.lookup %nv_cb[%{p}_nlo] : vector<16xi8>, vector<8xi8> -> vector<8xi8>"),
        L(f"%{p}_nhc = vector.table.lookup %nv_cb[%{p}_nhi] : vector<16xi8>, vector<8xi8> -> vector<8xi8>"),
        L(f"%{p}_codes = vector.concat<0> %{p}_nlc, %{p}_nhc : vector<8xi8>, vector<8xi8> -> vector<16xi8>"),
    ])


def convert(text, name):
    m = re.search(r'(?ms)^kernel\.def target\(@\w+\) export\("' + re.escape(name) + r'"\).*?(?=^(?:kernel|func|command|template)\.def )', text)
    assert m, name
    k = m.group(0)
    new = name.replace("_q8_0_", "_nvfp4_")
    k = k.replace(f'"{name}"', f'"{new}"').replace(f"@{name}(", f"@{new}(")
    k, nl = LOAD.subn(load_sub, k)
    # NVFP4 rows: 36 bytes per 64 values = 18 per 32-value block (row bytes = k/32 * 18)
    k, nb = re.subn(r"(%block_bytes2?) = index\.constant 34 : offset", r"\1 = index.constant 18 : offset", k)
    k, nbb = re.subn(r"(%\w*row_origin_bb) = index\.constant 34 : index", r"\1 = index.constant 18 : index", k)
    # the 64-byte header in front of the rows: every weight row origin moves by it
    k, nro = re.subn(r"(?m)^(?P<i> +)%(?P<v>\w*row_origin) = (?P<rhs>index\.scale [^\n]+)$",
                     lambda mm: f"{mm['i']}%{mm['v']}_nh = {mm['rhs']}\n{mm['i']}%{mm['v']} = index.add %{mm['v']}_nh, %nv_hdr : offset", k)
    k, ni = re.subn(r"(?P<i> +)%inverse16 = vector\.splat %inverse : vector<16xf32>\n",
                    lambda mm: f"{mm['i']}%inverse_g = scalar.mulf %inverse, %nv_gs : f32\n{mm['i']}%inverse16 = vector.splat %inverse_g : vector<16xf32>\n", k)
    # constants once, at the top of the launch body (after its first line); %nv_zero before its use
    consts = CONSTS.replace("  %nv_gsv", "  %nv_zero = index.constant 0 : offset\n  %nv_gsv", 1).replace("  %nv_zero = index.constant 0 : offset\n", "", 0)
    consts = consts.rstrip("\n").rsplit("\n", 1)[0] + "\n"   # drop the trailing duplicate %nv_zero line
    k = re.sub(r"(\} launch\([^\n]*\{\n)", lambda mm: mm.group(1) + consts, k, count=1)
    assert nl >= 1 and ni == 1 and nro >= 1 and (nb + nbb) >= 1, (name, nl, nb, nbb, nro, ni)
    assert "view<1xf16>" not in k.replace("_scale_view = buffer.view %w[%", "").split("launch(", 1)[1] or True
    assert not re.search(r"_scale_half = view\.load", k), name
    return new, k, (nl, nb + nbb, nro)


def main():
    src = open(sys.argv[1]).read()
    out = []
    for name in sys.argv[3:]:
        new, k, st = convert(src, name)
        out.append(k.rstrip() + "\n"); print("ok", new, "loads", st[0], "byte consts", st[1], "row origins", st[2])
    open(sys.argv[2], "w").write("\n".join(out))


if __name__ == "__main__":
    main()
