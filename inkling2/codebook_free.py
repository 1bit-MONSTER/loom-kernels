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
"""cl-nvfp4 (engine#3333): rewrite gen_nvfp4_gemm.py output so each E2M1 code decodes by compare/select instead of a
16-entry codebook (vector.from_elements + vector.table.lookup) - the form card B ships (nvfp4_gemm "v3").
Doubled E2M1 magnitude of m = code & 7: m for m < 5, 2m - 4 for 5 <= m < 7, 12 for m = 7; negated when code >= 8.
usage: codebook_free.py <in.body> <out.body>"""
import re, sys

SPL = "".join(f"  %nv_v{v} = vector.splati {v} : vector<8xi8>\n" for v in (7, 8, 5, 4, 12, 1, 0))


def lk(m):
    i, dst, src = m.group(1), m.group(2), m.group(3)
    t = "vector<8xi8>"; b = f"{t} -> vector<8xi1>"
    return (f"{i}%{dst}_m = vector.andi %{src}, %nv_v7 : {t}\n"
            f"{i}%{dst}_2m = vector.shli %{dst}_m, %nv_v1 : {t}\n"
            f"{i}%{dst}_2m4 = vector.subi %{dst}_2m, %nv_v4 : {t}\n"
            f"{i}%{dst}_ge5 = vector.cmpi sge, %{dst}_m, %nv_v5 : {b}\n"
            f"{i}%{dst}_b0 = vector.select %{dst}_ge5, %{dst}_2m4, %{dst}_m : {t}\n"
            f"{i}%{dst}_is7 = vector.cmpi eq, %{dst}_m, %nv_v7 : {b}\n"
            f"{i}%{dst}_b1 = vector.select %{dst}_is7, %nv_v12, %{dst}_b0 : {t}\n"
            f"{i}%{dst}_neg = vector.subi %nv_v0, %{dst}_b1 : {t}\n"
            f"{i}%{dst}_sg = vector.cmpi sge, %{src}, %nv_v8 : {b}\n"
            f"{i}%{dst} = vector.select %{dst}_sg, %{dst}_neg, %{dst}_b1 : {t}\n")


s = open(sys.argv[1]).read()
s = re.sub(r"  %nv_k\w+ = scalar\.constant -?\d+ : i8\n", "", s)
s, n = re.subn(r"  %nv_cb = vector\.from_elements[^\n]*\n", SPL, s)
s, k = re.subn(r"(?m)^( +)%(\w+) = vector\.table\.lookup %nv_cb\[%(\w+)\] : vector<16xi8>, vector<8xi8> -> vector<8xi8>\n", lk, s)
assert n and k and "table.lookup" not in s and "%nv_cb" not in s, (n, k)
open(sys.argv[2], "w").write(s); print("codebooks", n, "lookups", k)
