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
import struct
def offset(path, want):
    f = open(path, "rb").read(); o = [4]
    def r(fmt):
        v = struct.unpack_from(fmt, f, o[0]); o[0] += struct.calcsize(fmt); return v[0]
    def s():
        n = r("<Q"); v = f[o[0]:o[0]+n]; o[0] += n; return v.decode("utf8", "replace")
    sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    r("<I"); nt = r("<Q"); nkv = r("<Q"); align = 32
    def val(t):
        if t == 8: return s()
        if t == 9:
            at = r("<I"); n = r("<Q")
            if at == 8: return [s() for _ in range(n)]
            o[0] += sz[at]*n; return None
        return r({0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}[t])
    for _ in range(nkv):
        k = s(); t = r("<I"); v = val(t)
        if k == "general.alignment": align = v
    ts = {}
    for _ in range(nt):
        n = s(); nd = r("<I"); [r("<Q") for _ in range(nd)]; r("<I"); ts[n] = r("<Q")
    base = (o[0] + align - 1)//align*align
    return base + ts[want]
