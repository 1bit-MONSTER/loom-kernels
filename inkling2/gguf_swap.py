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
# cl-nvfp4 (engine#3333): assemble a weight-equivalent GGUF arm = a source GGUF with some tensors replaced by raw files
# (type + dims from manifest lines). Byte copy only (stdlib, 4 MiB chunks, small RAM): KV section verbatim, tensor table
# rewritten, data re-laid out at the source alignment.
# usage: gguf_swap.py <src.gguf> <out.gguf> <eqv dir> <manifest>...
import json, os, struct, sys
src, out, eqv = sys.argv[1:4]
rep = {}
for mf in sys.argv[4:]:
    for line in open(mf):
        if line.strip(): d = json.loads(line); rep[d["name"]] = d
f = open(src, "rb"); hdr = f.read(64 << 20); o = 4
def r(fmt):
    global o; v = struct.unpack_from(fmt, hdr, o); o += struct.calcsize(fmt); return v[0]
def st():
    global o; n = r("<Q"); v = hdr[o:o + n]; o += n; return v
SZ = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
ver = r("<I"); nt = r("<Q"); nkv = r("<Q"); kv0 = o; align = 32
def val(t):
    global o
    if t == 8: return st()
    if t == 9:
        at = r("<I"); n = r("<Q")
        if at == 8:
            for _ in range(n): st()
        else: o += SZ[at] * n
        return None
    return r({0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}[t])
for _ in range(nkv):
    k = st(); t = r("<I"); v = val(t)
    if k == b"general.alignment": align = v
kv = hdr[kv0:o]
ts = []
for _ in range(nt):
    n = st(); nd = r("<I"); dims = [r("<Q") for _ in range(nd)]; t = r("<I"); off = r("<Q"); ts.append([n.decode(), dims, t, off])
base = (o + align - 1) // align * align
fsize = os.path.getsize(src)
offs = sorted(t[3] for t in ts) + [fsize - base]
nxt = {a: b for a, b in zip(offs, offs[1:])}
plan, used = [], set()
for n, dims, t, off in ts:
    if n in rep:
        d = rep[n]; p = os.path.join(eqv, n + ".bin"); size = os.path.getsize(p)
        el = 1
        for x in d["dims"]: el *= x
        assert size == el * {30: 2, 1: 2, 0: 4}[d["type_id"]], (n, size)
        plan.append((n, d["dims"], d["type_id"], ("file", p, size))); used.add(n)
    else:
        plan.append((n, dims, t, ("src", base + off, nxt[off] - off)))
assert used == set(rep), set(rep) - used
infos, cur = b"", 0
def gstr(b): return struct.pack("<Q", len(b)) + b
offsets = []
for n, dims, t, (kind, a, size) in plan:
    infos += gstr(n.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", x) for x in dims) + struct.pack("<I", t) + struct.pack("<Q", cur)
    offsets.append(cur); cur += (size + align - 1) // align * align
head = b"GGUF" + struct.pack("<IQQ", ver, nt, nkv) + kv + infos
head += b"\0" * ((-len(head)) % align)
w = open(out + ".part", "wb"); w.write(head)
for (n, dims, t, (kind, a, size)) in plan:
    srcf = open(a, "rb") if kind == "file" else f
    if kind == "src": srcf.seek(a)
    left = size
    while left:
        c = srcf.read(min(left, 4 << 20)); assert c, n; w.write(c); left -= len(c)
    w.write(b"\0" * ((-size) % align))
    if kind == "file": srcf.close()
w.close(); os.rename(out + ".part", out)
print("wrote", out, os.path.getsize(out), "bytes;", len(rep), "tensors replaced of", nt)
