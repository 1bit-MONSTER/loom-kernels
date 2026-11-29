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
"""cl-nvfp4: write a safetensors file holding a byte-identical SUBSET of another file's tensors (stdlib, 4 MiB chunks).
Prints one JSON line per tensor with its sha256 in the SOURCE, then re-reads the OUTPUT and prints each sha256 again.
usage: st_subset.py <src.safetensors> <out.safetensors> <subset_of note> <tensor>..."""
import hashlib, json, os, struct, sys

src, out, note, names = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
f = open(src, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n
hdr, off = {"__metadata__": {"format": "pt", "subset_of": note}}, 0
for t in names:
    a, b = h[t]["data_offsets"]
    hdr[t] = {"dtype": h[t]["dtype"], "shape": h[t]["shape"], "data_offsets": [off, off + (b - a)]}
    off += b - a
hb = json.dumps(hdr, separators=(",", ":")).encode()
hb += b" " * ((-len(hb)) % 8)
w = open(out + ".part", "wb"); w.write(struct.pack("<Q", len(hb))); w.write(hb)
for t in names:
    a, b = h[t]["data_offsets"]; f.seek(base + a); left = b - a; hs = hashlib.sha256()
    while left:
        c = f.read(min(left, 4 << 20)); hs.update(c); w.write(c); left -= len(c)
    print(json.dumps({"name": t, "dtype": h[t]["dtype"], "shape": h[t]["shape"], "bytes": b - a, "sha256_source": hs.hexdigest()}), flush=True)
w.close()
os.replace(out + ".part", out)
g = open(out, "rb"); n2 = struct.unpack("<Q", g.read(8))[0]; h2 = json.loads(g.read(n2)); b2 = 8 + n2
for t in names:
    a, b = h2[t]["data_offsets"]; g.seek(b2 + a); left = b - a; hs = hashlib.sha256()
    while left:
        c = g.read(min(left, 4 << 20)); hs.update(c); left -= len(c)
    print(json.dumps({"name": t, "sha256_output": hs.hexdigest()}), flush=True)
