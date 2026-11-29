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
# cl-nvfp4: stream raw bytes of one safetensors tensor (rows lo..hi) to stdout; stdlib only, tiny RAM (1 MiB chunks).
# usage: st_slice.py <file> <tensor> <row_lo> <row_hi>      (or: st_slice.py <file> --shape <tensor>)
import json, struct, sys
f = open(sys.argv[1], "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n
t = h[sys.argv[2] if sys.argv[2] != "--shape" else sys.argv[3]]
if sys.argv[2] == "--shape": print(json.dumps(t)); sys.exit()
a, b = t["data_offsets"]; rows = t["shape"][0]; rb = (b - a) // rows
lo, hi = int(sys.argv[3]), min(int(sys.argv[4]), rows)
f.seek(base + a + lo * rb); left = (hi - lo) * rb; out = sys.stdout.buffer
while left > 0:
    c = f.read(min(left, 1 << 20)); out.write(c); left -= len(c)
