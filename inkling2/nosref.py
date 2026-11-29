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
# cl-nvfp4: drop the command-level %sref_* constants + their launch argument from the MXFP8 prefill launches (the kernels
# now carry sref = 118 themselves; command-level constants broke registration next to target-qualified kernels).
import re, sys
p = sys.argv[1]; s = open(p).read()
s, n1 = re.subn(r"(?m)^  %sref_(?:gu|dn)_\d+ = scalar\.constant \d+ : i32\n", "", s)
def fix(m):
    line = m.group(0)
    line = re.sub(r", %sref_(?:gu|dn)_\d+", "", line, count=1)
    return line.replace("](index, index, index, index, i32, ", "](index, index, index, index, ", 1)
s, n2 = re.subn(r"(?m)^ *kernel\.launch @g_moe_g(?:gu|dn)_mxfp8_\w+\[[^\n]*$", fix, s)
assert "%sref_" not in s, "sref left"
open(p, "w").write(s); print("constants", n1, "launches", n2)
