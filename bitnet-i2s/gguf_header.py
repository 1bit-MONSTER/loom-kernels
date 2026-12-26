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
SOURCE_SHA = "4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162"
def read_string(f):
    return f.read(struct.unpack("<Q", f.read(8))[0])


def skip_value(f, kind):
    if kind == 8:
        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
    elif kind == 9:
        inner, count = struct.unpack("<IQ", f.read(12))
        if inner == 8:
            for _ in range(count):
                skip_value(f, inner)
        else:
            f.seek(count * (1, 1, 2, 2, 4, 4, 4, 1)[inner], 1)
    else:
        f.seek((1, 1, 2, 2, 4, 4, 4, 1)[kind], 1)
