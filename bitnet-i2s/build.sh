#!/usr/bin/env bash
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
set -eu
cd "$(dirname "$0")"
python3 generate.py
python3 unroll.py 2560 10
python3 unroll.py 6912 9
python3 auxiliary.py
for s in 2560x2560 2560x3840 2560x640 2560x6912 6912x2560; do
    loom-compile k${s%x*}.loom --target=amdgpu:gfx1151 --config=cols=${s%x*} --config=rows=${s#*x} --format=amdgpu-hsaco --output="$s.hsaco"
done
loom-compile aux.loom --target=amdgpu:gfx1151 --format=amdgpu-hsaco --output=aux.hsaco
