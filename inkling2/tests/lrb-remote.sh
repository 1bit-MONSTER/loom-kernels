#!/bin/sh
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
# cl-nvfp4: run every recorded loom-run under $1 (on strixhalo, inside ONE box-hold gpu ticket, as root).
LR=${LOOM_RUN:-/data/dev/cl-nvfp4/hrxloom/hrx_loom-0.2.0.data/scripts/loom-run}
export IREE_HAL_AMDGPU_LIBHSA_PATH=/opt/rocm-therock/lib/libhsa-runtime64.so.1
for d in "$1"/*/; do
  [ -f "$d/args" ] || continue
  set --; while IFS= read -r a; do set -- "$@" "$(printf '%s' "$a" | sed "s#@@IN@@#${d}in#")"; done < "$d/args"
  timeout 600 "$LR" "$@" > "$d/stdout" 2> "$d/stderr"; echo $? > "$d/rc"; echo "$(basename $d) rc=$(cat $d/rc)"
done
chown -R bcloud:bcloud "$1"
