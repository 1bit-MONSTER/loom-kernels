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
# cl-nvfp4: loom-run stand-in for batching device runs into ONE box-hold ticket.
#   LRB_MODE=record: save the invocation as $LRB_DIR/<key>/{args,files} and exit 3 (test stops there).
#   LRB_MODE=replay: print $LRB_DIR/<key>/stdout, exit with the recorded rc.
# key = sha256 of the argument list (the tests are seeded, so record and replay see identical args).
set -euo pipefail
key=$(printf '%s\n' "$@" | sha256sum | cut -c1-16); d=$LRB_DIR/$key
if [ "${LRB_MODE:?}" = record ]; then
  mkdir -p "$d/in"; : > "$d/args"
  for a in "$@"; do
    if [[ "$a" == *.loom && -f "$a" ]]; then cp "$a" "$d/in/"; echo "@@IN@@/$(basename "$a")" >> "$d/args"
    elif [[ "$a" == --kernel-input-buffer=@* ]]; then f=${a#--kernel-input-buffer=@}; cp "$f" "$d/in/"; echo "--kernel-input-buffer=@@@IN@@/$(basename "$f")" >> "$d/args"
    else echo "$a" >> "$d/args"; fi
  done
  echo "recorded $key" >&2; exit 3
fi
[ -f "$d/stdout" ] || { echo "no recorded run for $key" >&2; exit 4; }
cat "$d/stdout"; cat "$d/stderr" >&2 || true; exit "$(cat "$d/rc")"
