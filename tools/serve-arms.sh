#!/bin/bash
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
# cl-loom: the DEVICE half of a #3158 gate row, run INSIDE box-hold gpu (FLEET-RULES 22 Nov: the box runs device jobs only;
# the CPU arbiter and all comparison run on ryzen). Starts the fallback (18210) and loom (18211) arms, writes $O/ready,
# serves until ryzen creates $O/stop or HOLD_S passes, then kills both.
# usage: serve-arms.sh TAG GGUF CARD LOOM_MEMORY_BYTES RAM_NEED_GB HOLD_S
set -u
D=/data/dev/cl-loom; TAG=$1; M=$2; CARD=$3; MEM=$4; NEED=$5; HOLD=$6; O=$D/out/$TAG; rm -rf $O; mkdir -p $O
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
echo "ram: need ${NEED} GB (fallback mmap + loom pool), available ${avail} GB, floor 16 GB free after" | tee $O/ram.txt
if [ $((avail - NEED)) -lt 16 ]; then echo "REFUSED: would leave < 16 GB free" | tee -a $O/ram.txt; chown -R bcloud:bcloud $O; exit 4; fi
LS=$D/hrxloom/hrx_loom-0.2.0.data/scripts/loom-serve; HSA=/opt/rocm-therock/lib/libhsa-runtime64.so.1
pids=(); cleanup(){ for p in "${pids[@]}"; do kill $p 2>/dev/null; done; sleep 3; for p in "${pids[@]}"; do kill -9 $p 2>/dev/null; done; awk '/MemAvailable/{print "memavail_end_gb", int($2/1048576)}' /proc/meminfo >> $O/ram.txt; chown -R bcloud:bcloud $O 2>/dev/null; }
trap cleanup EXIT
{ /opt/1bit-package/1bit/1bit --version 2>&1 | head -1; sha256sum $M $LS; uname -r; uptime; } > $O/provenance.txt
/opt/1bit-package/1bit/1bit serve -m $M --device hrx --no-loom --no-mtp --port 18210 > $O/fallback.serve.log 2>&1 & pids+=($!)
IREE_HAL_AMDGPU_LIBHSA_PATH=$HSA $LS --model=$CARD/model.json --preset=chat --device=amdgpu:// --listen=127.0.0.1:18211 \
  --heartbeat_ms=0 --memory_bytes=$MEM > $O/loom.serve.log 2>&1 & pids+=($!)
for i in $(seq 1 300); do
  a=$(curl -s -o /dev/null -w '%{http_code}' localhost:18210/v1/models); b=$(curl -s localhost:18211/v1/status | grep -c '"ready"')
  [ "$a" = 200 ] && [ "$b" -ge 1 ] && { touch $O/ready; chmod 666 $O/ready; break; }; sleep 2; done
[ -f $O/ready ] || { echo "arms not ready" > $O/failed; exit 3; }
chmod 777 $O
end=$(( $(date +%s) + HOLD )); while [ ! -f $O/stop ] && [ $(date +%s) -lt $end ]; do
  awk '/MemAvailable/{m=int($2/1048576)} END{print m}' /proc/meminfo > $O/memavail_now; sleep 5; done
echo "stopped: $([ -f $O/stop ] && echo by-ryzen || echo hold-timeout)" >> $O/ram.txt
