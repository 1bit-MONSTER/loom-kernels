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
# cl-loom: engine#3158 gate row, real tokens, 3 arms. usage: agree-row.sh TAG GGUF CARD [MEMORY_BYTES]
# loom (pinned loom-serve + card qwen38-27b-ud), fallback (shipped 1bit serve, hrx, --no-loom --no-mtp), cpu arbiter
# (1bit serve --device cpu --no-mtp, pinned to 4 cores so the box stays far from its thermal trip). Run INSIDE box-hold
# gpu. Every child is killed on exit.
set -u
D=/data/dev/cl-loom; TAG=${1:?tag}; M=${2:?gguf}; CARD=${3:?card dir}; MEM=${4:-40000000000}; O=$D/out/$TAG-$(date -u +%H%M); mkdir -p $O
LS=$D/hrxloom/hrx_loom-0.2.0.data/scripts/loom-serve; HSA=/opt/rocm-therock/lib/libhsa-runtime64.so.1
B1=/opt/1bit-package/1bit/1bit
pids=(); cleanup(){ for p in "${pids[@]}"; do kill $p 2>/dev/null; done; sleep 3; for p in "${pids[@]}"; do kill -9 $p 2>/dev/null; done; pkill -f "port 1821[02]" 2>/dev/null; chown -R bcloud:bcloud $O 2>/dev/null; }
trap cleanup EXIT
{ echo "engine $($B1 --version 2>&1|head -1)"; sha256sum $M $LS; uname -r; uptime; } > $O/provenance.txt
journalctl -k --since -10min 2>/dev/null | grep -E 'amdgpu.*(fault|reset)|thermal|THERMTRIP' > $O/faults-before.txt
$B1 serve -m $M --device hrx --no-loom --no-mtp --port 18210 > $O/fallback.serve.log 2>&1 & pids+=($!)
taskset -c 0-3 $B1 serve -m $M --device cpu --no-mtp --port 18212 > $O/cpu.serve.log 2>&1 & pids+=($!)
IREE_HAL_AMDGPU_LIBHSA_PATH=$HSA $LS --model=$CARD/model.json --preset=chat --device=amdgpu:// --listen=127.0.0.1:18211 \
  --heartbeat_ms=0 --memory_bytes=$MEM > $O/loom.serve.log 2>&1 & pids+=($!)
ready=0; for i in $(seq 1 450); do
  a=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:18210/v1/models); c=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:18212/v1/models)
  b=$(curl -s http://127.0.0.1:18211/v1/status | grep -c '"ready"')
  [ "$a" = 200 ] && [ "$c" = 200 ] && [ "$b" -ge 1 ] && { ready=1; break; }; sleep 2; done
echo "ready=$ready after ${i}x2s" | tee $O/ready.txt
[ $ready = 1 ] || { echo "servers not ready"; tail -5 $O/*.serve.log; exit 3; }
# gate precondition 3 (LOOM-GATE.md): Loom's prompt token count == ours (apply-template + tokenize), thinking off
MID=$(curl -s localhost:18211/v1/models | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')
MSG='[{"role":"system","content":"Be brief."},{"role":"user","content":"What is 17 * 23?"}]'
ours=$(curl -s -X POST localhost:18212/apply-template -H 'Content-Type: application/json' -d "{\"messages\":$MSG,\"chat_template_kwargs\":{\"enable_thinking\":false}}" | python3 -c 'import json,sys;print(json.dumps({"content":json.load(sys.stdin)["prompt"]}))' | curl -s -X POST localhost:18212/tokenize -H 'Content-Type: application/json' -d @- | python3 -c 'import json,sys;print(len(json.load(sys.stdin)["tokens"]))')
loomn=$(curl -s -X POST localhost:18211/v1/chat/completions/input_tokens -H 'Content-Type: application/json' -d "{\"model\":\"$MID\",\"messages\":$MSG,\"enable_thinking\":false}" | python3 -c 'import json,sys;print(json.load(sys.stdin).get("input_tokens"))')
echo "precondition3 ours=$ours loom=$loomn $([ "$ours" = "$loomn" ] && echo MATCH || echo MISMATCH)" | tee $O/precondition3.txt
python3 -u $D/logprob_agree.py --route loom=http://127.0.0.1:18211:minimal --route cpu=http://127.0.0.1:18212:full \
  --route fallback=http://127.0.0.1:18210:full --thinking off --text-only --match-by text --max-tokens 64 --repeat 1 \
  --json $O/agree.json > $O/agree.log 2>&1; echo "agree rc=$?" | tee -a $O/agree.log
{ sensors 2>/dev/null | grep -i -E 'tctl|edge'; journalctl -k --since -90min 2>/dev/null | grep -c -E 'amdgpu.*(fault|reset)|THERMTRIP'; } > $O/after.txt
tail -40 $O/agree.log; echo OUT=$O
