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
# cl-loom: one #3158 accuracy row, split per FLEET-RULES 22 Nov. Box: device arms only (serve-arms.sh, one sh-hold ticket,
# RAM need stated, >= 16 GB left free). Ryzen: the CPU arbiter (the SAME shipped 1bit binary, --device cpu), gate
# precondition 3 and logprob_agree, through ssh tunnels to the box arms.
# usage: gate-row.sh TAG BOX_GGUF BOX_CARD LOOM_MEM RAM_NEED_GB LOCAL_GGUF [TICKET_S]
set -u
TAG=$1; BG=$2; BC=$3; MEM=$4; NEED=$5; LG=$6; TICKET=${7:-2400}
B=/data/dev/cl-loom/out/$TAG; L=~/tmp-cl-loom/out/$TAG; mkdir -p $L
ONEBIT=~/tmp-cl-loom/pkg1bit/1bit
pids=(); cleanup(){ ssh -o ConnectTimeout=15 strixhalo "touch $B/stop" 2>/dev/null; for p in "${pids[@]}"; do kill $p 2>/dev/null; done; sleep 2; for p in "${pids[@]}"; do kill -9 $p 2>/dev/null; done; }
trap cleanup EXIT
~/tmp-cl-loom/bin/sh-hold gpu $TICKET bash /data/dev/cl-loom/serve-arms.sh $TAG $BG $BC $MEM $NEED $((TICKET - 120)) > $L/box.log 2>&1 & pids+=($!)
# local CPU arm (ryzen: 16 cores, 45 GB; MemoryMax keeps it bounded)
systemd-run --user --scope -q -p MemoryMax=24G taskset -c 0-7 $ONEBIT serve -m $LG --device cpu --no-mtp --port 18212 > $L/cpu.serve.log 2>&1 & pids+=($!)
echo "waiting for the box arms (ticket queue)"; until ssh -o ConnectTimeout=15 strixhalo "test -f $B/ready || test -f $B/failed || grep -q REFUSED $B/ram.txt 2>/dev/null"; do sleep 20; kill -0 ${pids[0]} 2>/dev/null || { echo "box ticket ended early"; cat $L/box.log; exit 3; }; done
ssh strixhalo "cat $B/ram.txt; test -f $B/ready" || { echo "box arms failed/refused"; exit 3; }
ssh -o ExitOnForwardFailure=yes -N -L 18210:127.0.0.1:18210 -L 18211:127.0.0.1:18211 strixhalo & pids+=($!)
for i in $(seq 1 60); do c=$(curl -s -o /dev/null -w '%{http_code}' localhost:18212/v1/models); f=$(curl -s -o /dev/null -w '%{http_code}' localhost:18210/v1/models); [ "$c" = 200 ] && [ "$f" = 200 ] && break; sleep 3; done
# precondition 3: Loom's prompt token count == ours, counting special tokens (BOS) as a completion would
MID=$(curl -s localhost:18211/v1/models | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')
MSG='[{"role":"system","content":"Be brief."},{"role":"user","content":"What is 17 * 23?"}]'
for th in false true; do
  P=$(curl -s -X POST localhost:18212/apply-template -H 'Content-Type: application/json' -d "{\"messages\":$MSG,\"chat_template_kwargs\":{\"enable_thinking\":$th}}" | python3 -c 'import json,sys;print(json.dumps({"content":json.load(sys.stdin)["prompt"],"add_special":True}))')
  ours=$(echo "$P" | curl -s -X POST localhost:18212/tokenize -H 'Content-Type: application/json' -d @- | python3 -c 'import json,sys;print(len(json.load(sys.stdin)["tokens"]))')
  loomn=$(curl -s -X POST localhost:18211/v1/chat/completions/input_tokens -H 'Content-Type: application/json' -d "{\"model\":\"$MID\",\"messages\":$MSG,\"enable_thinking\":$th}" | python3 -c 'import json,sys;print(json.load(sys.stdin).get("input_tokens"))')
  echo "precondition3 thinking=$th ours(add_special)=$ours loom=$loomn $([ "$ours" = "$loomn" ] && echo MATCH || echo MISMATCH)" | tee -a $L/precondition3.txt
done
python3 -u ~/wt/cl-loom-main/tools/logprob_agree.py --route loom=http://127.0.0.1:18211:minimal --route cpu=http://127.0.0.1:18212:full \
  --route fallback=http://127.0.0.1:18210:full --thinking off --text-only --match-by text --max-tokens 64 --repeat 1 \
  --json $L/agree.json > $L/agree.log 2>&1; echo "agree rc=$?" >> $L/agree.log
ssh strixhalo "cat $B/memavail_now 2>/dev/null | sed 's/^/box memavail during row (GB): /'"
tail -32 $L/agree.log; echo OUT=$L
