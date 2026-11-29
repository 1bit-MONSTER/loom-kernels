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
# engine#3157 L4 shape 1 as the PINNED loom-serve allows it (hrx-system 0cd370f2ba): a generative text model accepts
# chat messages only (/v1/sequences is encode-mode only, service/text/service.c:247-251), so the prefill is replayed
# as TEXT in a session, pinned as a named checkpoint, then decoded from that checkpoint.
#   l4text-probe.sh <loom-url> <ours-url> <text-file> [decode-tokens]
set -uo pipefail
B=$1; OURS=$2; TXT=$(cat "$3"); N=${4:-16}; S=l4-$$-$RANDOM
ms() { echo $(( $(date +%s%N) / 1000000 )); }
MODEL=$(curl -sf -m 10 "$B/v1/models" | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')
MSG=$(python3 -c 'import json,sys;print(json.dumps([{"role":"user","content":sys.argv[1]}]))' "$TXT")
# ours: templated prompt -> token count (the arbiter for "same ids")
ours_n=$(python3 -c 'import json,sys;print(json.dumps({"messages":json.loads(sys.argv[1]),"chat_template_kwargs":{"enable_thinking":False}}))' "$MSG" \
  | curl -s -X POST "$OURS/apply-template" -H 'Content-Type: application/json' -d @- \
  | python3 -c 'import json,sys;print(json.dumps({"content":json.load(sys.stdin)["prompt"]}))' \
  | curl -s -X POST "$OURS/tokenize" -H 'Content-Type: application/json' -d @- \
  | python3 -c 'import json,sys;print(len(json.load(sys.stdin)["tokens"]))')
loom_count=$(curl -s -X POST "$B/v1/chat/completions/input_tokens" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"messages\":$MSG,\"enable_thinking\":false}")
# 1. prefill in a session (1 output token)
t0=$(ms); r1=$(curl -s -m 900 -X POST "$B/v1/chat/completions" -H 'Content-Type: application/json' -H "X-Loom-Session: $S" \
  -d "{\"model\":\"$MODEL\",\"messages\":$MSG,\"max_tokens\":1,\"temperature\":0,\"enable_thinking\":false}"); t1=$(ms)
p1=$(echo "$r1" | python3 -c 'import json,sys;d=json.load(sys.stdin);u=d.get("usage") or {};c=d["choices"][0]["message"]["content"];print(u.get("prompt_tokens"),u.get("completion_tokens"),json.dumps(c))' 2>/dev/null || echo "ERR $(echo "$r1"|head -c 200)")
# 2. pin
c2=$(curl -s -w ' http=%{http_code}' -m 60 -X POST "$B/v1/checkpoints/l4" -H "X-Loom-Session: $S" | head -c 300); t2=$(ms)
[[ "$c2" == *http=503* ]] && { sleep 1; c2="$c2 | retry after 1s: $(curl -s -w ' http=%{http_code}' -m 60 -X POST "$B/v1/checkpoints/l4" -H "X-Loom-Session: $S" | head -c 300)"; }
# 3. decode from the checkpoint with full history (the contract: send full history, select the checkpoint)
FIRST=$(echo "$p1" | awk '{ $1=""; $2=""; sub(/^  /,""); print }')
HIST=$(python3 -c 'import json,sys;m=json.loads(sys.argv[1]);m.append({"role":"assistant","content":json.loads(sys.argv[2])});m.append({"role":"user","content":"Go on."});print(json.dumps(m))' "$MSG" "${FIRST:-\"\"}")
t3=$(ms); r3=$(curl -s -m 900 -X POST "$B/v1/chat/completions" -H 'Content-Type: application/json' -H "X-Loom-Session: $S" \
  -H 'X-Loom-Checkpoint: l4' -d "{\"model\":\"$MODEL\",\"messages\":$HIST,\"max_tokens\":$N,\"temperature\":0,\"enable_thinking\":false}"); t4=$(ms)
p3=$(echo "$r3" | python3 -c 'import json,sys;d=json.load(sys.stdin);u=d.get("usage") or {};c=d["choices"][0]["message"]["content"];print(u.get("prompt_tokens"),u.get("completion_tokens"),(u.get("prompt_tokens_details") or {}).get("cached_tokens"),json.dumps(c[:80]))' 2>/dev/null || echo "ERR $(echo "$r3"|head -c 200)")
# which history shapes does the pin accept? (a) the same prompt, (b) + the 1-token reply, no new turn,
# (c) + reply whose content carries the empty think block the generation prompt had
dec() { local name=$1 msgs=$2; local a=$(ms); local r=$(curl -s -m 900 -X POST "$B/v1/chat/completions" -H 'Content-Type: application/json' \
  -H "X-Loom-Session: $S-$name" -H 'X-Loom-Checkpoint: l4' -d "{\"model\":\"$MODEL\",\"messages\":$msgs,\"max_tokens\":$N,\"temperature\":0,\"enable_thinking\":false}"); local b=$(ms)
  echo "arm $name ms=$((b-a)) $(echo "$r" | python3 -c 'import json,sys;d=json.load(sys.stdin);u=d.get("usage") or {};c=d["choices"][0]["message"]["content"];print("prompt",u.get("prompt_tokens"),"completion",u.get("completion_tokens"),"cached",(u.get("prompt_tokens_details") or {}).get("cached_tokens"),json.dumps(c[:70]))' 2>/dev/null || echo "$r" | head -c 160)"; }
dec a "$MSG"
dec b "$(python3 -c 'import json,sys;m=json.loads(sys.argv[1]);m.append({"role":"assistant","content":json.loads(sys.argv[2])});print(json.dumps(m))' "$MSG" "${FIRST:-\"\"}")"
dec c "$(python3 -c 'import json,sys;m=json.loads(sys.argv[1]);m.append({"role":"assistant","content":"<think>\n\n</think>\n\n"+json.loads(sys.argv[2])});m.append({"role":"user","content":"Go on."});print(json.dumps(m))' "$MSG" "${FIRST:-\"\"}")"
c5=$(curl -s -o /dev/null -w '%{http_code}' -m 60 -X DELETE "$B/v1/checkpoints/l4")
# control arm: the same full history in a fresh session, no checkpoint (what replay without the pin costs)
t5=$(ms); r5=$(curl -s -m 900 -X POST "$B/v1/chat/completions" -H 'Content-Type: application/json' -H "X-Loom-Session: $S-cold" \
  -d "{\"model\":\"$MODEL\",\"messages\":$HIST,\"max_tokens\":$N,\"temperature\":0,\"enable_thinking\":false}"); t6=$(ms)
p5=$(echo "$r5" | python3 -c 'import json,sys;d=json.load(sys.stdin);u=d.get("usage") or {};c=d["choices"][0]["message"]["content"];print(u.get("prompt_tokens"),u.get("completion_tokens"),(u.get("prompt_tokens_details") or {}).get("cached_tokens"),json.dumps(c[:80]))' 2>/dev/null || echo "ERR $(echo "$r5"|head -c 200)")
echo "ours_prompt_tokens=$ours_n loom_input_tokens=$(echo "$loom_count"|head -c 120)"
echo "step1 prefill_ms=$((t1-t0)) [prompt completion first]=$p1"
echo "step2 pin $c2 ms=$((t2-t1))"
echo "step3 decode_from_ckpt_ms=$((t4-t3)) [prompt completion cached content]=$p3"
echo "step4 delete http=$c5"
echo "ctrl  fresh_session_ms=$((t6-t5)) [prompt completion cached content]=$p5"
