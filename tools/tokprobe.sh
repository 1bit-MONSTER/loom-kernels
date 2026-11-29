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
# cl-loom: compare loom-serve's tokenization with llama.cpp's (GGUF vocab) for one card. usage: tokprobe.sh GGUF CARD MEM
set -u
M=$1; CARD=$2; MEM=$3; O=$(mktemp -d ~/tmp-cl-loom/tok-XXXX)
sudo -n prlimit --pid $$ --memlock=unlimited:unlimited
pids=(); cleanup(){ for p in "${pids[@]}"; do kill $p 2>/dev/null; done; sleep 2; for p in "${pids[@]}"; do kill -9 $p 2>/dev/null; done; }
trap cleanup EXIT
~/wt/hybrid-serve/build-llama-cpu/bin/llama-server -m $M --jinja --port 18312 -c 2048 -t 4 > $O/cpu.log 2>&1 & pids+=($!)
IREE_HAL_AMDGPU_LIBHSA_PATH=$HOME/sdk-gfx1201-devel/lib/libhsa-runtime64.so ~/venvs/cl-loom-hrxloom/bin/loom-serve --model=$CARD/model.json \
  --preset=chat --device=amdgpu:// --listen=127.0.0.1:18311 --heartbeat_ms=0 --memory_bytes=$MEM > $O/loom.log 2>&1 & pids+=($!)
for i in $(seq 1 90); do c=$(curl -s -o /dev/null -w '%{http_code}' localhost:18312/v1/models); b=$(curl -s localhost:18311/v1/status | grep -c '"ready"'); [ "$c" = 200 ] && [ "$b" -ge 1 ] && break; sleep 2; done
MID=$(curl -s localhost:18311/v1/models | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')
for TXT in "What is the capital of France? Answer in one word." "Hello"; do
  MSG=$(python3 -c 'import json,sys;print(json.dumps([{"role":"user","content":sys.argv[1]}]))' "$TXT")
  P=$(curl -s -X POST localhost:18312/apply-template -H 'Content-Type: application/json' -d "{\"messages\":$MSG}" | python3 -c 'import json,sys;print(json.dumps(json.load(sys.stdin)["prompt"]))')
  echo "llama.cpp template: $P"
  curl -s -X POST localhost:18312/tokenize -H 'Content-Type: application/json' -d "{\"content\":$P,\"with_pieces\":true}" | python3 -c 'import json,sys;t=json.load(sys.stdin)["tokens"];print("llama.cpp ids", len(t), [x["id"] if isinstance(x,dict) else x for x in t][:40])'
  echo "loom input_tokens: $(curl -s -X POST localhost:18311/v1/chat/completions/input_tokens -H 'Content-Type: application/json' -d "{\"model\":\"$MID\",\"messages\":$MSG}")"
  curl -s -X POST localhost:18311/tokenize -H 'Content-Type: application/json' -d "{\"model\":\"$MID\",\"content\":$P}" | head -c 600; echo
  curl -s -X POST localhost:18311/v1/tokenize -H 'Content-Type: application/json' -d "{\"model\":\"$MID\",\"messages\":$MSG}" | head -c 600; echo
done
