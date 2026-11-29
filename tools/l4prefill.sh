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
# cl-loom: engine#3157 - Loom's own prefill cost (what shape 1 pays to re-prefill, and the bar shape 3 must beat).
# Run INSIDE box-hold gpu. usage: l4prefill.sh TAG CARD MEM  -> loom-serve alone; per length 3 reps, max_tokens 1,
# each rep a distinct prompt (rep tag first) so the prefix cache cannot reuse anything.
set -u
D=/data/dev/cl-loom; TAG=$1; CARD=$2; MEM=$3; O=$D/out/l4pf-$TAG-$(date -u +%H%M); mkdir -p $O
LS=$D/hrxloom/hrx_loom-0.2.0.data/scripts/loom-serve; HSA=/opt/rocm-therock/lib/libhsa-runtime64.so.1
pids=(); cleanup(){ for p in "${pids[@]}"; do kill $p 2>/dev/null; done; sleep 3; for p in "${pids[@]}"; do kill -9 $p 2>/dev/null; done; chown -R bcloud:bcloud $O 2>/dev/null; }
trap cleanup EXIT
{ sha256sum $LS; cat $CARD/model.json.lock 2>/dev/null | grep -o '"sha256": *"[0-9a-f]*"' | head -2; uname -r; uptime; } > $O/provenance.txt
IREE_HAL_AMDGPU_LIBHSA_PATH=$HSA $LS --model=$CARD/model.json --preset=chat --device=amdgpu:// --listen=127.0.0.1:18211 \
  --heartbeat_ms=0 --memory_bytes=$MEM > $O/loom.serve.log 2>&1 & pids+=($!)
for i in $(seq 1 300); do curl -s localhost:18211/v1/status | grep -q '"ready"' && break; sleep 2; done
MID=$(curl -s localhost:18211/v1/models | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])')
python3 - "$MID" > $O/prefill.tsv 2>$O/prefill.err <<'PY'
import json,sys,time,urllib.request
mid=sys.argv[1]
unit="Strix Halo pairs a large iGPU with an XDNA2 NPU and unified memory, so one box can split work. "
def ask(text):
    body=json.dumps({"model":mid,"messages":[{"role":"user","content":text}],"max_tokens":1,"temperature":0,"enable_thinking":False}).encode()
    t=time.perf_counter(); r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18211/v1/chat/completions",body,{"Content-Type":"application/json"}),timeout=900))
    return (time.perf_counter()-t)*1000, r["usage"]["prompt_tokens"], (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
ask("warm-up "+unit)                       # first request loads weights; discarded
print("target\trep\tprompt_tokens\tcached\twall_ms\ttok_per_s")
for n in (512, 2048, 8192):
    reps = n // 20                          # ~20 tokens per unit
    for rep in range(3):
        ms,pt,ca = ask(f"[{n}-{rep}-{time.time_ns()}] " + unit*reps + " Reply with one word.")
        print(f"{n}\t{rep}\t{pt}\t{ca}\t{ms:.0f}\t{pt/ms*1000:.0f}", flush=True)
PY
cat $O/prefill.tsv; tail -2 $O/prefill.err; echo OUT=$O
