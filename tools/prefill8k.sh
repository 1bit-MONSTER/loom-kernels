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
# cl-loom: engine#3157 / #3349 bar check - Qwen3.8-27B prefill at ~8K prompt tokens on both GPU routes, one arm at a time,
# INSIDE one box-hold gpu ticket (RAM need 45 GB, one arm at a time). 3 distinct prompts per arm (no prefix reuse), max_tokens 1,
# Tctl + MemAvailable per request. Arms: fallback (shipped 1bit serve --device hrx --no-loom, its recipe) and loom (raw, card flags).
set -u
D=/data/dev/cl-loom; O=$D/out/pf8k-$(date -u +%H%M); mkdir -p $O; M=$D/models/Qwen3.8-27B-UD-Q4_K_XL.gguf; CARD=$D/cards/qwen38-27b-ud
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "ram need 45 GB, available $avail GB" | tee $O/ram.txt
[ $((avail - 45)) -ge 16 ] || { echo REFUSED; exit 4; }
LS=$D/hrxloom/hrx_loom-0.2.0.data/scripts/loom-serve; HSA=/opt/rocm-therock/lib/libhsa-runtime64.so.1; B1=/opt/1bit-package/1bit/1bit
pid=; stop(){ [ -n "$pid" ] && { kill -TERM -- -$pid 2>/dev/null; sleep 4; kill -KILL -- -$pid 2>/dev/null; }; pid=; pkill -f -- "--port 1823[01]" 2>/dev/null; pkill -f -- "--listen=127.0.0.1:1823" 2>/dev/null; sleep 3; }
trap 'stop; chown -R bcloud:bcloud $O' EXIT
{ $B1 --version | head -1; sha256sum $M $LS | cut -c1-16; uname -r; echo "ec_power_mode $(cat /sys/devices/virtual/ec_su_axb35/apu/power_mode 2>/dev/null || echo unknown)"; } > $O/provenance.txt
for arm in fallback loom; do
  if [ $arm = fallback ]; then setsid $B1 serve -m $M --device hrx --no-loom --port 18230 > $O/$arm.log 2>&1 & pid=$!; P=18230
  else IREE_HAL_AMDGPU_LIBHSA_PATH=$HSA setsid $LS --model=$CARD/model.json --preset=chat '--device=amdgpu://?completion_spin_ns=4294967295' \
         --pool_backing=fixed --parameter_mode=preload --listen=127.0.0.1:18231 --heartbeat_ms=0 > $O/$arm.log 2>&1 & pid=$!; P=18231; fi
  for i in $(seq 1 300); do curl -s -o /dev/null -w '%{http_code}' localhost:$P/v1/models | grep -q 200 && break; sleep 2; done
  python3 - $arm $P >> $O/pf8k.tsv 2>>$O/client.err <<'PY'
import json,sys,time,urllib.request,urllib.error
arm,port=sys.argv[1],sys.argv[2]
def tctl():
    import glob
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(h+"/name").read().strip()=="k10temp": return int(open(h+"/temp1_input").read())//1000
        except Exception: pass
def mem(): return [int(l.split()[1])//1048576 for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0]
t0=time.time(); mid=None
while mid is None and time.time()-t0<900:
    try:
        d=json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models",timeout=30)).get("data") or []
        mid=d[0]["id"] if d else None
    except Exception: pass
    if mid is None: time.sleep(3)
unit="Strix Halo pairs a large iGPU with an XDNA2 NPU and unified memory, so one box can split work. "
def ask(text):
    b=json.dumps({"model":mid,"messages":[{"role":"user","content":text}],"max_tokens":1,"temperature":0,"enable_thinking":False,"chat_template_kwargs":{"enable_thinking":False}}).encode()
    for k in range(200):
        try:
            t=time.perf_counter(); r=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",b,{"Content-Type":"application/json"}),timeout=900))
            return (time.perf_counter()-t)*1000, r["usage"]["prompt_tokens"]
        except urllib.error.HTTPError as e:
            if e.code!=503: raise
            time.sleep(3)
ask("warm-up "+unit)
for rep in range(3):
    pre=(tctl(),mem()); ms,pt=ask(f"[{rep}-{time.time_ns()}] "+unit*314+" Reply with one word.")
    print(f"{arm}\t{rep}\t{pt}\t{ms:.0f}\t{pt/ms*1000:.0f}\ttctl_before={pre[0]}\tmemavail_gb={pre[1]}\ttctl_after={tctl()}",flush=True)
PY
  stop
done
cat $O/pf8k.tsv; echo OUT=$O
