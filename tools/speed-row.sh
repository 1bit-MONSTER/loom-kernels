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
# cl-loom: the SPEED half of a #3158 gate row (LOOM-GATE.md section 2), INSIDE one box-hold gpu ticket.
# Interleaved: ROUNDS rounds; each round runs every arm once, one server at a time, in a fixed order:
#   fallback   = 1bit serve --device hrx --no-loom       (the shipped llama.cpp route, its recipes incl. MTP as users get it)
#   loom       = loom-serve with the card's Strix Halo quick-start flags (raw)
#   loom-proxy = 1bit serve --device hrx --loom-routes <tmp table with this model> (the route users would get)
# Per arm-round, per prompt: prefill = a 1-token request, decode = a (N+1)-token request on an equal-length distinct prompt
# (unique nonce up front, so neither hits a prefix cache): decode tok/s = (ct-1)/(T_long - T_short). Client = python stdlib.
# ports: fallback 18220, loom 18221, loom-proxy 18222 (loom-serve binds without SO_REUSEADDR: a port the previous arm
# just served on stays in TIME_WAIT and loom-serve fails with errno 98)
# usage: speed-row.sh TAG GGUF CARD_DIR CARD_NAME LOOM_MEM RAM_NEED_GB [ROUNDS] [DECODE_N]
set -u
D=/data/dev/cl-loom; TAG=$1; M=$2; CARD=$3; CNAME=$4; MEM=$5; NEED=$6; ROUNDS=${7:-4}; N=${8:-256}; O=$D/out/$TAG; rm -rf $O; mkdir -p $O
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
echo "ram: need ${NEED} GB (one arm at a time), available ${avail} GB, floor 16 GB free after" | tee $O/ram.txt
[ $((avail - NEED)) -ge 16 ] || { echo REFUSED | tee -a $O/ram.txt; exit 4; }
LS=$D/hrxloom/hrx_loom-0.2.0.data/scripts/loom-serve; HSA=/opt/rocm-therock/lib/libhsa-runtime64.so.1; B1=/opt/1bit-package/1bit/1bit
CD=$O/cards; mkdir -p $CD; ln -s $CARD $CD/$CNAME
# -L: models/ may be a symlink, and a link's own size never matches the route
SHA=$(sha256sum $M | cut -d' ' -f1); SIZE=$(stat -L -c %s $M); BASE=$(basename $M .gguf)
python3 - "$SHA" "$SIZE" "$BASE" "$CNAME" "$MEM" > $O/routes.json <<'PY'
import json,sys
sha,size,base,card,mem=sys.argv[1:6]
print(json.dumps({"routes":[{"id":"gate-speed","match":{"gguf_sha256":sha,"gguf_size":int(size),"model":[base]},"card":card,
  "preset":"chat","device":"amdgpu://?completion_spin_ns=4294967295",
  "args":["--pool_backing=fixed","--parameter_mode=preload"],"gate":"speed-row (not a route)"}]}))
PY
{ echo "fallback: $($B1 --version 2>&1 | head -1)"; echo "loom-proxy: $(${PROXY_1BIT:-$B1} --version 2>&1 | head -1) ($(sha256sum ${PROXY_1BIT:-$B1} | cut -c1-16))"; sha256sum $M $LS; uname -r; echo "ec_power_mode $(cat /sys/devices/virtual/ec_su_axb35/apu/power_mode 2>/dev/null || echo unknown)"; } > $O/provenance.txt
state(){ printf '%s ec=%s load=%s memavail_gb=%s tctl=%s gpu_errs=%s\n' "$1" "$(cat /sys/devices/virtual/ec_su_axb35/apu/power_mode 2>/dev/null)" "$(cut -d' ' -f1-3 /proc/loadavg)" "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" \
  "$(for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name)" = k10temp ] && echo $(( $(cat $h/temp1_input)/1000 )); done | head -1)" \
  "$(dmesg 2>/dev/null | grep -c -E 'amdgpu.*(fault|reset)')" >> $O/state.log; }
pid=; stop(){ [ -n "$pid" ] && { kill -TERM -- -$pid 2>/dev/null; sleep 4; kill -KILL -- -$pid 2>/dev/null; }; pid=
  # serve's children may sit in their own session: kill anything still on this row's port by command line
  pkill -TERM -f -- "--port 1822[02]" 2>/dev/null; pkill -TERM -f -- "--listen=127.0.0.1:18221" 2>/dev/null; pkill -TERM -f -- "loom-serve.*$CD" 2>/dev/null; sleep 3
  pkill -KILL -f -- "--port 1822[02]" 2>/dev/null; pkill -KILL -f -- "loom-serve.*$CD" 2>/dev/null
  # the arm's children (llama-server, loom-serve) die with its process group; wait until the port is really free
  for i in $(seq 1 30); do curl -s -o /dev/null -m 2 localhost:${PORT:-18220}/v1/models || break; sleep 2; done; }
trap 'stop; chown -R bcloud:bcloud $O 2>/dev/null' EXIT
start(){ case $1 in
  fallback)   setsid $B1 serve -m $M --device hrx --no-loom --port 18220 > $O/$1.$2.log 2>&1 & pid=$! ; PORT=18220 ;;
  loom)       IREE_HAL_AMDGPU_LIBHSA_PATH=$HSA setsid $LS --model=$CARD/model.json --preset=chat '--device=amdgpu://?completion_spin_ns=4294967295' \
                --pool_backing=fixed --parameter_mode=preload --listen=127.0.0.1:18221 --heartbeat_ms=0 > $O/$1.$2.log 2>&1 & pid=$! ; PORT=18221 ;;
  loom-proxy) setsid ${PROXY_1BIT:-$B1} serve -m $M --device hrx --loom-routes $O/routes.json --loom-serve $LS --loom-cards $CD --port 18222 > $O/$1.$2.log 2>&1 & pid=$! ; PORT=18222 ;;
  esac
  for i in $(seq 1 450); do curl -s -o /dev/null -w '%{http_code}' localhost:$PORT/v1/models | grep -q 200 && break; kill -0 $pid 2>/dev/null || return 1; sleep 2; done; }
echo -e "round\tarm\tprompt\tprompt_tok\tT1_ms\tprefill_tok_s\tcompletion_tok\tT2_ms\tdecode_tok_s" > $O/speed.tsv
for r in $(seq 1 $ROUNDS); do for arm in fallback loom loom-proxy; do
  state "r$r $arm before"; start $arm r$r || { echo -e "$r\t$arm\tSTART-FAILED" >> $O/speed.tsv; stop; continue; }
  if [ $arm = loom-proxy ]; then sleep 5; pgrep -f "loom-serve.*--model=$CD" >/dev/null || pgrep -f "loom-serve.*$CNAME" >/dev/null || \
    { echo -e "$r\t$arm\tNOT-ON-LOOM (serve took the llama.cpp route)" >> $O/speed.tsv; stop; continue; }; fi
  python3 - "$r" "$arm" "$N" "$PORT" >> $O/speed.tsv 2>>$O/client.err <<'PY'
import json,sys,time,urllib.request,urllib.error
r,arm,n,port=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]
# loom-serve answers /v1/models before registration finishes (empty "data"): wait for a model, bounded
t0=time.time(); mid=None
while mid is None:
    d=json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models",timeout=60)).get("data") or []
    if d: mid=d[0]["id"]
    elif time.time()-t0>600: raise SystemExit(f"{arm}: no model registered after 600 s")
    else: time.sleep(3)
para=("Strix Halo pairs a large iGPU with an XDNA2 NPU on one die with unified memory, so a model's weights need no copy "
      "between the devices, and the scheduler can split a request's prefill and decode across them. ")
prompts={"short":"Explain in two sentences why the sky is blue.","long2k":para*48+"Summarise the text above in one paragraph."}
def ask(text,mt):
    b=json.dumps({"model":mid,"messages":[{"role":"user","content":text}],"max_tokens":mt,"temperature":0,
                  "enable_thinking":False,"chat_template_kwargs":{"enable_thinking":False}}).encode()
    t=time.perf_counter(); d=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",b,{"Content-Type":"application/json"}),timeout=900))
    return (time.perf_counter()-t)*1000, d.get("usage") or {}
# /v1/models answers before the model is loaded (503 'loading' until then): retry the warm-up, bounded
t0=time.time()
while True:
    try: ask("warm-up "+str(time.time_ns()), 4); break
    except urllib.error.HTTPError as e:
        if e.code!=503 or time.time()-t0>600: raise
        time.sleep(3)
for name,text in prompts.items():
    try:
        t1,u1=ask(f"[{time.time_ns()}] "+text,1); t2,u2=ask(f"[{time.time_ns()}] "+text,n+1)
    except urllib.error.HTTPError as e:
        print(f"{r}\t{arm}\t{name}\tHTTP-{e.code}\t{e.read()[:200]!r}",flush=True); continue
    pt=u1.get("prompt_tokens",0); ct=u2.get("completion_tokens",0)
    dec=(ct-1)/((t2-t1)/1000) if ct>1 and t2>t1 else 0
    print(f"{r}\t{arm}\t{name}\t{pt}\t{t1:.0f}\t{pt/(t1/1000):.1f}\t{ct}\t{t2:.0f}\t{dec:.2f}",flush=True)
PY
  echo "r$r $arm after-requests loom-serve-alive=$(pgrep -f "loom-serve.*(--listen=127.0.0.1:18221|$CD)" >/dev/null && echo yes || echo no)" >> $O/state.log
  state "r$r $arm after"; stop
done; done
cat $O/speed.tsv; echo OUT=$O
