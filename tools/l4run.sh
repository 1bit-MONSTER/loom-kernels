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
# cl-loom: engine#3157 L4 shape 1 on the appliance: replay known token ids into loom-serve (as TEXT (the pin has no /v1/sequences for
# generative models), pin a checkpoint, decode. Run INSIDE box-hold gpu. Token ids come from a CPU 1bit serve /tokenize (same GGUF). Every child
# is killed on exit.
set -u
D=/data/dev/cl-loom; O=$D/out/l4-$(date -u +%H%M); mkdir -p $O
M=$D/models/Qwen3-0.6B-Q4_K_M.gguf; CARD=$D/cards/unsloth-Qwen3-0.6B-loom-ckpt2
LS=$D/hrxloom/hrx_loom-0.2.0.data/scripts/loom-serve; HSA=/opt/rocm-therock/lib/libhsa-runtime64.so.1
pids=(); cleanup(){ for p in "${pids[@]}"; do kill $p 2>/dev/null; done; sleep 2; for p in "${pids[@]}"; do kill -9 $p 2>/dev/null; done; chown -R bcloud:bcloud $O 2>/dev/null; }
trap cleanup EXIT
{ sha256sum $M $LS; uname -r; uptime; } > $O/provenance.txt
/opt/1bit-package/1bit/1bit serve -m $M --device cpu --port 18212 > $O/cpu.serve.log 2>&1 & pids+=($!)
IREE_HAL_AMDGPU_LIBHSA_PATH=$HSA $LS --model=$CARD/model.json --preset=chat --device=amdgpu:// --listen=127.0.0.1:18211 \
  --heartbeat_ms=0 --memory_bytes=8000000000 > $O/loom.serve.log 2>&1 & pids+=($!)
ready=0; for i in $(seq 1 120); do
  a=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:18212/v1/models); b=$(curl -s http://127.0.0.1:18211/v1/status | grep -c '"ready"')
  [ "$a" = 200 ] && [ "$b" -ge 1 ] && { ready=1; break; }; sleep 2; done
echo "ready=$ready after ${i}x2s" | tee $O/ready.txt
[ $ready = 1 ] || { echo "servers not ready"; tail -5 $O/*.serve.log; exit 3; }
curl -s http://127.0.0.1:18211/v1/models > $O/loom.models.json
echo "The quick brown fox jumps over the lazy dog. Name the animal that jumps." > $O/short.txt
python3 -c 'print(" ".join(["Strix Halo pairs a large iGPU with an XDNA2 NPU and unified memory."]*40) + " Summarise that in one line.")' > $O/long.txt
for tag in short long; do for rep in 1 2; do
  echo "=== $tag rep$rep" | tee -a $O/l4.log
  bash $D/l4text-probe.sh http://127.0.0.1:18211 http://127.0.0.1:18212 $O/$tag.txt 16 2>&1 | tee -a $O/l4.log
done; done
tail -60 $O/l4.log; echo OUT=$O
