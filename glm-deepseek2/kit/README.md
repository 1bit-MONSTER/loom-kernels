<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# GLM-4.7-Flash (deepseek2, absorbed MLA) kit for the loom-port-llm starter (engine#3221)

Base: loom-skills @618f89e1 `skills/loom-port-llm/starter`. Plan: `../PORT-PLAN.md`. Maths: `../mla_absorbed_oracle.py`.

| file | what |
|---|---|
| `gen_mla.py` | MLA kernels: paged store (row split 288/288 over the K/V planes), split + combine attention, q_a norm, kv prep (norm + rope NORM), q prep, k_b absorb and v_b (raw Q8_0, one wave per output row, coalesced int8 loads + wave reduce) |
| `patch_starter.py` | anchor-checked edits: gen_llm.py (MLA layer body between the starter's own lin() projections and its MoE; no starter attention kernels; POS_BYTES 576), build.py (pos_bytes), inspect_gguf.py (cfg["mla"]) |
| `starter.patch` | the resulting diff (record; patch_starter.py is the source) |
| `chat-block.json` | derived with bos `[gMASK]<sop>` + history_think_scope "all": chat_probe verify 12/12 exact (plain, multi-turn, tools, agent loop, parallel calls; thinking on/off) |
| `test_mla_paged.py`, `test_mla_chain.py`, `test_mla_multi.py` | loom-test cases (synthetic paged; block-1 real bytes chain; two sessions with disjoint page maps, a resumed history across epochs, a dead token) |

Recipe (ryzen):
```
cp -r <loom-skills>/skills/loom-port-llm/starter K && cp gen_mla.py K/ && python3 patch_starter.py K
python -I K/inspect_gguf.py GLM-4.7-Flash-Q4_K_M.gguf cfg.json     # then cfg["chat"] = chat-block.json["chat"]
LOOM_KB_ROOT=<loom-skills>/skills/loom-kb python -I K/build.py cfg.json pkg --tokenizer tokenizer.json \
    --model-id glm-4.7-flash --context 8192 --pool 16384 --rows 2 --draft none
```
GGUF = pins (unsloth@0d32489e, sha256 29837ed2...). tokenizer.json: zai-org/GLM-4.7-Flash, sha256 19e77364....

Status (2026-11-23):
- kernel tests on gfx1201: paged attention 100 tokens / shuffled pages PASS; real-bytes chain 5/5; multi-session + resumed history + dead token PASS (37+5 / 20, 70+1 / 33)
- package builds: weights 17.1 GiB, KV 54 KB per position (pool 16,384 = 0.8 GiB), serve `--memory_bytes=28000000000`
- offline hrx-loom 0.3.0 compile of all 84 gfx1151 kernels in program/llm.loom: rc 0
- Not run on hardware yet: loom-serve registration + smoke (box busy with the rc1 board run)
