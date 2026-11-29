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
# ZAYA1 kit for the loom-port-llm starter (engine#3322)

Base: loom-skills @618f89e1 `skills/loom-port-llm/starter` (same pattern as `reference/lfm2moe-example`).
Plan and kernel table: `../PORT-PLAN.md`. Kernel maths: `../zaya_oracle.py` (checked against our fork).

| file | what |
|---|---|
| `gen_zaya.py` | the ZAYA kernels (in-scale, prev-h, CCA front, commit, residual combine, router mix / gelu / pick) |
| `starter.patch` | `gen_llm.py` (ZAYA layer body, buffers, kernel list, no starter route kernels), `inspect_gguf.py` (zaya config, skip the delta-net guess), `build.py` (slot bytes) |
| `patch_gen_llm.py` | the script that wrote most of the gen_llm hunks (anchor-checked) |
| `chat-block.json` | hand-written chat block: always-printed system turn, thinking toggle, empty think in history. `chat_probe.py --verify`: plain + multi-turn, thinking on/off: exact; tools not modelled |

Recipe (ryzen):
```
cp -r <loom-skills>/skills/loom-port-llm/starter K && (cd K && git apply ../starter.patch) && cp gen_zaya.py K/
python -I K/inspect_gguf.py zaya1-8b-Q4_K_M.gguf cfg.json      # then cfg["chat"] = chat-block.json["chat"]
LOOM_KB_ROOT=<loom-skills>/skills/loom-kb python -I K/build.py cfg.json pkg --tokenizer tokenizer.json --model-id zaya1-8b [--context 8192 --pool 16384 --rows 2]
```
GGUF: zaya1-8b-Q4_K_M.gguf sha256 339cac3a... (= pins). tokenizer.json: Zyphra/ZAYA1-8B, sha256 29299fe0....

Status (2026-11-23):
- all 9 new kernels compile; package builds (weights 5.2 GiB, 0.7 MiB recurrent state per row); serve needs
  `--memory_bytes=24000000000` at 8K context (the build's 11 GB suggestion answers RESOURCE_EXHAUSTED)
- starter kernel tests on the package (`make_kernel_tests.py` with MOE_TESTS=0, the starter's MoE test assumes its own
  router): 56/58 on gfx1201; the 2 failures were the 16-row Q4_K K=256 matvecs dropping row 16 of the 17-row mlp4
  (the skip-slot logit read 0) -> the router's mlp4 now takes the r1 variants (which pass)
- **gfx1151 loom-serve smoke (thinking off, greedy, 48 tok), prompt tokens = CPU (30/28/25):**
  "Paris. ..." / "17 \\* 23 is equal to 391." / "The first five prime numbers are 2, 3, 5, 7, and 11." -
  CPU (shipped 1bit --device cpu, same GGUF): "Paris. ..." / "17 * 23 is equal to 391." / identical.
- serve-time compile is stricter than offline loom-compile --root (SUBRANGE/023 in g_zaya_commit, fixed)
