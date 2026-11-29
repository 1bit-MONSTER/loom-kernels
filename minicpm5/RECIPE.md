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
# MiniCPM5-1B Loom package: reproducible recipe (cl-loom, engine#3320, 2026-11-22)
- GGUF: OpenBMB/MiniCPM5-1B-GGUF @ 3d55fac8, MiniCPM5-1B-Q4_K_M.gguf sha256 81b64d05a23b17b3... (= models/pins.json:1312)
- tokenizer.json: openbmb/MiniCPM5-1B @ main ac83f813, git blob ec0bf9a3 (9 894 271 B)
- starter: loom-fun/loom-skills @ 618f89e1 (clean), skills/loom-port-llm/starter
- python: ~/venvs/cl-loom-hrxloom (hrx-loom 0.2.0 wheel, gguf, numpy, jinja2)
1. python -I $K/inspect_gguf.py MiniCPM5-1B-Q4_K_M.gguf cfg.json   (chat block not derivable: XML tool calls)
2. cfg.json["chat"] = chat-block.json["chat"]   (hand-written, plain chat only, tools not modelled)
3. python -I $K/build.py cfg.json pkg --tokenizer tokenizer.json --model-id minicpm5-1b
Result vs the 11-21 scratch build: model.json, weights.loom, tokenizer.json, control/prepare/service/storage.loom
byte-identical; llm_config.json differs only in the gguf path + provenance (skills_commit), llm.loom only in a comment.
serve: --memory_bytes=9000000000

## v2 (16:30 AST): the v1 chat block was wrong
- v1 (and the 11-21 scratch package) had chat.bos "" -> no BOS -> garbage on gfx1201 (0/8 vs CPU; e.g. "What is the answer to the question..." loops).
  The GGUF template starts with "<s>" (id 0). Kernels were never the problem: starter kernel tests 65/65 on gfx1201.
- v1 also had thinking "never"; the template toggles (<think>\n on, <think>\n\n</think>\n\n off).
- v2 chat block = chat-block-v2.json (bos "<s>", thinking toggle, default on like llama.cpp). Loom input_tokens == llama.cpp
  apply-template+tokenize: 29/29 (thinking off), 27/27 (on). Build: cfg-bos-think.json -> pkg-v2 (full context).
