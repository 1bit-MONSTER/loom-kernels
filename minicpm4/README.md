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
# MiniCPM4-8B (engine#3321): what a Loom port needs

GGUF openbmb/MiniCPM4-8B-GGUF @ 5e4751f5, MiniCPM4-8B-Q4_K_M.gguf sha256 80b99ec4… (ryzen ~/tmp-cl-loom/minicpm4).
llama.cpp semantics = the Granite graph: embedding x 12, every attention/FFN output x residual_scale 0.2475 before the
residual add, logits / 16, and longrope frequency factors (rope_factors_short == _long, 0.998..31.02, θ_i / factor_i).
The starter has embed_scale and logit_scale, but no residual scale (fused add-norm kernels) and no rope factors.
The patches go in ../starter-patches/.

## Status (2026-11-22)
- starter-patches/0001-*.patch (against loom-skills 618f89e1): the inspector maps minicpm (norm rope, embed 12, residual 0.2475,
  logit 1/16, rope_factors_short -> rope_freq_factors, which the generator already supported via freq_factor());
  gen_llm multiplies the residual in g_post_add_norm. Generated program checked: 6 residual multiplies, 64-run factor chain, escale 12.
- The chat block derives automatically (ChatML, thinking never); every chat probe is exact except tools (not modelled).
- Package (32k ctx, sha 80b99ec4 GGUF) on strixhalo /data/dev/cl-loom/cards/minicpm4-8b; gate row in progress.
