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
# GLM-4.7-Flash (deepseek2) -> loom-serve package: port plan (engine#3221, cl-loom, 2026-11-23)

Route: AMD loom-skills `loom-port-llm` new-arch playbook, kit pattern as `zaya1/kit` (a generator module + a starter
patch), kit lives HERE (private). Pinned bytes: unsloth/GLM-4.7-Flash-GGUF@0d32489e `GLM-4.7-Flash-Q4_K_M.gguf`
(18,312,339,808 B, sha256 29837ed2...) = models/pins.json; local copy ~/tmp-cl-loom/models/glm47/.

## What the starter's inspector derives (inspect_gguf.py, unmodified)
arch deepseek2, L 47, H 2048, 20 q heads / 1 kv head, "head_dim" 576 (= kv_lora_rank 512 + rope 64), vocab 154,880,
context 202,752, rope theta 1e6 on 64 dims, eps 1e-5, untied head.
MoE: 64 experts, top-4, expert ffn 1536, shared expert ffn 1536, leading_dense 1, gating 2 (sigmoid), normalised
weights, scale 1.8, exp_probs_b bias. Dense layer 0 ffn 10240.
Blocked on: head_dim 576 (starter attention supports 64/128/256 only) and no chat block (template default system
block '<sop>' not derivable).

## The two halves
1. **FFN / MoE: the starter's own kernels.** Its moe_routed() already covers sigmoid gating + probs bias + normalised
   weights + scale + shared experts + leading dense layers (Qwen3.5-MoE / gpt-oss era). Expected to need config only;
   proven against the real bytes separately (test_moe_real.py 9/9 on blocks 1/23/46 is OUR kernels, not the starter's;
   the starter's must be checked with its own kernel tests at these shapes).
2. **Attention: absorbed MLA, our kernels** (mla_absorbed_attn_f32.loom, proven 17/17 + real-bytes 18/18 on gfx1201 +
   gfx1151). Per layer: q_a (2048->768, Q4_K) -> q_a_norm -> q_b (768->20x256: 192 nope + 64 rope) ; kv_a_mqa
   (2048->576: 512 latent + 64 rope) -> kv_a_norm on the 512 ; rope(64) on q_pe and k_pe ; q_nope absorbed through
   k_b (20 x 192 -> 512 per head) ; scores = q_lat . c_kv + q_pe . k_pe over the cache ; out_lat = P . c_kv ; out per
   head through v_b (512 -> 256) ; attn_output (20x256 -> 2048).
   **The cache is the new part:** one 576-wide row per token per layer (latent + k_pe), single "kv head", which must
   live in the runtime's paged KV pool (the starter's KV store/attention kernels page it, at D <= 256). Two options:
   (a) a ZAYA-style recurrent slot is wrong (unbounded length); (b) write the MLA rows through the pool's page table
   with our own store + paged attention kernels (gen_mla.py), reusing the starter's page/info protocol
   (g_qk_rope_store's addressing) at row width 576 and 1 kv head. -> (b).

## KV layout decision (read from the starter, 23 Nov)
The starter's paged KV (gen_llm.py COMMON `g_kv_offset`): per layer two planes (K then V), `POS_BYTES = KVH x D x 2`
bytes per position, 16-position pages mapped per session row through `origins` records. One MLA cache row is 576 f16
values (512 latent `c_kv` after kv_a_norm + 64 roped `k_pe`). Using D = 576 would size both planes at 576 and leave the
V plane unused (11 GB wasted at the 202,752-token native context). **Decision:** split the row across the two planes,
288 values each: K plane = c_kv[0:288], V plane = c_kv[288:512] ++ k_pe[0:64]. Then POS_BYTES = 576 B, no waste,
47 layers x 2 x 576 B = 54 KB per position (11 GB at native context), and the store / attention kernels use the
starter's own `g_kv_offset` unchanged. Starter patch: POS_BYTES from a kit key (`mla.kv_row_values` = 288), and
build.py's pool sizing from the same.
Kernels gen_mla.py must add: a paged store (one row per token, both planes), and paged absorbed attention for decode
(split-K over positions, like the starter's g_attention_split / combine) and for prefill (span + history, causal).

## Corrections from the oracle + GGUF (23 Nov)
- rope is LLAMA_ROPE_TYPE_NORM (interleaved pairs), NOT the neox pairing inspect_gguf.py guessed for an unknown arch;
  theta 1e6 on 64 dims, no rope scaling.
- softmax scale = 1/sqrt(key_length_mla 256) = 1/16 (mscale 1).

## Progress
- kit/gen_mla.py: g_mla_store (row split 288/288 over the K/V planes), g_mla_attention_split (20 waves = 20 heads, 9
  dims per lane per plane, subgroup reduce per position, online softmax, <= 16 splits of ~32 keys),
  g_mla_attention_combine (latent 512 per head). Compiles with hrx-loom 0.2.0 and 0.3.0 (gfx1151).
- kit/test_mla_paged.py: 100 tokens stored through a SHUFFLED page map (8 pages, pool 160), then causal attention for
  every token (up to 4 splits): **PASS on gfx1201** vs f64 over the f16-rounded rows (atol 2e-4, rtol 2e-3).
- gen_mla.py chain kernels: g_mla_qa_norm (768), g_mla_kv_prep (kv_a_norm on c_kv + rope NORM on k_pe, Cody-Waite
  reduced), g_mla_q_prep (rope NORM on q_pe -> qcat[512:576]), g_mla_absorb (k_b raw Q8_0, per head 192 -> 512),
  g_mla_vb (v_b raw Q8_0, per head 512 -> 256). One lane per output (correctness first). Compile on 0.3.0 (gfx1151).
- kit/test_mla_chain.py: block 1's REAL k_b / v_b / norm bytes, 40 tokens, the whole chain qa_norm -> kv_prep ->
  q_prep -> absorb -> store (shuffled pages) -> split -> combine -> v_b vs f64 numpy: **5/5 expectations PASS on
  gfx1201** (q_a norm, c_kv, k_pe, qcat, attn_in). q_a / q_b / kv_a / attn_output stay the starter's own matvecs.
- kit/patch_starter.py + chat-block.json: package builds (17.1 GiB weights, 54 KB KV per position), chat block verifies
  12/12 exact, offline 0.3.0 compile of all 84 gfx1151 kernels rc 0. Next: serve registration + smoke on the box.

## Proof order
1. kit: gen_mla.py (q path, kv path + paged store, paged absorbed attention decode + prefill, v_b + output), starter
   patch (deepseek2 layer body; KV row width 576 x 1 head in build.py's pool sizing), chat block by hand + chat_probe
   --verify.
2. kernel tests on the real bytes vs mla_absorbed_oracle.py (paged, multi-token spans, resumed context).
3. package registers on hrx-loom 0.3.0 (offline 0.3.0 loom-compile sweep first: it catches SUBRANGE classes);
   smoke vs the CPU arbiter's text.
4. #3158 rows (accuracy with the near-tie rule; CPU arbiter on the box: 18.3 GB > ryzen's 16 GB cap).
Card path: private kit -> same open question as ZAYA (#3385).
