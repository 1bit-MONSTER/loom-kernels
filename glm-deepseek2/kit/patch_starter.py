#!/usr/bin/env python3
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
"""engine#3221: patch a copy of the loom-port-llm starter (loom-skills @618f89e1) for deepseek2 / GLM-4.7-Flash
absorbed MLA. Every edit is anchor-checked (each anchor must occur exactly once). usage: patch_starter.py STARTER_DIR

gen_llm.py   MLA = cfg["mla"]: POS_BYTES from mla.kv_row_values (288 -> 576 B per position per plane); the starter's
             own attention / rope / flash kernels are not generated (FALLBACK list kernel kept: the prologue uses it);
             each layer's attention is mla_layer() (q_a -> norm -> q_b ; kv_a -> norm + rope ; absorb ; paged store ;
             split + combine ; v_b ; attn_output, the plain projections = the starter's lin()) and the FFN / MoE
             is the starter's own; gen_mla.py kernels appended. LIVE_ROW_SKIP off by default under MLA (its rewrite
             is untested on the MLA kernels).
build.py     pos_bytes = 2 * mla.kv_row_values.
inspect_gguf.py  deepseek2: cfg["mla"] from the GGUF keys.
"""
import os
import sys

D = sys.argv[1]


def edit(path, pairs):
    p = os.path.join(D, path)
    s = open(p).read()
    for a, b in pairs:
        n = s.count(a)
        assert n == 1, f"{path}: anchor found {n}x: {a[:90]!r}"
        s = s.replace(a, b)
    open(p, "w").write(s)


MLA_LAYER = r'''

def mla_layer(i, b, nm, sz, par):
    """deepseek2 absorbed-MLA attention of layer i (private kit gen_mla.py): h -> y (attn_output), paged KV rows."""
    M = MLA
    QA, QB, VO = M["q_lora"], QH * (M["nope"] + M["rope"]), QH * M["v"]
    T = [par("wqa", "attn_q_a"), par("nqa", "attn_q_a_norm", f"view<{QA}xf32>"), par("wqb", "attn_q_b"),
         par("wkv", "attn_kv_a_mqa"), par("nkv", "attn_kv_a_norm", f"view<{M['kv_lora']}xf32>"),
         par("wkb", "attn_k_b"), par("wvb", "attn_v_b"), par("wo", "attn_output")]
    vt = lambda n: f"view<{sz(n)}xi8>"
    T.append("  " + lin(fmt_of(nm("attn_q_a")), "%h", "%s_h", f"%wqa_{i}", sz("attn_q_a"), "%mqa", "%nH", "%nQA", H) + "\n")
    T.append(f"  kernel.launch @g_mla_qa_norm[%t](%t, %mqa, %nqa_{i}, %mqan) : [index](index, buffer, view<{QA}xf32>, buffer)\n")
    T.append(f"  scf.if %gemm {{\n    kernel.launch @g_row_scale_f16[%t](%t, %nQA, %mqan, %s_mq, %mqan16) : [index](index, index, buffer, buffer, buffer)\n  }}\n")
    T.append("  " + lin(fmt_of(nm("attn_q_b")), "%mqan", "%s_mq", f"%wqb_{i}", sz("attn_q_b"), "%mqb", "%nQA", "%nQB", QA) + "\n")
    T.append("  " + lin(fmt_of(nm("attn_kv_a_mqa")), "%h", "%s_h", f"%wkv_{i}", sz("attn_kv_a_mqa"), "%k", "%nH", "%nKV", H) + "\n")
    T.append(f"""  kernel.launch @g_mla_kv_prep[%t](%t, %k, %nkv_{i}, %info, %mckv, %mkpe) : [index](index, buffer, view<{M['kv_lora']}xf32>, buffer, buffer, buffer)
  kernel.launch @g_mla_q_prep[%t](%t, %mqb, %info, %q) : [index](index, buffer, buffer, buffer)
  kernel.launch @g_mla_absorb[%t](%t, %mqb, %wkb_{i}, %q) : [index](index, buffer, {vt("attn_k_b")}, buffer)
  kernel.launch @g_mla_store[%t](%t, %layer_{i}, %context, %pool, %mckv, %mkpe, %info, %origins, %arena) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer)
  kernel.launch @g_mla_attention_split[%t](%t, %layer_{i}, %context, %pool, %q, %info, %origins, %arena, %pacc, %pml) : [index](index, index, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.launch @g_mla_attention_combine[%t](%t, %info, %pacc, %pml, %mol) : [index](index, buffer, buffer, buffer, buffer)
  kernel.launch @g_mla_vb[%t](%t, %mol, %wvb_{i}, %o) : [index](index, buffer, {vt("attn_v_b")}, buffer)
  scf.if %gemm {{
    kernel.launch @g_row_scale_f16[%t](%t, %nVO, %o, %s_o, %o16) : [index](index, index, buffer, buffer, buffer)
  }}
""")
    T.append("  " + lin(fmt_of(nm("attn_output")), "%o", "%s_o", f"%wo_{i}", sz("attn_output"), "%y", "%nVO", "%nH", VO) + "\n")
    return "".join(T)

'''

MLA_ALLOC = r'''    if MLA:
        QA, QB, VO, LAT = MLA["q_lora"], QH * (MLA["nope"] + MLA["rope"]), QH * MLA["v"], MLA["kv_lora"]
        L_.append(f"""  %nQA = index.constant {QA} : index
  %nQB = index.constant {QB} : index
  %nVO = index.constant {VO} : index
  %mqa_bytes = index.constant {QA * 4} : offset
  %mqa_size = index.scale %t, %mqa_bytes : index, offset -> offset
  %mqa = buffer.alloca<global> align(256) %mqa_size : buffer
  %mqan = buffer.alloca<global> align(256) %mqa_size : buffer
  %mqa16_bytes = index.constant {QA * 2} : offset
  %mqa16_size = index.scale %t, %mqa16_bytes : index, offset -> offset
  %mqan16 = buffer.alloca<global> align(256) %mqa16_size : buffer
  %s_mq = buffer.alloca<global> align(256) %scale_size : buffer
  %mqb_bytes = index.constant {QB * 4} : offset
  %mqb_size = index.scale %t, %mqb_bytes : index, offset -> offset
  %mqb = buffer.alloca<global> align(256) %mqb_size : buffer
  %mckv_bytes = index.constant {LAT * 4} : offset
  %mckv_size = index.scale %t, %mckv_bytes : index, offset -> offset
  %mckv = buffer.alloca<global> align(256) %mckv_size : buffer
  %mkpe_bytes = index.constant {MLA["rope"] * 4} : offset
  %mkpe_size = index.scale %t, %mkpe_bytes : index, offset -> offset
  %mkpe = buffer.alloca<global> align(256) %mkpe_size : buffer
  %mol_bytes = index.constant {QH * LAT * 4} : offset
  %mol_size = index.scale %t, %mol_bytes : index, offset -> offset
  %mol = buffer.alloca<global> align(256) %mol_size : buffer
""")
'''

edit("gen_llm.py", [
    ('QH, KVH, D = CFG["heads"], CFG["kv_heads"], CFG["head_dim"]\n',
     'QH, KVH, D = CFG["heads"], CFG["kv_heads"], CFG["head_dim"]\n'
     'MLA = CFG.get("mla")                      # deepseek2 absorbed MLA (private kit gen_mla.py): D = the 576-wide cache row\n'
     'if MLA:\n    os.environ.setdefault("LIVE_ROW_SKIP", "0")\n'),
    ('NO_FLASH = os.environ.get("NO_FLASH2") == "1"\n', 'NO_FLASH = os.environ.get("NO_FLASH2") == "1" or bool(MLA)\n'),
    ('assert D in (64, 128, 256), ', 'assert MLA or D in (64, 128, 256), '),
    ('assert QH % KVH == 0 and G <= 16, ', 'assert QH % KVH == 0 and (MLA or G <= 16), '),
    ('POS_BYTES = KVH * D * 2 ', 'POS_BYTES = 2 * MLA["kv_row_values"] if MLA else KVH * D * 2 '),
    ('NVAL.update({f"%nQ{h}": h * D for h in NARROW} | {f"%nQH{h}": h for h in NARROW})',
     'if MLA:\n    NVAL.update({"%nQA": MLA["q_lora"], "%nQB": QH * (MLA["nope"] + MLA["rope"]), "%nVO": QH * MLA["v"]})\n'
     'NVAL.update({f"%nQ{h}": h * D for h in NARROW} | {f"%nQH{h}": h for h in NARROW})'),
    ('\ndef gdn_layer(i, b, nm, sz, par):', MLA_LAYER + '\ndef gdn_layer(i, b, nm, sz, par):'),
    ('    if not QK_NORM:\n        L_.append("  %no_norm = buffer.alloca<global> align(256) %row_bytes : buffer\\n")\n',
     '    if not QK_NORM:\n        L_.append("  %no_norm = buffer.alloca<global> align(256) %row_bytes : buffer\\n")\n' + MLA_ALLOC),
    ('        last_norm names the norm applied to its output (default: next layer\'s attn_norm / output_norm)."""\n',
     '        last_norm names the norm applied to its output (default: next layer\'s attn_norm / output_norm)."""\n'
     '        RECUR_ = RECUR | (set(range(L)) if MLA else set())   # MLA: the starter\'s attention branches are skipped\n'),
    ('            T.append(gdn_layer(i, b, nm, sz, par))\n',
     '            T.append(mla_layer(i, b, nm, sz, par) if MLA else gdn_layer(i, b, nm, sz, par))\n'),
    ('    parts += [NORMS, ROW_SCALE, qk_rope(), attention()',
     '    parts += [NORMS, ROW_SCALE] + ([FALLBACK, __import__("gen_mla").kernels(scale=MLA["scale"], eps=EPS)] if MLA else [qk_rope(), attention()'),
    ('if NO_FLASH else attention(),\n              head(),', 'if NO_FLASH else attention()]) + [\n              head(),'),
])

# inside layer_text only: RECUR -> RECUR_ (the MLA layers take the recurrent branches' "no starter attention" paths)
p = os.path.join(D, "gen_llm.py")
s = open(p).read()
a = s.index("    def layer_text(i, ordinal=None, last_norm=None, kind_note=None):")
e = s.index("    MODEL_PARTS.update(layer_text=layer_text", a)
body = s[a:e]
n = body.count(" in RECUR")
body = body.replace(" in RECUR_", " in @@R@@").replace(" in RECUR", " in RECUR_").replace(" in @@R@@", " in RECUR_")
assert n >= 12, f"layer_text: only {n} RECUR tests"
s = s[:a] + body + s[e:]
open(p, "w").write(s)

edit("build.py", [
    ('pos_bytes = 2 * max(cfg["kv_heads"] * (cfg.get("head_dim_swa") or cfg["head_dim"]),\n'
     '                    (cfg.get("kv_heads_global") or cfg["kv_heads"]) * cfg["head_dim"])\n',
     'pos_bytes = 2 * max(cfg["kv_heads"] * (cfg.get("head_dim_swa") or cfg["head_dim"]),\n'
     '                    (cfg.get("kv_heads_global") or cfg["kv_heads"]) * cfg["head_dim"])\n'
     'if cfg.get("mla"):   # deepseek2 MLA: one 576-value row per position split over the K and V planes (private glm kit)\n'
     '    pos_bytes = 2 * cfg["mla"]["kv_row_values"]\n'),
])

edit("inspect_gguf.py", [
    ('fmts = sorted({v["type"] for k, v in tensors.items() if k.endswith(".weight") and len(v["shape"]) == 2})\n',
     'fmts = sorted({v["type"] for k, v in tensors.items() if k.endswith(".weight") and len(v["shape"]) == 2})\n'
     '# deepseek2 (GLM-4.7-Flash): absorbed MLA, private glm kit gen_mla.py. Cache row = kv_lora + rope values, split\n'
     '# half and half over the starter\'s K and V planes; softmax scale 1/sqrt(key_length_mla) (no rope scaling keys).\n'
     'if arch == "deepseek2":\n'
     '    _kl, _rd = A("attention.kv_lora_rank"), A("rope.dimension_count")\n'
     '    _kmla = A("attention.key_length_mla")\n'
     '    cfg["mla"] = {"q_lora": A("attention.q_lora_rank"), "kv_lora": _kl, "rope": _rd, "nope": _kmla - _rd,\n'
     '                  "v": A("attention.value_length_mla"), "kv_row_values": (_kl + _rd) // 2, "scale": _kmla ** -0.5}\n'
     '    assert (_kl, _rd, cfg["heads"]) == (512, 64, 20), "gen_mla.py is written for kv_lora 512, rope 64, 20 heads"\n'),
])
print("patched", D)
