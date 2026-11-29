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
import re, sys
p = sys.argv[1]; s = open(p).read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:80], s.count(a))
    s = s.replace(a, b)

# 1. flag
rep('MOE = CFG.get("moe")                      # MoE FFN',
    'ZAYA = CFG.get("arch") == "zaya"           # ZAYA1: CCA attention + MLP-router top-1 MoE (private kit gen_zaya.py)\nMOE = CFG.get("moe")                      # MoE FFN')
# 2. NVAL
m = re.search(r'\nNVAL = \{"%nQH".*\n', s); assert m
s = s[:m.end()] + 'if ZAYA:\n    NVAL.update({"%nRH": CFG["zaya"]["router_hidden"], "%nE1": CFG["zaya"]["experts"] + 1, "%nV1": KVH * D // 2})\n' + s[m.end():]
# 3. allocations (before the MoE part of the prologue)
rep('    if MOE:   # its own part: the MTP drafter programs reuse the prologue',
    '''    if ZAYA:
        RH, E1, V1 = CFG["zaya"]["router_hidden"], CFG["zaya"]["experts"] + 1, KVH * D // 2
        L_.append(f"""  %nRH = index.constant {RH} : index
  %nE1 = index.constant {E1} : index
  %nV1 = index.constant {V1} : index
  %zq = buffer.alloca<global> align(256) %q_size : buffer
  %zk = buffer.alloca<global> align(256) %kv_size : buffer
  %zhp = buffer.alloca<global> align(256) %x_size : buffer
  %zv_bytes = index.constant {V1 * 4} : offset
  %zv_size = index.scale %t, %zv_bytes : index, offset -> offset
  %zv1 = buffer.alloca<global> align(256) %zv_size : buffer
  %zv2 = buffer.alloca<global> align(256) %zv_size : buffer
  %zr_bytes = index.constant {RH * 4} : offset
  %zr_size = index.scale %t, %zr_bytes : index, offset -> offset
  %zr = buffer.alloca<global> align(256) %zr_size : buffer
  %zrp = buffer.alloca<global> align(256) %zr_size : buffer
  %zz = buffer.alloca<global> align(256) %zr_size : buffer
  %zz1 = buffer.alloca<global> align(256) %zr_size : buffer
  %zz2 = buffer.alloca<global> align(256) %zr_size : buffer
  %zlg_bytes = index.constant {E1 * 4} : offset
  %zlg_size = index.scale %t, %zlg_bytes : index, offset -> offset
  %zlg = buffer.alloca<global> align(256) %zlg_size : buffer
""")
    if MOE:   # its own part: the MTP drafter programs reuse the prologue''')
# 4. input scale after the embedding (same part as g_embed)
a = '  %output_norm = command.parameter %weights, "output_norm.weight" : view<{H}xf32>\n""")\n'
rep(a, a + '''    if ZAYA:
        L_[-1] += f"""  %zis_b = command.parameter %weights, "input_hidden_states_scale.bias" : view<{H}xf32>
  %zis_w = command.parameter %weights, "input_hidden_states_scale.weight" : view<{H}xf32>
  kernel.launch @g_zaya_in_scale[%t](%t, %x, %zis_b, %zis_w, %first_norm, %h) : [index](index, buffer, view<{H}xf32>, view<{H}xf32>, view<{H}xf32>, buffer)
"""
''')
# 5. the ZAYA layer body
rep('''    def layer_text(i, ordinal=None, last_norm=None, kind_note=None):
        """Text of trunk layer i (tensors blk.i.*).''', '''    def zaya_layer_text(i, last_norm=None):
        """ZAYA1 layer i: CCA attention (gen_zaya g_zaya_prev_h / g_zaya_cca / g_zaya_commit around the starter's
        rope store + attention), learned residual combine, MLP router (g_zaya_r_mix / bias_gelu / pick) feeding the
        starter's fused gate_up experts (their own router launches removed), learned residual combine."""
        b = f"blk.{i}."
        NQK, RH, E1 = (QH + KVH) * D, CFG["zaya"]["router_hidden"], CFG["zaya"]["experts"] + 1
        tb = lambda n: tensor_bytes(b + n)
        P = lambda var, n, ty=None: f'  %{var}_{i} = command.parameter %weights, "{b}{n}" : {ty or f"view<{tb(n)}xi8>"}\\n'
        fv = lambda n: f"view<{n}xf32>"
        fm = lambda n: fmt_of(b + n)
        T = [f"  // ---- layer {i} (zaya: CCA attention + top-1 MoE)\\n  scf.if %gemm {{\\n    kernel.launch @g_row_scale_f16[%t](%t, %nH, %h, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)\\n  }}\\n",
             f"  %layer_{i} = index.constant {i} : index\\n  %sliding_{i} = scalar.constant 0 : i32\\n  %rope_{i} = scalar.constant 1 : i32\\n"]
        T += [P("wq", "attn_q.weight"), P("wk", "attn_k.weight"), P("wo", "attn_output.weight"),
              P("vp1", "cca_val_proj1.weight"), P("vp2", "cca_val_proj2.weight"),
              P("dw", "ssm_conv1d.weight", fv(2 * NQK)), P("dwb", "ssm_conv1d.bias", fv(NQK)),
              P("grp", "cca_conv_grp.weight", f"view<{2 * NQK * D}xf16>"), P("grpb", "cca_conv_grp.bias", fv(NQK)),
              P("ks", "cca_k_scale.weight", fv(KVH)), P("pan", "post_attention_norm.weight", fv(H))]
        for v, n in (("hsb", "res_scale_hs.bias"), ("hsw", "res_scale_hs.weight"), ("rsb", "res_scale_res.bias"),
                     ("rsw", "res_scale_res.weight"), ("hmb", "res_scale_hs_mlp.bias"), ("hmw", "res_scale_hs_mlp.weight"),
                     ("rmb", "res_scale_res_mlp.bias"), ("rmw", "res_scale_res_mlp.weight")):
            T.append(P(v, n, fv(H)))
        T += [P("gi", "ffn_gate_inp.weight"), P("gib", "ffn_gate_inp.bias", fv(RH)), P("fn", "ffn_norm.weight", fv(RH)),
              P("g1", "ffn_gate.weight"), P("g1b", "ffn_gate.bias", fv(RH)), P("m2", "zaya_router_mlp2.weight"),
              P("m2b", "zaya_router_mlp2.bias", fv(RH)), P("m4", "zaya_router_mlp4.weight"),
              P("rbias", "zaya_router_biases.weight", fv(E1))]
        eda = b + "zaya_router_eda.weight" in TENS
        if eda:
            T.append(P("eda", "zaya_router_eda.weight", fv(RH)))
        S4 = "(index, index, index, buffer, buffer, buffer, buffer"
        T.append("  " + lin(fm("attn_q.weight"), "%h", "%s_h", f"%wq_{i}", tb("attn_q.weight"), "%q", "%nH", "%nQ", H) + "\\n")
        T.append("  " + lin(fm("attn_k.weight"), "%h", "%s_h", f"%wk_{i}", tb("attn_k.weight"), "%k", "%nH", "%nKV", H) + "\\n")
        T.append("  " + lin_mv(fm("cca_val_proj1.weight"), "%h", f"%vp1_{i}", tb("cca_val_proj1.weight"), "%zv1", "%nV1", H) + "\\n")
        T.append(f"  kernel.launch @g_zaya_prev_h[%t, %c1](%t, %spans, %layer_{i}, %metadata, %info, %origins, %arena, %h, %zhp) : [index, index]{S4}, buffer, buffer)\\n")
        T.append("  " + lin_mv(fm("cca_val_proj2.weight"), "%zhp", f"%vp2_{i}", tb("cca_val_proj2.weight"), "%zv2", "%nV1", H) + "\\n")
        T.append(f"  kernel.launch @g_zaya_cca[%t, %c1](%t, %spans, %layer_{i}, %metadata, %info, %origins, %arena, %q, %k, %zv1, %zv2, %dw_{i}, %dwb_{i}, %grp_{i}, %grpb_{i}, %ks_{i}, %zq, %zk, %v) : [index, index]{S4}, buffer, buffer, buffer, buffer, {fv(2 * NQK)}, {fv(NQK)}, view<{2 * NQK * D}xf16>, {fv(NQK)}, {fv(KVH)}, buffer, buffer, buffer)\\n")
        T.append(f"  kernel.launch @g_zaya_commit[%spans, %c1](%t, %spans, %layer_{i}, %metadata, %origins, %arena, %q, %k, %h) : [index, index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer)\\n")
        T.append(f"""  kernel.launch @g_qk_rope_store[%t](%t, %layer_{i}, %rope_{i}, %context, %pool, %zq, %zk, %v, %no_norm, %no_norm, %info, %origins, %arena) : [index](index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  scf.if %gemm {{
    kernel.launch @g_attention_flash2[%t](%t, %layer_{i}, %sliding_{i}, %context, %pool, %zq, %zq, %info, %flash_tiles, %origins, %arena, %o) : [index](index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
    kernel.launch @g16_attention_split_listed[%fallback_count](%t, %fallback_list, %layer_{i}, %sliding_{i}, %context, %pool, %zq, %info, %origins, %arena, %pacc, %pml) : [buffer](index, buffer, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
    kernel.launch @g16_attention_combine_listed[%fallback_count](%t, %fallback_list, %sliding_{i}, %info, %pacc, %pml, %zq, %o) : [buffer](index, buffer, i32, buffer, buffer, buffer, buffer, buffer)
  }} else {{
    kernel.launch @g_attention_split[%t](%t, %layer_{i}, %sliding_{i}, %context, %pool, %zq, %info, %origins, %arena, %pacc, %pml) : [index](index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
    kernel.launch @g_attention_combine[%t](%t, %sliding_{i}, %info, %pacc, %pml, %zq, %o) : [index](index, i32, buffer, buffer, buffer, buffer, buffer)
  }}
  scf.if %gemm {{
    kernel.launch @g_row_scale_f16[%t](%t, %nQ, %o, %s_o, %o16) : [index](index, index, buffer, buffer, buffer)
  }}
""")
        T.append("  " + lin(fm("attn_output.weight"), "%o", "%s_o", f"%wo_{i}", tb("attn_output.weight"), "%y", "%nQ", "%nH", QD) + "\\n")
        RN = f"[index](index, buffer, {fv(H)}, {fv(H)}, buffer, {fv(H)}, {fv(H)}, {fv(H)}, buffer)"
        T.append(f"  kernel.launch @g_zaya_res_norm[%t](%t, %y, %hsb_{i}, %hsw_{i}, %x, %rsb_{i}, %rsw_{i}, %pan_{i}, %h) : {RN}\\n")
        T.append(f"  scf.if %gemm {{\\n    kernel.launch @g_row_scale_f16[%t](%t, %nH, %h, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)\\n  }}\\n")
        T.append("  " + lin_mv(fm("ffn_gate_inp.weight"), "%h", f"%gi_{i}", tb("ffn_gate_inp.weight"), "%zr", "%nRH", H) + "\\n")
        if eda:
            T.append(f"  kernel.launch @g_zaya_r_mix[%t](%t, %zr, %gib_{i}, %eda_{i}, %zrp, %fn_{i}, %zz) : [index](index, buffer, {fv(RH)}, {fv(RH)}, buffer, {fv(RH)}, buffer)\\n")
        else:
            T.append(f"  kernel.launch @g_zaya_r_mix0[%t](%t, %zr, %gib_{i}, %zrp, %fn_{i}, %zz) : [index](index, buffer, {fv(RH)}, buffer, {fv(RH)}, buffer)\\n")
        T.append("  " + lin_mv(fm("ffn_gate.weight"), "%zz", f"%g1_{i}", tb("ffn_gate.weight"), "%zz1", "%nRH", RH) + "\\n")
        T.append(f"  kernel.launch @g_zaya_bias_gelu[%t](%t, %zz1, %g1b_{i}) : [index](index, buffer, {fv(RH)})\\n")
        T.append("  " + lin_mv(fm("zaya_router_mlp2.weight"), "%zz1", f"%m2_{i}", tb("zaya_router_mlp2.weight"), "%zz2", "%nRH", RH) + "\\n")
        T.append(f"  kernel.launch @g_zaya_bias_gelu[%t](%t, %zz2, %m2b_{i}) : [index](index, buffer, {fv(RH)})\\n")
        T.append("  " + lin_mv(fm("zaya_router_mlp4.weight"), "%zz2", f"%m4_{i}", tb("zaya_router_mlp4.weight"), "%zlg", "%nE1", RH) + "\\n")
        T.append(f"  kernel.launch @g_zaya_pick[%t](%t, %zlg, %rbias_{i}, %ids, %wts) : [index](index, buffer, {fv(E1)}, buffer, buffer)\\n")
        moe = moe_routed(i, b)
        moe = re.sub(r"  %router_\\d+ = command\\.parameter[^\\n]*\\n", "", moe)
        moe = re.sub(r"[ ]*kernel\\.launch @g_moe_route(_tr_live)?\\[[^\\n]*\\n", "", moe)
        assert "g_moe_route" not in moe and "%router_" not in moe, "zaya: the expert text changed"
        T.append(moe)
        nn = last_norm or ("%output_norm" if i == L - 1 else f"%next_norm_{i}")
        if nn == f"%next_norm_{i}":
            T.append(f'  %next_norm_{i} = command.parameter %weights, "blk.{i + 1}.attn_norm.weight" : {fv(H)}\\n')
        T.append(f"  kernel.launch @g_zaya_res_norm[%t](%t, %y, %hmb_{i}, %hmw_{i}, %x, %rmb_{i}, %rmw_{i}, {nn}, %h) : {RN}\\n")
        return "".join(T)

    def layer_text(i, ordinal=None, last_norm=None, kind_note=None):
        """Text of trunk layer i (tensors blk.i.*).''')
rep('''        last_norm names the norm applied to its output (default: next layer's attn_norm / output_norm)."""
        b = f"blk.{i}."''', '''        last_norm names the norm applied to its output (default: next layer's attn_norm / output_norm)."""
        if ZAYA:
            return zaya_layer_text(i, last_norm)
        b = f"blk.{i}."''')
# 6. kernels
rep('''    if MOE:
        import importlib.util
        _spec = importlib.util.spec_from_file_location("gen_gemm_mod"''', '''    if ZAYA:
        from gen_zaya import kernels as zaya_kernels
        parts.append(zaya_kernels(CFG, with_slot=not RECUR))
    if MOE:
        import importlib.util
        _spec = importlib.util.spec_from_file_location("gen_gemm_mod"''')
if "\nimport re\n" not in s[:5000]:
    s = s.replace("\nimport os\n", "\nimport os\nimport re\n", 1)
open(p, "w").write(s)
print("patched")
