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
"""engine#3221: emits the K-quant projection kernels (Loom text) to stdout.

For each format in (q4_k, q5_k, q6_k) two kernels with the mla_head_project_f32 contract (config heads/in/out/x_stride/
y_stride, w = the GGUF tensor's raw bytes):
  mla_head_project_<fmt>_f32(x, w, y)           matrix = workgroup y            (per-head weights, or heads=1)
  mla_expert_project_<fmt>_f32(x, w, ids, y)    matrix = ids[workgroup y] (i32) (routed experts; x/y still indexed by
                                                 the slot, so gate/up use x_stride 0 and down uses x_stride = ffn width)
Dequantisation follows ggml's dequantize_row_q{4,5,6}_K; every loop whose scale index would be dynamic is unrolled so the
scale byte indices are constants. Serial per superblock: correctness first.
"""
import re

L = []
e = L.append
FMT = {"q4_k": 144, "q5_k": 176, "q6_k": 210}


def u8(name, at):
    e(f"    %{name}_i8 = view.load %w8[{at}] : view<[%w_bytes]xi8> -> i8")
    e(f"    %{name} = scalar.extui %{name}_i8 : i8 to i32")


def k4_scale_min(j, tag):
    """ggml get_scale_min_k4(j) over the 12 scale bytes at %sc0 -> %dd_<tag> = d*sc, %mm_<tag> = dmin*m (f32)."""
    def byte(k, name):
        e(f"    %{name}_at = index.add %sc0, %c{k} : index")
        u8(name, f"%{name}_at")
    if j < 4:
        byte(j, f"bs_{tag}"); byte(j + 4, f"bm_{tag}")
        e(f"    %sci_{tag} = scalar.andi %bs_{tag}, %i63 : i32")
        e(f"    %mni_{tag} = scalar.andi %bm_{tag}, %i63 : i32")
    else:
        byte(j + 4, f"b4_{tag}"); byte(j - 4, f"bl_{tag}"); byte(j, f"bj_{tag}")
        e(f"    %lo_{tag} = scalar.andi %b4_{tag}, %i15 : i32")
        e(f"    %hs_{tag} = scalar.shrui %bl_{tag}, %i6 : i32")
        e(f"    %hs4_{tag} = scalar.shli %hs_{tag}, %i4 : i32")
        e(f"    %sci_{tag} = scalar.ori %lo_{tag}, %hs4_{tag} : i32")
        e(f"    %mlo_{tag} = scalar.shrui %b4_{tag}, %i4 : i32")
        e(f"    %mh_{tag} = scalar.shrui %bj_{tag}, %i6 : i32")
        e(f"    %mh4_{tag} = scalar.shli %mh_{tag}, %i4 : i32")
        e(f"    %mni_{tag} = scalar.ori %mlo_{tag}, %mh4_{tag} : i32")
    e(f"    %scf_{tag} = scalar.uitofp %sci_{tag} : i32 to f32")
    e(f"    %mnf_{tag} = scalar.uitofp %mni_{tag} : i32 to f32")
    e(f"    %dd_{tag} = scalar.mulf %d, %scf_{tag} : f32")
    e(f"    %mm_{tag} = scalar.mulf %dmin, %mnf_{tag} : f32")


def body_q45(fmt):
    """Q4_K / Q5_K superblock: f16 d, f16 dmin, 12 scale bytes, [Q5_K: 32 qh bytes], qs nibbles. Pair p covers values
    p*64..p*64+63 from qs[p*32 + l]: low nibble -> p*64 + l (scale 2p), high -> p*64 + 32 + l (scale 2p+1). Q5_K adds
    bit 2p (low) / 2p+1 (high) of qh[l] as +16."""
    e("    %dm_at = index.add %d_at, %c1 : index")
    e("    %dm16 = view.load %w16[%dm_at] : view<[%w_halves]xf16> -> f16")
    e("    %dmin = scalar.extf %dm16 : f16 to f32")
    e("    %sc0 = index.add %sbb, %c4 : index")
    if fmt == "q5_k":
        e("    %qh0 = index.add %sbb, %c16 : index")
        e("    %qs0 = index.add %sbb, %c48 : index")
    else:
        e("    %qs0 = index.add %sbb, %c16 : index")
    prev = "%running"
    for p in range(4):
        k4_scale_min(2 * p, f"a{p}")
        k4_scale_min(2 * p + 1, f"b{p}")
        e(f"    %q_p{p} = index.add %qs0, %c{32 * p} : index")
        e(f"    %x_p{p} = index.add %x_sb, %c{64 * p} : index")
        e(f"    %acc_p{p} = scf.for %l = [%c0 to %c32 step %c1](%pa = {prev} : f32) -> (f32) {{")
        e("      %qa = index.add %q_p" + str(p) + ", %l : index")
        e("      %qi8 = view.load %w8[%qa] : view<[%w_bytes]xi8> -> i8")
        e("      %qi = scalar.extui %qi8 : i8 to i32")
        e("      %lo0 = scalar.andi %qi, %i15 : i32")
        e("      %hi0 = scalar.shrui %qi, %i4 : i32")
        if fmt == "q5_k":
            e("      %hha = index.add %qh0, %l : index")
            e("      %hh8 = view.load %w8[%hha] : view<[%w_bytes]xi8> -> i8")
            e("      %hh = scalar.extui %hh8 : i8 to i32")
            e(f"      %hbl = scalar.shrui %hh, %i{2 * p} : i32")
            e("      %hblo = scalar.andi %hbl, %i1 : i32")
            e("      %hbl16 = scalar.shli %hblo, %i4 : i32")
            e("      %lo = scalar.ori %lo0, %hbl16 : i32")
            e(f"      %hbh = scalar.shrui %hh, %i{2 * p + 1} : i32")
            e("      %hbho = scalar.andi %hbh, %i1 : i32")
            e("      %hbh16 = scalar.shli %hbho, %i4 : i32")
            e("      %hi = scalar.ori %hi0, %hbh16 : i32")
        else:
            e("      %lo = scalar.ori %lo0, %i0 : i32")
            e("      %hi = scalar.ori %hi0, %i0 : i32")
        e(f"""      %lof = scalar.uitofp %lo : i32 to f32
      %hif = scalar.uitofp %hi : i32 to f32
      %xla = index.add %x_p{p}, %l : index
      %xha = index.add %xla, %c32 : index
      %xl = view.load %x_view[%xla] : view<[%n]xf32> -> f32
      %xh = view.load %x_view[%xha] : view<[%n]xf32> -> f32
      %wl0 = scalar.mulf %dd_a{p}, %lof : f32
      %wl = scalar.subf %wl0, %mm_a{p} : f32
      %wh0 = scalar.mulf %dd_b{p}, %hif : f32
      %wh = scalar.subf %wh0, %mm_b{p} : f32
      %t1 = scalar.fmaf %wl, %xl, %pa : f32
      %t2 = scalar.fmaf %wh, %xh, %t1 : f32
      scf.yield %t2 : f32
    }}""")
        prev = f"%acc_p{p}"
    return prev


def body_q6():
    """Q6_K superblock (210 bytes): ql[128], qh[64], int8 scales[16], f16 d at byte 208. Half h (values h*128..+127)
    uses ql[h*64 ..], qh[h*32 ..], scales[h*8 ..]; for l < 32 four values: l, l+32, l+64, l+96 with
    q = (nibble | 2 bits of qh[l] << 4) - 32 and scale index is + {0,2,4,6}, is = l/16 (split into two loops)."""
    prev = "%running"
    for h in range(2):
        for half in range(2):           # is = half (l in [16*half, 16*half+16))
            t = f"h{h}s{half}"
            sc = []
            for k in range(4):
                idx = 192 + h * 8 + half + 2 * k
                e(f"    %sca_{t}{k} = index.add %sbb, %c{idx} : index")
                e(f"    %sci8_{t}{k} = view.load %w8[%sca_{t}{k}] : view<[%w_bytes]xi8> -> i8")
                e(f"    %scf_{t}{k} = scalar.sitofp %sci8_{t}{k} : i8 to f32")
                e(f"    %ds_{t}{k} = scalar.mulf %d, %scf_{t}{k} : f32")
                sc.append(f"%ds_{t}{k}")
            e(f"    %l0_{t} = index.constant {16 * half} : index")
            e(f"    %l1_{t} = index.constant {16 * half + 16} : index")
            e(f"    %ql_{t} = index.add %sbb, %c{h * 64} : index")
            e(f"    %qh_{t} = index.add %sbb, %c{128 + h * 32} : index")
            e(f"    %xs_{t} = index.add %x_sb, %c{h * 128} : index")
            e(f"    %acc_{t} = scf.for %l = [%l0_{t} to %l1_{t} step %c1](%pa = {prev} : f32) -> (f32) {{")
            e(f"      %a0 = index.add %ql_{t}, %l : index")
            e("      %a1 = index.add %a0, %c32 : index")
            e(f"      %ah = index.add %qh_{t}, %l : index")
            for nm, at in (("b0", "%a0"), ("b1", "%a1"), ("bh", "%ah")):
                e(f"      %{nm}8 = view.load %w8[{at}] : view<[%w_bytes]xi8> -> i8")
                e(f"      %{nm} = scalar.extui %{nm}8 : i8 to i32")
            parts = (("b0", "andi", 0), ("b1", "andi", 2), ("b0", "shrui", 4), ("b1", "shrui", 6))
            acc = "%pa"
            for k, (src, op, sh) in enumerate(parts):
                if op == "andi":
                    e(f"      %n{k} = scalar.andi %{src}, %i15 : i32")
                else:
                    e(f"      %n{k} = scalar.shrui %{src}, %i4 : i32")
                e(f"      %g{k}s = scalar.shrui %bh, %i{sh} : i32")
                e(f"      %g{k} = scalar.andi %g{k}s, %i3 : i32")
                e(f"      %g{k}4 = scalar.shli %g{k}, %i4 : i32")
                e(f"      %u{k} = scalar.ori %n{k}, %g{k}4 : i32")
                e(f"      %v{k} = scalar.subi %u{k}, %i32 : i32")
                e(f"      %f{k} = scalar.sitofp %v{k} : i32 to f32")
                e(f"      %w{k} = scalar.mulf {sc[k]}, %f{k} : f32")
                e(f"      %xo{k} = index.add %xs_{t}, %l : index")
                e(f"      %xa{k} = index.add %xo{k}, %c{32 * k} : index")
                e(f"      %xv{k} = view.load %x_view[%xa{k}] : view<[%n]xf32> -> f32")
                e(f"      %s{k} = scalar.fmaf %w{k}, %xv{k}, {acc} : f32")
                acc = f"%s{k}"
            e(f"      scf.yield {acc} : f32")
            e("    }")
            prev = f"%acc_{t}"
    return prev


def kernel(fmt, gather):
    sb = FMT[fmt]
    name = f"mla_{'expert' if gather else 'head'}_project_{fmt}_f32"
    sig = "%x: buffer, %w: buffer, %ids: buffer, %y: buffer" if gather else "%x: buffer, %w: buffer, %y: buffer"
    e(f"""
kernel.def target(@mla_attn_gfx12_wave32) export("{name}") @{name}({sig}) {{
  %m = config.get @mla.out : index
  %h = config.get @mla.heads : index
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%m, %h, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch({sig}) where [] {{
  %n0 = config.get @mla.in : index
  %n = index.assume %n0 [range(%n0, 256, 65536), multiple_of(%n0, 256)] : index
  %m = config.get @mla.out : index
  %xs = config.get @mla.x_stride : index
  %ys = config.get @mla.y_stride : index
  %heads = config.get @mla.heads : index""")
    consts_at = len(L)                 # constants are declared once the body is known (only those it uses)
    e(f"""  %c0_offset = index.constant 0 : offset
  %fzero = scalar.constant 0.0 : f32
  %r = kernel.workgroup.id<x> : index
  %slot = kernel.workgroup.id<y> : index
  %x_elem = index.mul %slot, %xs : index
  %x_byte = index.mul %x_elem, %c4 : index
  %x_off = index.cast %x_byte : index to offset
  %x_view = buffer.view %x[%x_off] : buffer -> view<[%n]xf32>
  %supers = index.div %n, %c256 : index
  %row_bytes = index.mul %supers, %c{sb} : index""")
    if gather:
        e("""  %ids_view = buffer.view %ids[%c0_offset] : buffer -> view<[%heads]xi32>
  %mat_raw = view.load %ids_view[%slot] : view<[%heads]xi32> -> i32
  %n_mats0 = config.get @mla.experts : index
  // clamp the routed id to [0, experts-1]: a bad id must not read outside the tensor
  %n_mats_i = index.cast %n_mats0 : index to i32
  %last_i = scalar.subi %n_mats_i, %i1 : i32
  %mat_lo = scalar.maxsi %mat_raw, %i0 : i32
  %mat_i = scalar.minsi %mat_lo, %last_i : i32
  %mat0 = index.cast %mat_i : i32 to index
  %mat = index.assume %mat0 [range(%mat0, 0, 65536)] : index
  %rows = index.mul %n_mats0, %m : index""")
    else:
        e("""  %mat = index.add %slot, %c0 : index
  %rows = index.mul %heads, %m : index""")
    e(f"""  %w_bytes = index.mul %rows, %row_bytes : index
  %w_halves = index.div %w_bytes, %c2 : index
  %w8 = buffer.view %w[%c0_offset] : buffer -> view<[%w_bytes]xi8>
  %w16 = buffer.view %w[%c0_offset] : buffer -> view<[%w_halves]xf16>
  %w_rowh = index.mul %mat, %m : index
  %w_row = index.add %w_rowh, %r : index
  %base = index.mul %w_row, %row_bytes : index
  %acc = scf.for %sb = [%c0 to %supers step %c1](%running = %fzero : f32) -> (f32) {{
    %sb_rel = index.mul %sb, %c{sb} : index
    %sbb = index.add %base, %sb_rel : index
    %x_sb = index.mul %sb, %c256 : index""")
    if fmt == "q6_k":
        e("    %d_byte = index.add %sbb, %c208 : index")
        e("    %d_at = index.div %d_byte, %c2 : index")
    else:
        e("    %d_at = index.div %sbb, %c2 : index")
    e("    %d16 = view.load %w16[%d_at] : view<[%w_halves]xf16> -> f16")
    e("    %d = scalar.extf %d16 : f16 to f32")
    last = body_q6() if fmt == "q6_k" else body_q45(fmt)
    e(f"""    scf.yield {last} : f32
  }}
  %y_rows = index.mul %heads, %ys : index
  %y_view = buffer.view %y[%c0_offset] : buffer -> view<[%y_rows]xf32>
  %y_base = index.mul %slot, %ys : index
  %y_at = index.add %y_base, %r : index
  view.store %acc, %y_view[%y_at] : f32, view<[%y_rows]xf32>
  kernel.return
}}""")
    body = "\n".join(L[consts_at:])
    cs = sorted({int(v) for v in re.findall(r"%c(\d+)\b", body)})
    iz = sorted({int(v) for v in re.findall(r"%i(\d+)\b", body)})
    L[consts_at:consts_at] = [f"  %c{k} = index.constant {k} : index" for k in cs] + \
                             [f"  %i{k} = scalar.constant {k} : i32" for k in iz]


e("""
// ---- K-quant projections, generated by gen_kquant.py (do not edit by hand) ----
// Q4_K 144 B, Q5_K 176 B, Q6_K 210 B per 256 values; ggml dequantize_row_q{4,5,6}_K. *_head_* = per-head/plain matrix,
// *_expert_* = matrix chosen by ids[slot] (i32) out of @mla.experts, for routed MoE experts.""")
for f in FMT:
    for g in (False, True):
        kernel(f, g)
print("\n".join(L))
