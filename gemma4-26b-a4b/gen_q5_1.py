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
"""engine#3836: emits the Q5_1 projection kernels (Loom text) to stdout.

Q5_1 is the format `unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_M` uses for some routed-expert tensors, and
the loom-port-llm starter has no decoder for it. Same contract as gen_kquant.py next door (config
heads/in/out/x_stride/y_stride, `w` = the GGUF tensor's raw bytes):

  mla_head_project_q5_1_f32(x, w, y)            matrix = workgroup y (per-head weights, or heads=1)
  mla_expert_project_q5_1_f32(x, w, ids, y)     matrix = ids[workgroup y] (i32), for routed experts

`block_q5_1` (ggml-common.h) is 24 bytes per 32 values: f16 `d`, f16 `m`, uint32 `qh`, 16 bytes `qs`.
value(t)      = d*((qs[t] & 0xF)        | (((qh >> t)      & 1) << 4)) + m
value(t + 16) = d*((qs[t] >> 4)         | (((qh >> (t + 16)) & 1) << 4)) + m
Note the **plus** m: a K-quant subtracts dmin*m, Q5_1 adds a real per-block minimum, and `qh` holds the
fifth bit of every code (two bits per qs byte, which is why one qh word covers the whole 32 values).
Serial per 32-value block: correctness first, as in the K-quant kernels. `@mla.in` must be a whole
number of blocks (a multiple of 32) -- 704, the width of Gemma-4's ffn_down_exps, is 22 of them.
"""
import re

L = []
e = L.append
SB = 24          # bytes per 32 values
BLOCKS = 8       # one superblock of 256 values = 8 sub-blocks


def body():
    """One 32-value block at the dynamic byte offset %bb: two values per qs byte, one inner scf.for over t."""
    e("    %d_at = index.div %bb, %c2 : index")
    e("    %d16 = view.load %w16[%d_at] : view<[%w_halves]xf16> -> f16")
    e("    %d = scalar.extf %d16 : f16 to f32")
    e("    %m_at = index.add %d_at, %c1 : index")
    e("    %m16 = view.load %w16[%m_at] : view<[%w_halves]xf16> -> f16")
    e("    %mm = scalar.extf %m16 : f16 to f32")
    e("    %qh_byte = index.add %bb, %c4 : index")
    e("    %qh_word = index.div %qh_byte, %c4 : index")
    e("    %qh = view.load %w32[%qh_word] : view<[%w_words]xi32> -> i32")
    e("    %qs = index.add %bb, %c8 : index")
    e("    %acc_blk = scf.for %t = [%c0 to %c16 step %c1](%pa = %running : f32) -> (f32) {")
    e("      %qa = index.add %qs, %t : index")
    e("      %ti = index.cast %t : index to i32")
    e("      %ti16 = scalar.addi %ti, %i16 : i32")
    e("      %qi8 = view.load %w8[%qa] : view<[%w_bytes]xi8> -> i8")
    e("      %qi = scalar.extui %qi8 : i8 to i32")
    e("      %lo0 = scalar.andi %qi, %i15 : i32")
    e("      %hi0 = scalar.shrui %qi, %i4 : i32")
    e("      %lob = scalar.shrui %qh, %ti : i32")
    e("      %lob1 = scalar.andi %lob, %i1 : i32")
    e("      %lob4 = scalar.shli %lob1, %i4 : i32")
    e("      %lo = scalar.ori %lo0, %lob4 : i32")
    e("      %hib = scalar.shrui %qh, %ti16 : i32")
    e("      %hib1 = scalar.andi %hib, %i1 : i32")
    e("      %hib4 = scalar.shli %hib1, %i4 : i32")
    e("      %hi = scalar.ori %hi0, %hib4 : i32")
    e(f"""      %lof = scalar.sitofp %lo : i32 to f32
      %hif = scalar.sitofp %hi : i32 to f32
      %xla = index.add %x_blk, %t : index
      %xl = view.load %x_view[%xla] : view<[%n]xf32> -> f32
      %xlw0 = scalar.mulf %d, %lof : f32
      %xlw = scalar.addf %xlw0, %mm : f32
      %t1 = scalar.fmaf %xlw, %xl, %pa : f32
      %t16i = index.add %xla, %c16 : index
      %xh = view.load %x_view[%t16i] : view<[%n]xf32> -> f32
      %xhw0 = scalar.mulf %d, %hif : f32
      %xhw = scalar.addf %xhw0, %mm : f32
      %t2 = scalar.fmaf %xhw, %xh, %t1 : f32
      scf.yield %t2 : f32
    }}""")
    return "%acc_blk"


def kernel(gather):
    name = f"mla_{'expert' if gather else 'head'}_project_q5_1_f32"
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
  %n = index.assume %n0 [range(%n0, 32, 65536), multiple_of(%n0, 32)] : index
  %m = config.get @mla.out : index
  %xs = config.get @mla.x_stride : index
  %ys = config.get @mla.y_stride : index
  %heads = config.get @mla.heads : index""")
    consts_at = len(L)
    e(f"""  %c0_offset = index.constant 0 : offset
  %fzero = scalar.constant 0.0 : f32
  %r = kernel.workgroup.id<x> : index
  %slot = kernel.workgroup.id<y> : index
  %x_elem = index.mul %slot, %xs : index
  %x_byte = index.mul %x_elem, %c4 : index
  %x_off = index.cast %x_byte : index to offset
  %x_view = buffer.view %x[%x_off] : buffer -> view<[%n]xf32>
  %blocks = index.div %n, %c32 : index
  %row_bytes = index.mul %blocks, %c{SB} : index""")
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
  %w_words = index.div %w_bytes, %c4 : index
  %w8 = buffer.view %w[%c0_offset] : buffer -> view<[%w_bytes]xi8>
  %w16 = buffer.view %w[%c0_offset] : buffer -> view<[%w_halves]xf16>
  %w32 = buffer.view %w[%c0_offset] : buffer -> view<[%w_words]xi32>
  %w_rowh = index.mul %mat, %m : index
  %w_row = index.add %w_rowh, %r : index
  %base = index.mul %w_row, %row_bytes : index
  %acc = scf.for %blk = [%c0 to %blocks step %c1](%running = %fzero : f32) -> (f32) {{
    %bb_rel = index.mul %blk, %c{SB} : index
    %bb = index.add %base, %bb_rel : index
    %x_blk = index.mul %blk, %c32 : index""")
    last = body()
    e(f"""    scf.yield {last} : f32
  }}
  %y_rows = index.mul %heads, %ys : index
  %y_view = buffer.view %y[%c0_offset] : buffer -> view<[%y_rows]xf32>
  %y_base = index.mul %slot, %ys : index
  %y_at = index.add %y_base, %r : index
  view.store %acc, %y_view[%y_at] : f32, view<[%y_rows]xf32>
  kernel.return
}}""")
    tail = "\n".join(L[consts_at:])
    cs = sorted({int(v) for v in re.findall(r"%c(\d+)\b", tail)})
    iz = sorted({int(v) for v in re.findall(r"%i(\d+)\b", tail)})
    L[consts_at:consts_at] = [f"  %c{k} = index.constant {k} : index" for k in cs] + \
                             [f"  %i{k} = scalar.constant {k} : i32" for k in iz]


e("""// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// ---- Q5_1 projections, generated by gen_q5_1.py (do not edit by hand) ----
// Q5_1 24 B per 32 values (f16 d, f16 m, u32 qh, 16 B qs); ggml dequantize_row_q5_1.
// @mla.in must be a whole number of 32-value blocks (one block per loop step); nothing checks that at
// run time, as in the K-quant kernels, so a partial block would read the next row's bytes.
// *_head_* = per-head/plain matrix, *_expert_* = matrix chosen by ids[slot] (i32) out of @mla.experts.
//
//   mla_head_project_q5_1_f32    y[h*YS + r] = sum_i w[(h*M + r)*N + i] * x[h*XS + i]
//   mla_expert_project_q5_1_f32  the same with the matrix chosen by ids[slot] out of @mla.experts, so gate/up
//                                use XS=0 (one token, K slots) and down uses XS = the ffn width.
// The dequantisation is ggml's dequantize_row_q5_1, one workgroup per (row, matrix), serial over the row.

amdgpu.target<gfx1201> @mla_attn_gfx12_wave32 {subgroup_size = 32}

config.decl @mla.heads : index
config.decl @mla.in : index
config.decl @mla.out : index
config.decl @mla.x_stride : index
config.decl @mla.y_stride : index
config.decl @mla.experts : index""")
for g in (False, True):
    kernel(g)
print("\n".join(L))
