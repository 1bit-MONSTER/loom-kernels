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
Serial per superblock: correctness first, as in the K-quant kernels.
"""
import re

L = []
e = L.append
SB = 24          # bytes per 32 values
BLOCKS = 8       # one superblock of 256 values = 8 sub-blocks


def body():
    """One superblock: 8 unrolled sub-blocks of 32 values, each an scf.for over t in [0,16) with two values."""
    prev = "%running"
    for b in range(BLOCKS):
        t0 = f"b{b}"
        e(f"    %sb_{t0} = index.add %sbb, %c{SB * b} : index")
        e(f"    %d_at_{t0} = index.div %sb_{t0}, %c2 : index")
        e(f"    %d16_{t0} = view.load %w16[%d_at_{t0}] : view<[%w_halves]xf16> -> f16")
        e(f"    %d_{t0} = scalar.extf %d16_{t0} : f16 to f32")
        e(f"    %m_at_{t0} = index.add %d_at_{t0}, %c1 : index")
        e(f"    %m16_{t0} = view.load %w16[%m_at_{t0}] : view<[%w_halves]xf16> -> f16")
        e(f"    %mm_{t0} = scalar.extf %m16_{t0} : f16 to f32")
        e(f"    %qh_byte_{t0} = index.add %sb_{t0}, %c4 : index")
        e(f"    %qh_word_{t0} = index.div %qh_byte_{t0}, %c4 : index")
        e(f"    %qh_{t0} = view.load %w32[%qh_word_{t0}] : view<[%w_words]xi32> -> i32")
        e(f"    %qs_{t0} = index.add %sb_{t0}, %c8 : index")
        e(f"    %x_{t0} = index.add %x_sb, %c{32 * b} : index")
        e(f"    %acc_{t0} = scf.for %t = [%c0 to %c16 step %c1](%pa = {prev} : f32) -> (f32) {{")
        e(f"      %qa_{t0} = index.add %qs_{t0}, %t : index")
        e(f"      %ti_{t0} = index.cast %t : index to i32")
        e(f"      %ti16_{t0} = scalar.addi %ti_{t0}, %i16 : i32")
        e(f"      %qi8_{t0} = view.load %w8[%qa_{t0}] : view<[%w_bytes]xi8> -> i8")
        e(f"      %qi_{t0} = scalar.extui %qi8_{t0} : i8 to i32")
        e(f"      %lo0_{t0} = scalar.andi %qi_{t0}, %i15 : i32")
        e(f"      %hi0_{t0} = scalar.shrui %qi_{t0}, %i4 : i32")
        e(f"      %lob_{t0} = scalar.shrui %qh_{t0}, %ti_{t0} : i32")
        e(f"      %lob1_{t0} = scalar.andi %lob_{t0}, %i1 : i32")
        e(f"      %lob4_{t0} = scalar.shli %lob1_{t0}, %i4 : i32")
        e(f"      %lo_{t0} = scalar.ori %lo0_{t0}, %lob4_{t0} : i32")
        e(f"      %hib_{t0} = scalar.shrui %qh_{t0}, %ti16_{t0} : i32")
        e(f"      %hib1_{t0} = scalar.andi %hib_{t0}, %i1 : i32")
        e(f"      %hib4_{t0} = scalar.shli %hib1_{t0}, %i4 : i32")
        e(f"      %hi_{t0} = scalar.ori %hi0_{t0}, %hib4_{t0} : i32")
        e(f"""      %lof_{t0} = scalar.sitofp %lo_{t0} : i32 to f32
      %hif_{t0} = scalar.sitofp %hi_{t0} : i32 to f32
      %xla_{t0} = index.add %x_{t0}, %t : index
      %xl_{t0} = view.load %x_view[%xla_{t0}] : view<[%n]xf32> -> f32
      %xlw_{t0}0 = scalar.mulf %d_{t0}, %lof_{t0} : f32
      %xlw_{t0} = scalar.addf %xlw_{t0}0, %mm_{t0} : f32
      %t1_{t0} = scalar.fmaf %xlw_{t0}, %xl_{t0}, %pa : f32
      %t16i_{t0} = index.add %xla_{t0}, %c16 : index
      %xh_{t0} = view.load %x_view[%t16i_{t0}] : view<[%n]xf32> -> f32
      %xhw_{t0}0 = scalar.mulf %d_{t0}, %hif_{t0} : f32
      %xhw_{t0} = scalar.addf %xhw_{t0}0, %mm_{t0} : f32
      %t2_{t0} = scalar.fmaf %xhw_{t0}, %xh_{t0}, %t1_{t0} : f32
      scf.yield %t2_{t0} : f32
    }}""")
        prev = f"%acc_{t0}"
    return prev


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
  %n = index.assume %n0 [range(%n0, 256, 65536), multiple_of(%n0, 256)] : index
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
  %supers = index.div %n, %c256 : index
  %row_bytes = index.mul %supers, %c{SB * BLOCKS} : index""")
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
  %acc = scf.for %sb = [%c0 to %supers step %c1](%running = %fzero : f32) -> (f32) {{
    %sb_rel = index.mul %sb, %c{SB * BLOCKS} : index
    %sbb = index.add %base, %sb_rel : index
    %x_sb = index.mul %sb, %c256 : index""")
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
