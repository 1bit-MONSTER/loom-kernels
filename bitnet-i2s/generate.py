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
"""Emit wave32 I2_S kernels for the Microsoft x86 128-value grouping."""
from pathlib import Path

def kernel(fused):
    name = 'i2s_relu2_up' if fused else 'i2s_matvec'
    weights = ['gate', 'up'] if fused else ['w']
    args = ', '.join('%'+a+': buffer' for a in ['x', *weights, 'y'])
    s = f"""
kernel.def target(@strix) export("{name}") @{name}({args}) {{
  %m = config.get @rows : index
  %one = index.constant 1 : index
  %wave = index.constant 32 : index
  kernel.launch.config workgroups(%m, %one, %one) workgroup_size(%wave, %one, %one) : index
}} launch({args}) where [] {{
  %n = config.get @cols : index
  %m = config.get @rows : index
  %lane = kernel.workitem.id<x> : index
  %row = kernel.workgroup.id<x> : index
  %off = index.constant 0 : offset
  %zero = scalar.constant 0.0 : f32
  %one = scalar.constant 1.0 : f32
  %mask = scalar.constant 3 : i32
"""
    for i in [0,1,4,32,64,96,128]:
        s += f"  %c{i} = index.constant {i} : index\n"
    s += """  %groups = index.div %n, %c128 : index
  %stride = index.div %n, %c4 : index
  %bytes = index.mul %m, %stride : index
  %scale_at = index.cast %bytes : index to offset
  %base = index.mul %row, %stride : index
  %first = index.add %base, %lane : index
  %vx = buffer.view %x[%off] : buffer -> view<[%n]xf32>
  %vy = buffer.view %y[%off] : buffer -> view<[%m]xf32>
"""
    for w in weights:
        s += f"""  %{w}b = buffer.view %{w}[%off] : buffer -> view<[%bytes]xi8>
  %{w}s = buffer.view %{w}[%scale_at] : buffer -> view<1xf32>
  %{w}d = view.load %{w}s[%c0] : view<1xf32> -> f32
"""
    outs = ', '.join('%'+w+'dot' for w in weights)
    args = ', '.join('%'+w+'acc = %zero : f32' for w in weights)
    types = ', '.join(['f32']*len(weights))
    s += f"""  {outs} = scf.for %b = [%c0 to %groups step %c1]({args}) -> ({types}) {{
    %rel = index.mul %b, %c32 : index
    %at = index.add %first, %rel : index
    %xb = index.mul %b, %c128 : index
    %xi = index.add %xb, %lane : index
"""
    for w in weights:
        s += f"""    %{w}byte = view.load %{w}b[%at] : view<[%bytes]xi8> -> i8
    %{w}word = scalar.extui %{w}byte : i8 to i32
"""
    for i in range(4):
        s += f"""    %idx{i} = index.add %xi, %c{i*32} : index
    %x{i} = view.load %vx[%idx{i}] : view<[%n]xf32> -> f32
    %sh{i} = scalar.constant {6-2*i} : i32
"""
        for w in weights:
            prev=w+('acc' if i==0 else f'p{i-1}')
            s += f"""    %{w}shift{i} = scalar.shrui %{w}word, %sh{i} : i32
    %{w}code{i} = scalar.andi %{w}shift{i}, %mask : i32
    %{w}f{i} = scalar.uitofp %{w}code{i} : i32 to f32
    %{w}q{i} = scalar.subf %{w}f{i}, %one : f32
    %{w}p{i} = scalar.fmaf %{w}q{i}, %x{i}, %{prev} : f32
"""
    s += '    scf.yield '+', '.join('%'+w+'p3' for w in weights)+' : '+types+'\n  }\n'
    for w in weights:
        s += f"""  %{w}sum = kernel.subgroup.reduce<addf> %{w}dot : f32
  %{w}val = scalar.mulf %{w}sum, %{w}d : f32
"""
    if fused:
        s += """  %relu = scalar.maxnumf %gateval, %zero : f32
  %square = scalar.mulf %relu, %relu : f32
  %result = scalar.mulf %square, %upval : f32
"""
    return s+f"""  %leader = index.cmp eq, %lane, %c0 : index
  scf.if %leader {{
    view.store %{'result' if fused else 'wval'}, %vy[%row] : f32, view<[%m]xf32>
  }}
  kernel.return
}}
"""

Path('bitnet.loom').write_text("""amdgpu.target<gfx1151> @strix {subgroup_size = 32}
config.decl @rows : index
config.decl @cols : index
"""+kernel(False)+kernel(True))
