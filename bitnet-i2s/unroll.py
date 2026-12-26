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
import re,sys
from pathlib import Path
cols,uf=map(int,sys.argv[1:])
assert cols in (2560,6912) and (cols//128)%uf==0
def expand(match):
    header,body,tail=match.groups()
    names=set(re.findall(r'    %([a-z0-9]+) =',body))
    def step(i):
        def rename(m):
            key=m[1]
            if key in names or key=='b': return f'%u{i}_{key}'
            if i and key.endswith('acc'): return f'%u{i-1}_{key[:-3]}p3'
            return m[0]
        return f'    %step{i} = index.constant {i} : index\n    %u{i}_b = index.add %b, %step{i} : index\n'+re.sub(r'%(\w+)',rename,body)
    return f'  %unroll = index.constant {uf} : index\n'+header.replace('step %c1','step %unroll')+''.join(step(i) for i in range(uf))+tail.replace('%',f'%u{uf-1}_')
src=Path('bitnet.loom').read_text()
Path(f'k{cols}.loom').write_text(re.sub(r'(^  %[^\n]+ = scf.for .*?\{\n)(.*?)(    scf.yield [^\n]+)',expand,src,flags=re.S|re.M))
