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
"""Check native I2_S GPU projections against independent FP64 unpack and GEMV."""
import hashlib, mmap, struct
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
from gguf_header import SOURCE_SHA, read_string, skip_value


def directory(f):
    if hashlib.sha256(f).hexdigest() != SOURCE_SHA:
        raise ValueError('expected the official Microsoft 2B4T I2_S file')
    _, _, nt, nk = struct.unpack('<4sIQQ', f.read(24))
    for _ in range(nk):
        read_string(f)
        skip_value(f, struct.unpack('<I', f.read(4))[0])
    entries = {}
    for _ in range(nt):
        name = read_string(f).decode()
        rank, = struct.unpack('<I', f.read(4))
        dims = struct.unpack('<'+'Q'*rank, f.read(rank*8))
        kind, offset = struct.unpack('<IQ', f.read(12))
        if kind == 36:
            entries[name] = (*dims, offset)
    base = (f.tell()+31) & ~31
    if len(entries) != 210:
        raise ValueError('projection count')
    for key,(n,m,start) in entries.items():
        if n not in (2560,6912) or m not in (640,2560,6912):
            raise ValueError(key)
        entries[key] = np.frombuffer(f,'u1',n*m//4+32,base+start), n, m
    return entries


def dispatch(x, *weights):
    fused = len(weights)==2
    root = 'i2s_relu2_up' if fused else 'i2s_matvec'
    _,n,m = weights[0]
    if x.shape != (n,) or x.dtype!=np.float32 or n%128:
        raise ValueError('input')
    for raw,k,r in weights:
        if (k,r)!=(n,m) or raw.dtype!=np.uint8 or raw.size!=n*m//4+32:
            raise ValueError('weight layout')
    import ctypes as ct
    y=np.empty(m,dtype='f')
    up=weights[1][0].ctypes.data if fused else None
    run_projection(x.ctypes.data,weights[0][0].ctypes.data,up,y.ctypes.data,n,m)
    return y


def reference(x,w):
    raw,n,m=w
    d,=struct.unpack_from('<f',raw,n*m//4)
    codes=np.unpackbits(raw[:-32].reshape(-1,32,1),axis=2)
    pairs=codes.reshape(-1,32,4,2).transpose(0,2,1,3)
    q=(2*pairs[...,0]+pairs[...,1]).reshape(m,n)
    return ((q.astype('d')-1)@x.astype('d'))*d


def check(tensors,layer):
    rng=np.random.default_rng(4892+layer)
    x=rng.normal(size=2560).astype('f')
    refs={}
    errors=[]
    def compare(got,want):
        err=np.max(abs(got-want))/max(1e-20,np.max(abs(want)))
        if not err<1e-5:
            raise ValueError((layer,name,err,got[:4],want[:4]))
        errors.append(err)
    def tensor(name):
        return tensors[f'blk.{layer}.{name}.weight']
    for name in ['attn_q','attn_k','attn_v','attn_output','ffn_gate','ffn_up','ffn_down']:
        w=tensor(name)
        a=x if w[1]==2560 else rng.normal(size=w[1]).astype('f')
        refs[name]=reference(a,w)
        compare(dispatch(a,w),refs[name])
    name='fused'
    compare(dispatch(x,tensor('ffn_gate'),tensor('ffn_up')),
            np.maximum(0,refs['ffn_gate'])**2*refs['ffn_up'])
    names=['attn_q','attn_k','attn_v']
    planes=[tensor(k)[0] for k in names]
    footer=np.zeros(32,'u1')
    struct.pack_into('<f',footer,0,1.0)
    packed=np.concatenate([raw[:-32] for raw in planes]+[footer])
    joined=dispatch(x,(packed,2560,3840))
    for name,raw,part in zip(names,planes,np.split(joined,[2560,3200])):
        scale,=struct.unpack_from('<f',raw,len(raw)-32)
        compare(part*scale,refs[name])
    print(layer,len(errors),max(errors),flush=True)


if __name__=='__main__':
    import ctypes as ct
    run_projection=ct.CDLL(str(here/'decoder.so')).check_projection
    run_projection.argtypes=[ct.c_void_p]*4+[ct.c_int]*2
    run_projection.restype=None
    with open(here/'ggml-model-i2_s.gguf','rb') as src:
        f=mmap.mmap(src.fileno(),0,access=mmap.ACCESS_READ)
        tensors=directory(f)
        for layer in range(30):
            check(tensors,layer)
