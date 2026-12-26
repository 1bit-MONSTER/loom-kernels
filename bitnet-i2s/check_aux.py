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
"""Run the actual Loom code object against NumPy references on gfx1151."""
import ctypes as c
import numpy as np
from pathlib import Path
import re
hip=c.CDLL('libamdhip64.so')
ptr=c.c_void_p
def call(name,*args):
    rc=getattr(hip,'hip'+name)(*args)
    if rc: raise RuntimeError((name,rc))

call('Init',0)
module=ptr()
call('ModuleLoad',c.byref(module),b'aux.hsaco')
source=Path('aux.loom').read_text()
def run(name,*arrays):
    code=source.split(f'export("{name}")')[1].split('kernel.return')[0]
    blocks,threads=map(int,re.findall(r'%(?:groups|threads) = index.constant (\d+)',code))
    spec=re.findall(r'buffer.view %\w+\[%off\] : buffer -> view<(\d+)x(\w+)>',code)
    fn=ptr()
    call('ModuleGetFunction',c.byref(fn),module,name.encode())
    dev=[]
    try:
        for a,(n,t) in zip(arrays,spec):
            assert a.size==int(n) and a.dtype=={'i32':np.int32,'f32':np.float32,'f16':np.float16}[t] and a.flags.c_contiguous
            p=ptr()
            call('Malloc',c.byref(p),c.c_size_t(a.nbytes))
            dev.append(p)
            call('Memcpy',p,ptr(a.ctypes.data),c.c_size_t(a.nbytes),1)
        assert len(arrays)==len(dev)==code.split(') {')[0].count(': buffer')
        params=(ptr*len(dev))(*(c.addressof(p) for p in dev))
        call('ModuleLaunchKernel',fn,blocks,1,1,threads,1,1,0,None,params,None)
        for a,p in zip(arrays,dev):
            if a.flags.writeable:
                call('Memcpy',ptr(a.ctypes.data),p,c.c_size_t(a.nbytes),2)
    finally:
        for p in dev:call('Free',p)
rng=np.random.default_rng(4892)
def rand(*shape):return rng.standard_normal(shape).astype('f')
def check(name,a,b):
    error=np.max(abs(a-b))/max(1e-20,np.max(abs(b)))
    print(name,error)
    assert error<1e-5
for n,skip in [(2560,False),(6912,False),(2560,True)]:
    x,w,y,r=[rand(n) for _ in range(4)]
    ref=x.astype('d')+(r if skip else 0)
    name='residual' if skip else 'norm'+str(n)
    run(name,x,w,y,*([r] if skip else []))
    check(name,y,ref*w/np.sqrt(np.mean(ref**2)+1e-5))
    if skip:check('residual write',x,ref)
q=rand(3840); k=rand(640);v=rand(640);sc=rand(3)
raw=q.copy().reshape(30,128).astype('d')
raw*=np.repeat(sc,[20,5,5])[:,None]
a,b=np.split(raw[:25],2,axis=1)
theta=511*500000**(-np.arange(64)/64)
cs,sn=np.cos(theta),np.sin(theta)
run('rotary',q,k,v,sc,np.r_[cs,sn].astype('f'))
check('rotary',np.r_[q[:2560],k,v],np.r_[np.c_[a*cs-b*sn,a*sn+b*cs],raw[25:]].ravel())
keys=rand(512,5,128); values=rand(512,5,128)
for n in [1,31,32,33,128,257,511,512]:
    y=rand(20,128)
    query=q[:2560].reshape(20,128)
    run('attention',query,keys,values,y,np.array([n],'i'))
    score=np.einsum('hd,thd->ht',query.astype('d'),keys[:n].repeat(4,axis=1))/np.sqrt(128)
    p=np.exp(score-score.max(axis=1,keepdims=True))
    check('attention '+str(n),y,np.einsum('ht,thd->hd',p/p.sum(axis=1,keepdims=True),values[:n].repeat(4,axis=1)))
for tie in [False,True]:
    logits=rand(128256); logits[-1]=100
    if tie:logits[13]=100
    ids=np.zeros(126,'i'); out=np.zeros(1,'i')
    run('candidates',logits,ids)
    assert (ids>=0).all() and (ids<len(logits)).all()
    run('winner',logits,ids,out)
    assert out[0]==np.argmax(logits)
    print('argmax',out[0])
from chat import data,offsets
table=np.frombuffer(data,dtype='<f2',count=128256*2560,offset=int(offsets[0])).reshape(-1,2560)
x=rand(2560);output=rand(128256)
run('embedding',table[37],x)
check('embedding',x,table[37].astype('d'))
run('head',table,x,output)
ref=np.concatenate([rows.astype('d')@x for rows in np.array_split(table,167)])
check('head',output,ref)
