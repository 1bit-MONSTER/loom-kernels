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
"""Generate gfx1151 wave32 decoder operations for the fixed 2B4T geometry."""
from pathlib import Path
module=['amdgpu.target<gfx1151> @strix {subgroup_size = 32}']
def emit(s): lines.append('  '+s)
def op(s):
    key=f'%r{len(lines)}'
    emit(key+' = '+s)
    return key
def c(i):
    if isinstance(i,str): return i
    constants.add(i)
    return f'%c{i}'
def ix(fn,a,b): return op(f'index.{fn} {c(a)}, {c(b)} : index')
def add(a,b): return ix('add',a,b)
def mul(a,b): return ix('mul',a,b)
def rem(a,b): return ix('rem',a,b)
def div(a,b): return ix('div',a,b)
def cmp(a,b,test='ult'): return op(f'index.cmp {test}, {c(a)}, {c(b)} : index')
def fl(a): return op(f'scalar.constant {float(a)} : f32')
def math(fn,*args): return op('scalar.'+fn+' '+', '.join(args)+' : f32')
def prod(a,b): return math('mulf',a,b)
def plus(a,b): return math('addf',a,b)
def select(cond,a,b,t='f32'): return op(f'scf.select {cond}, {a}, {b} : {t}')
def wave(a,fn='addf',t='f32'): return op(f'kernel.subgroup.reduce<{fn}> {a} : {t}')
def sync(): emit('kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)')
def view(k,n,t='f32'):
    types[k]=f'view<{n}x{t}>',t
    emit(f'%v{k} = buffer.view %{k}[%off] : buffer -> {types[k][0]}')
def shared(k,n,t='f32'):
    size=op(f'index.constant {4*n} : offset')
    emit(f'%{k} = buffer.alloca<workgroup> align(16) {size} : buffer')
    view(k,n,t)
def load(k,j):
    typ,t=types[k]
    return op(f'view.load %v{k}[{c(j)}] : {typ} -> {t}')
def store(k,j,x):
    typ,t=types[k]
    emit(f'view.store {x}, %v{k}[{c(j)}] : {t}, {typ}')
def start(name,groups,threads,**buffers):
    global lines,constants,types,preamble,i,g,lane,sg,leader
    lines=[];constants=set();types={}
    args=', '.join(f'%{k}: buffer' for k in buffers)
    preamble=f"""
kernel.def target(@strix) export("{name}") @{name}({args}) {{
  %groups = index.constant {groups} : index
  %threads = index.constant {threads} : index
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%groups, %one, %one) workgroup_size(%threads, %one, %one) : index
}} launch({args}) where [] {{
  %off = index.constant 0 : offset"""
    for k,v in buffers.items(): view(k,*(v if isinstance(v,tuple) else (v,)))
    i=op('kernel.workitem.id<x> : index')
    g=op('kernel.workgroup.id<x> : index')
    lane=rem(i,32);sg=div(i,32);leader=cmp(lane,0,'eq')
def end():
    module.append(preamble+'\n'+'\n'.join(f'  %c{n} = index.constant {n} : index' for n in sorted(constants))+'\n'+'\n'.join(lines)+'\n  kernel.return\n}')
def cond(pred): emit(f'scf.if {pred} {{')
def close(): emit('}')
def reduce(x,key,fn='addf',t='f32'):
    shared(key,32,t)
    a=wave(x,fn,t)
    cond(leader);store(key,sg,a);close();sync()
    return wave(load(key,lane),fn,t)
def fp(k,j): return op(f'scalar.extf {load(k,j)} : f16 to f32')
def int32(x): return op(f'index.cast {x} : index to i32')
def idx(x): return op(f'index.cast {x} : i32 to index')
def bounded(x,n): return op(f"index.assume {x} [range({x}, 0, {n-1})] : index")
def finish(): Path('aux.loom').write_text('\n'.join(module)+'\n')

H,F,V=2560,6912,128256
start('embedding',10,256,w=(H,'f16'),y=H)
j=add(mul(g,256),i)
store('y',j,fp('w',j))
end()

for n,skip in [(H,False),(H,True),(F,False)]:
    # 1024 threads, mask the last partial stripe. Every lane joins the reduction.
    start('residual' if skip else f'norm{n}',1,1024,x=n,w=n,y=n,**({'skip':n} if skip else {}))
    total=fl(0); regs=[]
    for j in range(0,n,1024):
        at=add(i,j)
        valid=cmp(at,n)
        safe=select(valid,at,c(0),'index')
        v=load('x',safe)
        if skip:
            v=plus(v,load('skip',safe))
        regs.append((at,valid,v,load('w',safe)))
        total=plus(total,select(valid,prod(v,v),fl(0)))
    sq=reduce(total,'parts')
    inv=math('rsqrtf<afn>',plus(prod(sq,fl(1/n)),fl(1e-5)))
    for at,valid,v,w in regs:
        cond(valid)
        if skip: store('x',at,v)
        store('y',at,prod(prod(v,inv),w))
        close()
    end()

start('head',V//4,128,w=(V*H,'f16'),x=H,y=V)
row=add(mul(g,4),sg);base=mul(row,H)
zero=fl(0)
emit(f'%sum = scf.for %j = [{c(0)} to {c(H)} step {c(512)}](%acc = {zero} : f32) -> (f32) {{')
acc='%acc'
for a in range(0,512,32):
    col=add(add('%j',lane),a)
    acc=math('fmaf',fp('w',add(base,col)),load('x',col),acc)
emit(f'scf.yield {acc} : f32');close()
v=wave('%sum');cond(leader);store('y',row,v);close();end()

for final in [False,True]:
    # 167 groups of 768 would need masking. Use 126 groups of 1024 instead.
    start('winner' if final else 'candidates',1 if final else 126,1024,
          scores=V,**({'ids':(126,'i32')} if final else {}),out=(1 if final else 126,'i32'))
    at=add(mul(g,1024),i)
    ok=cmp(at,126 if final else V)
    safe=select(ok,at,c(0),'index')
    token=load('ids',safe) if final else int32(safe)
    score=select(ok,load('scores',bounded(idx(token),V)),fl(-1e30))
    peak=reduce(score,'peaks','maxnumf')
    hit=op(f'scalar.cmpf oeq, {score}, {peak} : f32')
    sentinel=op('scalar.constant 2147483647 : i32')
    best=reduce(select(hit,token,sentinel,'i32'),'winners','minui','i32')
    cond(cmp(i,0,'eq'));store('out',g,best);close();end()

start('rotary',30,64,q=3840,k=640,v=640,d=3,trig=128)
at=add(mul(g,128),i)
isq=cmp(g,20); isqk=cmp(g,25)
scale=load('d',select(isq,c(0),select(isqk,c(1),c(2),'index'),'index'))
a=prod(load('q',at),scale); b=prod(load('q',add(at,64)),scale)
cond(isqk)
cs=load('trig',i);sn=load('trig',add(i,64))
left=math('subf',prod(a,cs),prod(b,sn));right=plus(prod(a,sn),prod(b,cs))
cond(isq);store('q',at,left);store('q',add(at,64),right)
emit('} else {')
j=add(mul(rem(g,5),128),i)
store('k',j,left);store('k',add(j,64),right);close()
emit('} else {')
j=add(mul(rem(g,5),128),i)
store('v',j,a);store('v',add(j,64),b);close();end()

start('attention',20,1024,q=H,k=640*512,v=640*512,y=H,length=(1,'i32'))
n=bounded(idx(load('length',0)),513)
qb=mul(g,128);kb=mul(div(g,4),128)
shared('scores',512)
query=[load('q',add(qb,add(lane,j))) for j in range(0,128,32)]
emit(f'scf.for %t = [{sg} to {n} step {c(32)}] {{')
t=bounded('%t',512)
base=add(mul(t,640),kb)
acc=fl(0)
for j,q in enumerate(query):
    acc=math('fmaf',q,load('k',add(base,add(lane,j*32))),acc)
score=prod(wave(acc),fl(128**-0.5))
cond(leader);store('scores',t,score);close();close();sync()
live=cmp(i,n)
val=select(live,load('scores',select(live,i,c(0),'index')),fl(-1e30))
mx=reduce(val,'high','maxnumf')
p=math('expf<afn>',math('subf',val,mx))
cond(live);store('scores',bounded(i,512),p);close()
z=reduce(p,'totals')
part=div(i,128);col=rem(i,128)
zero=fl(0)
emit(f'%out = scf.for %time = [{part} to {n} step {c(8)}](%running = {zero} : f32) -> (f32) {{')
t=bounded('%time',512)
a=math('fmaf',load('scores',t),load('v',add(add(mul(t,640),kb),col)),'%running')
emit(f'scf.yield {a} : f32');close()
shared('tmp',1024);store('tmp',i,'%out');sync()
cond(cmp(i,128));acc=fl(0)
for j in range(0,1024,128):
    acc=plus(acc,load('tmp',add(col,j)))
store('y',add(qb,col),math('divf',acc,z))
close();end()
finish()
