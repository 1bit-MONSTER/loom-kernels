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
import ctypes as ct
import hashlib, mmap, os, struct, sys
from tokenizers import Tokenizer
from verify import here, directory, read_string, skip_value, np

def layout(f):
    directory(f)  # verifies release digest, projection types, sizes and offsets
    f.seek(8)
    nt,nk=struct.unpack('<QQ',f.read(16))
    for _ in range(nk):
        read_string(f)
        skip_value(f,struct.unpack('<I',f.read(4))[0])
    tensors={}
    for _ in range(nt):
        name=read_string(f).decode()
        rank,=struct.unpack('<I',f.read(4))
        dims=struct.unpack('<'+'Q'*rank,f.read(rank*8))
        kind,o=struct.unpack('<IQ',f.read(12))
        tensors[name]=dims,kind,o
    base=(f.tell()+31)&~31
    offsets=[]
    def put(name,*shape):
        dims,t,o=tensors[name+'.weight']
        kind=1 if name=='token_embd' else 0 if len(shape)==1 else 36
        size=int(np.prod(shape))
        if dims!=shape or t!=kind or base+o+{0:size*4,1:size*2,36:size//4+32}[kind]>len(f):
            raise ValueError(name)
        offsets.append(base+o)
    put('token_embd',2560,128256)
    put('output_norm',2560)
    for l in range(30):
        for key,shape in [('attn_norm',(2560,)),('attn_q',(2560,2560)),('attn_k',(2560,640)),
                          ('attn_v',(2560,640)),('attn_sub_norm',(2560,)),('attn_output',(2560,2560)),
                          ('ffn_norm',(2560,)),('ffn_gate',(2560,6912)),('ffn_up',(2560,6912)),
                          ('ffn_sub_norm',(6912,)),('ffn_down',(6912,2560))]:
            put(f'blk.{l}.{key}',*shape)
    return np.array(offsets,dtype=np.uintp)

os.chdir(here)
with open(os.environ.get('ONEBIT_WORKER_MODEL','ggml-model-i2_s.gguf'),'rb') as src:
    f=mmap.mmap(src.fileno(),0,access=mmap.ACCESS_READ)
offsets=layout(f)
data=np.frombuffer(f,dtype='u1')
if hashlib.sha256((here/"tokenizer.json").read_bytes()).hexdigest() != "e134af98b985517b4f068e3755ae90d4e9cd2d45d328325dc503f1c6b2d06cc7":
    raise ValueError("Expected Microsoft 2B4T BF16 tokenizer.json")
tokenizer=Tokenizer.from_file('tokenizer.json')
decode=ct.CDLL('./decoder.so').decode
decode.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.POINTER(ct.c_double),ct.POINTER(ct.c_int),ct.c_void_p]
def generate(prompt,limit=32):
    return generate_ids(tokenizer.encode('User: '+prompt.strip()+'<|eot_id|>Assistant: ').ids,limit)

def generate_ids(ids,limit,reuse=None,emit=None):
    n=len(ids)
    if not 1 <= n <= 511 or not 1 <= limit <= 512-n:
        raise ValueError('512 token total limit')
    tokens=np.zeros(512,'i')
    tokens[:n]=ids
    seconds=ct.c_double()
    callback=ct.CFUNCTYPE(ct.c_int,ct.c_int)(emit) if emit else None
    end=decode(data.ctypes.data,len(f),offsets.ctypes.data,tokens.ctypes.data,n,limit,ct.byref(seconds),None if reuse is None else ct.byref(reuse),callback)
    if end<=n:
        raise RuntimeError('decoder rejected input')
    ids=tokens[n:end].tolist()
    rate=(len(ids)-1)/seconds.value if seconds.value else 0
    return ids,rate

def chat(prompt,limit=32):
    ids,rate=generate(prompt,limit)
    print(f"{len(ids)} tokens, {rate:.2f} decode tok/s",file=sys.stderr)
    return tokenizer.decode(ids)

if __name__=='__main__':
    for prompt in sys.argv[1:] or ['What is the capital of Japan?','What is the capital of France?']:
        print(chat(prompt),flush=True)
