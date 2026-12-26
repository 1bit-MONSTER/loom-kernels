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
import json,urllib.request,urllib.error
def call(path,body=None):
    req=urllib.request.Request('http://127.0.0.1:18746'+path,json.dumps(body).encode() if body else None,{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=30) as r:
        return json.load(r)
print(call('/health'),call('/v1/models'))
route='/v1/chat/completions'
q=dict(model='user.BitNet',messages=[dict(role='user',content='What is the capital of Japan?')])
for args in [dict(temperature=1),dict(stream="invalid"),dict(max_tokens=512)]:
    try:call(route,{**q,**args})
    except urllib.error.HTTPError as e:assert e.code==400
    else: raise ValueError('invalid request accepted')
for _ in range(2):
    result=call(route,q)
    print(result['choices'],result['usage'])
    assert 'Tokyo' in result['choices'][0]['message']['content']
assert call(route,{**q,'max_tokens':1})['choices'][0]['finish_reason']=='length'
q['messages'][0]['content']='Write a detailed story about a ship exploring the Arctic Ocean.'
for _ in range(3):
    r=call(route,{**q,'max_tokens':128})
    print(r['usage'],r['timings'])

import time
from statistics import median
def ask(messages,cache,limit=1):
    then=time.monotonic()
    r=call(route,dict(model='user.BitNet',messages=messages,max_tokens=limit,cache_prompt=cache))
    elapsed=1000*(time.monotonic()-then)
    return r['choices'][0]['message'],r['timings']['cached_tokens'],elapsed,r['usage']['prompt_tokens']

a=[dict(role='user',content='Read this text. '+'The lake is calm. '*42+'What is the capital of Japan?')]
b=[dict(role='user',content=a[0]['content'].replace('Japan','France'))]
cold=[]; warm=[]
for _ in range(3):
    ref=ask(b,False)
    assert ref[1]==0 and ask(a,True)[1]==0
    candidate=ask(b,True)
    assert ref[0]==candidate[0] and 100<candidate[1]<candidate[3]
    cold.append(ref[2]);warm.append(candidate[2])
print('edited prompt',candidate[1],candidate[3],'uncached and cached median ms',median(cold),median(warm))
a=[dict(role='user',content='What is the capital of Japan?')]
ans=ask(a,True,16)
repeat=ask(a,True,16)
assert repeat[0]==ans[0] and repeat[1]==repeat[3]-1
follow=a+[ans[0],dict(role='user',content='And France?')]
cached=ask(follow,True,16)
fresh=ask(follow,False,16)
assert cached[1]>0 and fresh[1]==0 and cached[0]==fresh[0]
print('follow-up',cached)
request=dict(model='user.BitNet',messages=[dict(role='user',content='What is the capital of Japan?')],stream=True)
assert call('/v1/models')['data'][0]['id']==request['model']
with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:18746'+route,json.dumps(request).encode(),{'Content-Type':'application/json'}),timeout=30) as response:
    assert response.headers.get_content_type()=='text/event-stream'
    events=[line.strip()[6:] for line in response if line.startswith(b'data: ')]
assert events.pop()==b'[DONE]'
chunks=[json.loads(event) for event in events]
assert all(chunk['model']==request['model'] for chunk in chunks)
assert chunks[-1]['choices'][0]['finish_reason']=='stop'
assert ''.join(chunk['choices'][0]['delta'].get('content','') for chunk in chunks)==result['choices'][0]['message']['content']
