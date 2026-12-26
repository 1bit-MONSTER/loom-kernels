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
"""Local sequential single-model endpoint. The native KV and scratch buffers are shared."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import ctypes, json, time, uuid
import argparse, os

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('-m','--model')
    parser.add_argument('--port',type=int,default=18746)
    parser.add_argument('--alias',default='bitnet-i2s-loom')
    parser.add_argument('--ctx-size',type=int,default=512,choices=range(1,513),metavar='N')
    args=parser.parse_args()
    if args.model:
        os.environ['ONEBIT_WORKER_MODEL']=os.path.abspath(args.model)

from chat import generate_ids, tokenizer

MODEL=args.alias if __name__=='__main__' else 'bitnet-i2s-loom'
CONTEXT=args.ctx_size if __name__=='__main__' else 512

special=[v.content for v in tokenizer.get_added_tokens_decoder().values() if v.special]

def complete(req,stream=None):
    if not isinstance(req,dict) or req.get('model',MODEL)!=MODEL:
        raise ValueError('expected model '+MODEL)
    if not isinstance(req.get('stream',False),bool) or req.get('temperature',0)!=0 or req.get('n',1)!=1:
        raise ValueError('only single greedy requests are supported')
    extra=set(req)-{'model','messages','temperature','max_tokens','max_completion_tokens','stream','n','cache_prompt'}
    if extra:
        raise ValueError('unsupported fields '+', '.join(sorted(extra)))
    limit=req.get('max_completion_tokens',req.get('max_tokens',64))
    messages=req.get('messages')
    if type(limit)!=int or limit<1 or not isinstance(messages,list) or not messages:
        raise ValueError('expected messages and a positive token limit')
    prompt=''
    for msg in messages:
        if (not isinstance(msg,dict) or msg.get('role') not in ('system','user','assistant')
                or not isinstance(msg.get('content'),str)):
            raise ValueError('expected text messages')
        if '<|' in msg['content'] and any(t in msg['content'] for t in special):
            raise ValueError('special token in chat content')
        prompt+=msg['role'].capitalize()+': '+msg['content'].strip()+'<|eot_id|>'
    ids=tokenizer.encode(prompt+'Assistant: ').ids
    cache=req.get('cache_prompt',False)
    if not isinstance(cache,bool):
        raise ValueError('cache_prompt must be boolean')
    reuse=ctypes.c_int()
    if len(ids)+limit>CONTEXT:
        raise ValueError(f'{CONTEXT} token total limit')
    emit=stream() if req.get('stream') else None
    output,rate=generate_ids(ids,limit,reuse if cache else None,emit)
    return dict(id='chatcmpl-'+uuid.uuid4().hex,object='chat.completion',created=int(time.time()),
                model=MODEL,choices=[dict(index=0,message=dict(role='assistant',content=tokenizer.decode(output)),
                                         finish_reason='stop' if output[-1] in (128001,128009) else 'length')],
                usage=dict(prompt_tokens=len(ids),completion_tokens=len(output),total_tokens=len(ids)+len(output)),
                timings=dict(predicted_per_second=rate,cached_tokens=reuse.value))

class Handler(BaseHTTPRequestHandler):
    timeout=15
    def reply(self,status,body):
        raw=json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        if self.path=='/health':
            return self.reply(200,dict(status='ok'))
        if self.path=='/v1/models':
            return self.reply(200,dict(object='list',data=[dict(id=MODEL,object='model',owned_by='local')]))
        self.reply(404,{})
    def begin_stream(self):
        self.send_response(200)
        self.send_header('Content-Type','text/event-stream')
        self.send_header('Cache-Control','no-cache')
        self.end_headers()
        self.chunk=dict(id='chatcmpl-'+uuid.uuid4().hex,object='chat.completion.chunk',
                        created=int(time.time()),model=MODEL)
        self.tokens=[]
        self.text=''
        self.event({'role':'assistant'})
        def emit(token):
            try:
                self.tokens.append(token)
                text=tokenizer.decode(self.tokens)
                if len(text)>len(self.text) and not text.endswith(chr(0xfffd)):
                    self.event({'content':text[len(self.text):]})
                    self.text=text
                return 1
            except Exception:
                return 0
        return emit

    def event(self,delta,reason=None):
        payload=dict(self.chunk,choices=[dict(index=0,delta=delta,finish_reason=reason)])
        self.wfile.write(('data: '+json.dumps(payload)+chr(10)*2).encode())
        self.wfile.flush()

    def do_POST(self):
        if self.path!='/v1/chat/completions':
            return self.reply(404,{})
        if self.headers.get_content_type()!='application/json':
            return self.reply(415,{})
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=65536:
                raise ValueError('expected 1 to 65536 bytes')
            req=json.loads(self.rfile.read(size))
            result=complete(req,self.begin_stream)
        except (ValueError,RecursionError) as e:
            return self.reply(400,dict(error=dict(message=str(e),type='invalid_request_error')))
        if req.get('stream'):
            choice=result['choices'][0]
            rest=choice['message']['content'][len(self.text):]
            if rest:self.event({'content':rest})
            self.event({},choice['finish_reason'])
            self.wfile.write(b'data: [DONE]'+bytes([10,10]))
        else:
            self.reply(200,result)

if __name__=='__main__':
    with HTTPServer(('127.0.0.1',args.port),Handler) as server:
        generate_ids([128000],1)
        server.serve_forever()
