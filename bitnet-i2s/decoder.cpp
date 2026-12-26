// Copyright 2026 bong-water-water-bong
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
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#define OK(call) do { hipError_t e=(call); if(e!=hipSuccess){fprintf(stderr,"%d %s\n",__LINE__,hipGetErrorString(e));exit(2);} } while(0)
constexpr int H=2560,F=6912,D=128,K=640,L=30,V=128256,C=512;

// All GPU kernels come from Loom. HIP is only the host-side module loader and queue.
struct Kernel {
    hipFunction_t fn;
    unsigned blocks, threads;
    Kernel(const char *name,unsigned blocks,unsigned threads):blocks(blocks),threads(threads){
        static hipModule_t m=[](){hipModule_t m; OK(hipModuleLoad(&m,"aux.hsaco"));return m;}();
        OK(hipModuleGetFunction(&fn,m,name));
    }
    template<class... P> void operator()(P... args){
        void *params[]={static_cast<void*>(&args)...};
        OK(hipModuleLaunchKernel(fn,blocks,1,1,threads,1,1,0,nullptr,params,nullptr));
    }
};
struct Projection {
    hipModule_t mod;
    hipFunction_t fn;
    int rows;
    Projection(const char*path,int m,bool fused=false):rows(m){
        OK(hipModuleLoad(&mod,path));
        OK(hipModuleGetFunction(&fn,mod,fused?"i2s_relu2_up":"i2s_matvec"));
    }
    void run(float*x,float*w,float*y,float*up=nullptr){
        void *args[]={&x,&w,up?&up:&y,&y};
        OK(hipModuleLaunchKernel(fn,rows/1,1,1,32,1,1,0,nullptr,args,nullptr));
    }
};
float *alloc(size_t n){
    float*p;
    OK(hipMalloc(&p,n*sizeof(float)));
    return p;
}
extern "C" int decode(const char *file,size_t bytes,size_t *offsets,int *tokens,int count,int limit,double *seconds,int *reuse,int (*emit)(int)){
    if(count<1||count>=C||limit<1||limit>C-count)return -1;
    for(int i=0;i<count;i++)if(tokens[i]<0||tokens[i]>=V)return -1;
    static auto data=[&](){
        char*p;
        OK(hipMalloc(&p,bytes));
        OK(hipMemcpy(p,file,bytes,hipMemcpyHostToDevice));
        return p;
    }();
    static Projection hh("2560x2560.hsaco",H),qkv("2560x3840.hsaco",H+2*K),
        gate("2560x6912.hsaco",F,true),down("6912x2560.hsaco",H);
    static float *x=alloc(H),*a=alloc(F),*q=alloc(H+2*K),*b=alloc(F),
        *keys=alloc(L*C*K),*vals=alloc(L*C*K),*logits=alloc(V);
    auto w=[&](int i){return reinterpret_cast<float*>(data+offsets[i]);};
    constexpr int plane=(H+2*K)*H/4;
    static float *scales=alloc(L*3);
    static auto packed=[&](){
        char *p;
        OK(hipMalloc(&p,L*(plane+32)));
        for(int l=0;l<L;l++){
            char *dest=p+l*(plane+32);
            float d[3];
            for(int j=0;j<3;j++){
                size_t offset=offsets[3+l*11+j];
                int size=(j==0?H:K)*H/4;
                OK(hipMemcpy(dest,data+offset,size,hipMemcpyDeviceToDevice));
                __builtin_memcpy(d+j,file+offset+size,sizeof(float));
                dest+=size;
            }
            OK(hipMemcpy(scales+3*l,d,sizeof(d),hipMemcpyHostToDevice));
            float unit=1.f;
            OK(hipMemcpy(dest,&unit,sizeof(float),hipMemcpyHostToDevice));
        }
        return p;
    }();
    auto table=reinterpret_cast<uint16_t*>(w(0));
    static int *ids=(int*)alloc(128);
    static Kernel embedding("embedding",10,256),norm("norm2560",1,1024),
        residual("residual",1,1024),wide("norm6912",1,1024),rotary("rotary",30,64),
        attention("attention",20,1024),head("head",V/4,128),
        candidates("candidates",126,1024),winner("winner",1,1024);
    static auto trig=[](){
        std::vector<float> t(C*D);
        for(int pos=0;pos<C;pos++)for(int j=0;j<64;j++){
            float theta=pos*powf(500000.f,-j/64.f);
            t[pos*D+j]=cosf(theta);
            t[pos*D+j+64]=sinf(theta);
        }
        float *p=alloc(t.size());
        OK(hipMemcpy(p,t.data(),t.size()*4,hipMemcpyHostToDevice));
        return p;
    }();
    static auto lengths=[](){
        int h[C]; for(int j=0;j<C;j++)h[j]=j+1;
        int *p=(int*)alloc(C);
        OK(hipMemcpy(p,h,sizeof(h),hipMemcpyHostToDevice));
        return p;
    }();
    // One serial stream. KV exists only through the penultimate token.
    // Always evaluate the final prompt token to regenerate its logits.
    static int history[C], valid=0;
    int first=0;
    if(reuse){
        while(first<valid && first<count-1 && history[first]==tokens[first])++first;
        *reuse=first;
    }
    valid=0;
    auto start=std::chrono::steady_clock::now();
    for(int pos=first;pos<count+limit-1;pos++){
        embedding(table+H*tokens[pos],x);
        for(int l=0;l<L;l++){
            int i=2+l*11;
            float *k=keys+l*C*K,*v=vals+l*C*K;
            if(l==0)norm(x,w(i),a);
            else residual(x,w(i),a,b);
            qkv.run(a,reinterpret_cast<float*>(packed+l*(plane+32)),q);
            rotary(q,k+pos*K,v+pos*K,scales+3*l,trig+pos*D);
            attention(q,k,v,b,lengths+pos);
            norm(b,w(i+4),a);
            hh.run(a,w(i+5),b);
            residual(x,w(i+6),a,b);
            gate.run(a,w(i+7),b,w(i+8));
            wide(b,w(i+9),a);
            down.run(a,w(i+10),b);

        }
        if(pos+1<count)continue;
        residual(x,w(1),a,b);
        head(table,a,logits);
        candidates(logits,ids);
        winner(logits,ids,ids+126);
        int id;
        OK(hipMemcpy(&id,ids+126,sizeof(int),hipMemcpyDeviceToHost));
        if(id<0||id>=V)return -1;
        tokens[pos+1]=id;
        if(emit && !emit(id))return -1;
        auto now=std::chrono::steady_clock::now();
        if(pos+1==count)start=now;
        *seconds=std::chrono::duration<double>(now-start).count();
        if(id==128009||id==128001||pos+2==count+limit){
            if(reuse){
                valid=pos+1;
                std::copy_n(tokens,valid,history);
            }
            return pos+2;
        }
    }
    return count+limit;
}

// Projection test entry point for verify.py, using the same compiled artifacts.
extern "C" void check_projection(float *x,void *w,void *up,float *y,int n,int m){
    static float *a=alloc(F), *out=alloc(F), *gate=alloc(H*F/16+8),*other=alloc(H*F/16+8);
    static Projection hh("2560x2560.hsaco",H),hk("2560x640.hsaco",K),qkv("2560x3840.hsaco",H+2*K),
        hf("2560x6912.hsaco",F),both("2560x6912.hsaco",F,true),down("6912x2560.hsaco",H);
    Projection *p=nullptr;
    if(n==H && m==F)p=up?&both:&hf;
    else if(!up && n==H && m==K)p=&hk;
    else if(!up && n==H && m==H)p=&hh;
    else if(!up && n==H && m==H+2*K)p=&qkv;
    else if(!up && n==F && m==H)p=&down;
    else std::abort();
    OK(hipMemcpy(a,x,n*4,hipMemcpyHostToDevice));
    OK(hipMemcpy(gate,w,n*m/4+32,hipMemcpyHostToDevice));
    if(up)OK(hipMemcpy(other,up,n*m/4+32,hipMemcpyHostToDevice));
    p->run(a,gate,out,up?other:nullptr);
    OK(hipMemcpy(y,out,m*4,hipMemcpyDeviceToHost));
}
