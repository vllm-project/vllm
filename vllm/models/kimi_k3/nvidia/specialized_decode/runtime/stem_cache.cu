// SPDX-License-Identifier: Apache-2.0
// B2 target prefix, one graph node on the original stream.
// Inputs are immutable canonical replicated BF16 and exact same-tactic projection table.
// Use the original KDA commit, state restoration, core, output and all later sites.
#include <cuda_runtime.h>
template<class Id> __global__ void gather_prefix(
    const Id* ids,const uint4* emb,const uint4* proj,
    uint4* prefix,uint4* blocks,uint4* aux,uint4* out,
    int nblocks,int vocab) {
    constexpr int H=7168/8, P=6288/8;
    const int token=blockIdx.y;
    const long long id=ids[token];
    const int idx=(id>=0 && id<vocab)?(int)id:vocab;
    const int col=blockIdx.x*128+threadIdx.x; // launch (7,rows),128, no PDL
    uint4 x=idx<vocab ? emb[idx*H+col] : make_uint4(0,0,0,0);
    if(col<P)out[token*P+col]=proj[idx*P+col]; // includes zero-input reference row
    prefix[token*H+col]=x;
    blocks[(token*nblocks)*H+col]=x;
    if(aux)aux[token*H+col]=x;
}
extern "C" int lookup_prefix(cudaStream_t s, int n, const void* ids, int item,
 const uint4* e, const uint4* t, uint4* p, uint4* b, uint4* a, uint4* out, int nb) {
    if (n != 12 || item != 4 || nb != 8 || !ids || !e || !t || !p || !b || !out)
        return cudaErrorInvalidValue;
    gather_prefix<<<dim3(7,n),128,0,s>>>(static_cast<const int*>(ids),e,t,p,b,a,out,nb,163840);
    return cudaGetLastError();
}
// Pure integer test for +/- inf and every NaN encoding of packed BF16.
__device__ bool invalid(uint4 a){
    unsigned x[4]={a.x,a.y,a.z,a.w};
    #pragma unroll
    for (int j=0;j<4;j++)
        if ((x[j]&0x7f80u)==0x7f80u || (x[j]&0x7f800000u)==0x7f800000u) return true;
    return false;
}
__device__ bool diff(uint4 a,uint4 b){
    return ((a.x^b.x)|(a.y^b.y)|(a.z^b.z)|(a.w^b.w))!=0u;
}
__global__ void generate_ids(int* ids,int* counter,int step){
    int r=threadIdx.x;
    int id=(counter[0]*step+r)%163841;
    ids[r]=id==163840 ? -1 : id;
}
__global__ void populate_table(const int* ids,const uint4* rep,const uint4* p,const uint4* h,
    const uint4* hist,const uint4* aux,const uint4* norm,const uint4* y,uint4* table,
    int* error,int step) {
    constexpr int H=7168/8,P=6288/8;
    const int r=blockIdx.y,j=blockIdx.x*128+threadIdx.x;
    int raw=ids[r],id=(unsigned)raw<163840u?raw:163840;
    uint4 v=id==163840?make_uint4(0,0,0,0):rep[id*H+j];
    int f=0;
    if(diff(h[r*H+j],v)||diff(p[r*H+j],v)||diff(hist[(r*8)*H+j],v)) f|=1;
    if(aux && diff(aux[r*H+j],v)) f|=2;
    if(invalid(norm[r*H+j])) f|=4;
    if(j<P){
        uint4 x=y[r*P+j];
        if(invalid(x)) f|=8;
        if(step>1) table[id*P+j]=x;
        else if(diff(x,table[id*P+j])) f|=16;
    }
    if(f)atomicOr(error,f);
}
__global__ void advance_counter(int *counter){counter[0]++;}
extern "C" int fill_ids(cudaStream_t s,int* ids,int *counter,int step,int width){
    generate_ids<<<1,width,0,s>>>(ids,counter,step);
    return cudaGetLastError();
}
extern "C" int build_table(cudaStream_t s,const int* ids,const uint4* rep,
 const uint4* p,const uint4* h,const uint4* hist,const uint4* aux,const uint4* norm,
 const uint4* y,uint4* table,int* error,int* counter,int step,int width) {
    populate_table<<<dim3(7,width),128,0,s>>>(ids,rep,p,h,hist,aux,norm,y,table,error,step);
    advance_counter<<<1,1,0,s>>>(counter);
    return cudaGetLastError();
}

// Exhaustive raw output comparison. Invert every field the lookup must publish,
// so a missing store never appears as a correct result from the stock operation.
__device__ uint4 invert_words(uint4 x) { return make_uint4(~x.x,~x.y,~x.z,~x.w); }
template<bool SAVE>
__global__ void compare_words(const int* ids,const uint4* emb,uint4* pref,uint4* hist,
 uint4* aux,uint4* out,uint4* reference,int* bad){
    constexpr int H=7168/8, P=6288/8;
    unsigned r=blockIdx.y,j=blockIdx.x*128+threadIdx.x;
    unsigned id=(unsigned)ids[r];
    uint4 x=id<163840u?emb[id*H+j]:make_uint4(0,0,0,0);
    uint4 &p=pref[r*H+j],&b=hist[r*8*H+j];
    if(diff(x,p)||diff(x,b)||(aux && diff(x,aux[r*H+j]))) atomicOr(bad,1);
    if(SAVE){p=b=invert_words(x);if(aux)aux[r*H+j]=invert_words(x);}
    if(j<P){
        uint4 &y=out[r*P+j],&z=reference[r*P+j];
        if(invalid(y)) atomicOr(bad,2);
        if(SAVE) {z=y;y=invert_words(y);}
        else if(diff(y,z))atomicOr(bad,4);
    }
}
extern "C" int verify_lookup(cudaStream_t s,int n,const int* ids,const uint4* emb,
 uint4* pref,uint4* hist,uint4* aux,uint4* out,uint4* reference,int* bad,int* counter,int save){
    if(save)compare_words<true><<<dim3(7,n),128,0,s>>>(ids,emb,pref,hist,aux,out,reference,bad);
    else{
        compare_words<false><<<dim3(7,n),128,0,s>>>(ids,emb,pref,hist,aux,out,reference,bad);
        advance_counter<<<1,1,0,s>>>(counter);
    }
    return cudaGetLastError();
}
