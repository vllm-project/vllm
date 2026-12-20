# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90a paged verify attention for Ergo TP8.

Requires PyTorch, Ninja, nvcc, and an SM90 device. Compile once per worker
before capture with prepare(). The two CUDA launches use the current stream.
Use run_v4(..., out=..., workspace=...) for allocation-free graph capture.
Lengths include the current query. Block IDs must index allocated cache pages.
"""

import ctypes as ct
import functools
import hashlib
import math
import os

import torch

_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

using u32 = unsigned;
using u64 = unsigned long long;
using byte = unsigned char;
using bf = __nv_bfloat16;
#define DEV __device__ __forceinline__
constexpr int PAGE = 64, D = 128, RAW = 2*PAGE*D;
constexpr int SMEM = 2*RAW + 2*(2*RAW);
constexpr float EMPTY = -1.e30f;

struct Args {
    const void *q;
    const byte *k, *v;
    const int *bt, *lens;
    float *part;
    void *out;
    long long page_stride;
    int token_stride, q_stride, out_stride, bt_stride, splits;
    float qk, vs;
};

DEV u32 smaddr(const void* p) { return __cvta_generic_to_shared(p); }
DEV u32 convert2(unsigned short x) {
    u32 h;
    asm("cvt.rn.f16x2.e4m3x2 %0,%1;" : "=r"(h) : "h"(x));
    return h;
}
DEV uint4 convert8(u32 x, u32 y) {
    return make_uint4(convert2(x), convert2(x>>16), convert2(y), convert2(y>>16));
}
// Each 64x128 FP16 matrix is two 64x64 SW128 panels. For both QK and
// PV, the starting address of every panel is a multiple of 1024 bytes.
DEV int offset(int row, int col) {
    return (col>>6)*8192 + row*128 + (((col&63)*2)^((row&7)*16));
}
DEV u64 desc(const byte* p, bool trans) {
    return (1ull<<62) | (64ull<<32) | ((trans ? 512ull : 1ull)<<16)
           | (smaddr(p)>>4);
}
template<bool TRANS>
DEV void wg(float *c, const u32 *a, u64 b) {
    asm volatile(
      "{ .reg .pred p; setp.ne.b32 p,1,0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
      "{%32,%33,%34,%35},%36,p,1,1,%37; }"
      : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),
        "+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]),
        "+f"(c[8]),"+f"(c[9]),"+f"(c[10]),"+f"(c[11]),
        "+f"(c[12]),"+f"(c[13]),"+f"(c[14]),"+f"(c[15]),
        "+f"(c[16]),"+f"(c[17]),"+f"(c[18]),"+f"(c[19]),
        "+f"(c[20]),"+f"(c[21]),"+f"(c[22]),"+f"(c[23]),
        "+f"(c[24]),"+f"(c[25]),"+f"(c[26]),"+f"(c[27]),
        "+f"(c[28]),"+f"(c[29]),"+f"(c[30]),"+f"(c[31])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b),"n"(int(TRANS))
      : "memory");
}
DEV void mma(float *c, const u32 *a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                 : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}

// Single-token decode only. Q9 has a separate four-way transposed path below.
// Matrix order of ldmatrix.x4: top-left, bottom-left, top-right, bottom-right.
template<bool PV>
DEV void tail_mma(float *c, const u32 *a, const byte *mat, int k, int n) {
    int lane = threadIdx.x & 31;
    int row = (PV ? k : n) + (lane&15);
    int col = (PV ? n : k) + ((lane>>4)*8);
    u32 addr = smaddr(mat+offset(row,col)), x,y,z,w;
    if constexpr (PV) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                     "{%0,%1,%2,%3},[%4];"
                     : "=r"(x),"=r"(y),"=r"(z),"=r"(w) : "r"(addr) : "memory");
        mma(c,a,x,y); mma(c+4,a,z,w);
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                     "{%0,%1,%2,%3},[%4];"
                     : "=r"(x),"=r"(y),"=r"(z),"=r"(w) : "r"(addr) : "memory");
        mma(c,a,x,z); mma(c+4,a,y,w);
    }
}

// K and V each take eight aligned 16-byte segments per token. Every
// producer consumes its own cp.async segments, so wait_group is sufficient.
// Pre-fetched page_id hides block_table pointer-chase latency; fast interior
// path avoids per-row valid predication on 99.9%+ of pages.
template<int NP>
DEV void prefetch_page(const Args& a, int t, int page_id, int page, int end,
                       int len, byte *raw) {
    if (page < end) {
        long long off = (long long)page_id * a.page_stride;
        int valid = len - 64*page;
        if (valid >= 64) {
            #pragma unroll
            for (int i=0; i<1024; i+=NP) {
                int idx = t+i, row = (t>>3)+(i&511)/8;
                const byte *src = ((i>=512) ? a.v : a.k) + off
                                  + row*a.token_stride + (idx&7)*16;
                asm volatile("cp.async.cg.shared.global.L2::256B [%0],[%1],16;"
                             :: "r"(smaddr(raw+idx*16)), "l"(src) : "memory");
            }
        } else {
            #pragma unroll
            for (int i=0; i<1024; i+=NP) {
                int idx = t+i, row = (t>>3)+(i&511)/8;
                const byte *src = ((i>=512) ? a.v : a.k) + off
                                  + row*a.token_stride + (idx&7)*16;
                asm volatile("cp.async.cg.shared.global.L2::256B [%0],[%1],16,%2;"
                             :: "r"(smaddr(raw+idx*16)), "l"(src),
                                "r"(row<valid ? 16 : 0) : "memory");
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
// Contiguous per-(batch, row) workspace indexing:
//   part[b, r, s, d]  at base + s*128 + d     (16-byte aligned for all splits)
//   stats[b, r, s]    at base + splits*128 + s*2  (contiguous float2(m, l))
// Total per-(b, r) stride = splits * 132 floats (matches existing workspace size).
DEV float* row_part_base(float *part, int b, int M, int r, int splits) {
    return part + ((long long)b * M + r) * (long long)(splits * 132);
}
DEV float2* row_stats_base(float *part, int b, int M, int r, int splits) {
    return reinterpret_cast<float2*>(
        row_part_base(part, b, M, r, splits) + (long long)splits * 128);
}
DEV u32 pack(float x, float y) {
    u32 value;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(value) : "f"(y),"f"(x));
    return value;
}

// Four producer warps also compute Q9's eight extra rows, each owning
// a fixed 16-token stripe. K[16,128] @ Q^T[128,8] and V^T[128,16] @
// P[16,8] need only 16 HMMA instructions per warp. No padded query heads,
// global re-reads, or inter-warp reduction in the page loop.
struct LastToken {
    u32 qaddr;
    float mx[2], den[2], acc[32];

    template<typename T>
    DEV void init(const Args& a, int b, int t, byte *qs) {
        const int lane = t&31;
        // All 4 warps share the same Q[8, 128] (2 KiB instead of 8 KiB),
        // freeing +12 KiB L1 cache per SM across 2 blocks/SM.
        qaddr=smaddr(qs+lane*8);
        if (t<32) {
            auto src = (const T*)a.q + (9*b+8)*a.q_stride + (lane>>2)*128+(lane&3)*2;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                u32 q0=pack(float(src[16*j]),float(src[16*j+1]));
                u32 q1=pack(float(src[16*j+8]),float(src[16*j+9]));
                asm volatile("st.shared.v2.u32 [%0],{%1,%2};"
                             :: "r"(qaddr+256*j),"r"(q0),"r"(q1) : "memory");
            }
        }
        asm volatile("barrier.sync 2,128;" ::: "memory");
        mx[0]=mx[1]=EMPTY;
        den[0]=den[1]=0;
        #pragma unroll
        for (int j=0; j<32; ++j) acc[j]=0;
    }

    DEV void step(int t, const byte* panel, int valid, float scale) {
        int stripe=(t>>5)*16, lane=t&31, g=lane>>2;
        float x[4]={};
        #pragma unroll
        for (int d=0; d<128; d+=16) {
            u32 addr=smaddr(panel+offset(stripe+(lane&15), d+8*(lane>>4)));
            u32 r[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                         "{%0,%1,%2,%3},[%4];"
                         : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3])
                         : "r"(addr) : "memory");
            u32 q0,q1;
            asm volatile("ld.shared.v2.u32 {%0,%1},[%2];"
                         : "=r"(q0),"=r"(q1) : "r"(qaddr+16*d) : "memory");
            mma(x,r,q0,q1);
        }
        if (stripe+g   >=valid) x[0]=x[1]=EMPTY;
        if (stripe+g+8 >=valid) x[2]=x[3]=EMPTY;
        #pragma unroll
        for (int u=0; u<2; ++u) {
            float m=fmaxf(mx[u],fmaxf(x[u],x[u+2]));
            #pragma unroll
            for (int j=4; j<=16; j*=2)
                m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,j));
            float bias=m==EMPTY ? 0.f : -m*scale;
            x[u]=exp2f(fmaf(x[u],scale,bias));
            x[u+2]=exp2f(fmaf(x[u+2],scale,bias));
            if (m>mx[u]) {
                float alpha=exp2f((mx[u]-m)*scale);
                den[u]*=alpha;
                mx[u]=m;
                #pragma unroll
                for (int j=0; j<16; ++j) acc[2*j+u]*=alpha;
            }
            den[u]+=x[u]+x[u+2];
        }
        // Convert the C fragment (two adjacent heads per lane) to the B
        // fragment (two adjacent KV tokens per lane) entirely via shuffles.
        u32 x0=pack(x[0],x[1]), x1=pack(x[2],x[3]);
        int from=(lane&3)*8+(g>>1), select=(g&1) ? 0x7632 : 0x5410;
        u32 p0=__byte_perm(__shfl_sync(0xffffffff,x0,from),
                           __shfl_sync(0xffffffff,x0,from+4),select);
        u32 p1=__byte_perm(__shfl_sync(0xffffffff,x1,from),
                           __shfl_sync(0xffffffff,x1,from+4),select);
        #pragma unroll
        for (int d=0; d<128; d+=16) {
            int row=stripe+(lane&7)+8*(lane>>4);
            int col=d+(lane&8);
            u32 addr=smaddr(panel+16384+offset(row,col)), r[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                         "{%0,%1,%2,%3},[%4];"
                         : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3])
                         : "r"(addr) : "memory");
            mma(acc+d/4,r,p0,p1);
        }
    }

    // Reuse the now-drained raw FP8 ring, not the main WG's live panels.
    DEV void finish(const Args& a, int b, int s, int t, float *tmp) {
        int warp=t>>5, lane=t&31, g=lane>>2;
        #pragma unroll
        for (int u=0; u<2; ++u) {
            float *r=tmp+(warp*8+2*(lane&3)+u)*132;
            float z=den[u];
            #pragma unroll
            for (int j=4; j<=16; j*=2) z+=__shfl_xor_sync(0xffffffff,z,j);
            #pragma unroll
            for (int j=0; j<16; ++j) r[j*8+g]=acc[2*j+u];
            if (g==0) { r[128]=mx[u]; r[129]=z; }
        }
        asm volatile("barrier.sync 2,128;" ::: "memory");
        #pragma unroll 1
        for (int h=warp*2; h<warp*2+2; ++h) {
            float *base=tmp+h*132;
            float m=EMPTY;
            #pragma unroll
            for (int i=0; i<4; ++i) m=fmaxf(m,base[8*132*i+128]);
            float4 y={};
            float l=0;
            #pragma unroll
            for (int i=0; i<4; ++i) {
                float *r=base+i*8*132;
                float w=exp2f((r[128]-m)*a.qk);
                float4 x=((float4*)r)[lane];
                y.x=fmaf(x.x,w,y.x); y.y=fmaf(x.y,w,y.y);
                y.z=fmaf(x.z,w,y.z); y.w=fmaf(x.w,w,y.w);
                l=fmaf(r[129],w,l);
            }
            float *dst=row_part_base(a.part,b,72,64+h,a.splits)+(long long)s*128;
            ((float4*)dst)[lane]=y;
            if (lane==0) {
                row_stats_base(a.part,b,72,64+h,a.splits)[s]=make_float2(m,l);
            }
        }
    }
};

template<int NP, int Q, typename T>
DEV void producer(const Args& a, int t, int b, int first, int end,
                  int len, byte *raw, byte *panels) {
    const int *bt_row = a.bt + (long long)b * a.bt_stride;
    int pid0 = (first < end) ? bt_row[first] : 0;
    int pid1 = (first + 1 < end) ? bt_row[first + 1] : 0;
    int pid_next = (first + 2 < end) ? bt_row[first + 2] : 0;
    prefetch_page<NP>(a,t,pid0,first,end,len,raw);
    prefetch_page<NP>(a,t,pid1,first+1,end,len,raw+RAW);
    LastToken tail;
    if constexpr (Q==9) tail.init<T>(a,b,t,raw+SMEM);
    #pragma unroll 1
    for (int i=0; i<end-first; ++i) {
        byte *slot = raw+(i&1)*RAW;
        byte *dst = panels+(i&1)*2*RAW;
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        #pragma unroll
        for (int j=0; j<1024; j+=NP) {
            int idx = t+j, row = t>>3, col = (t&7)*16;
            uint4 x = ((const uint4*)slot)[idx];
            byte *y = dst+(j>=512 ? 16384 : 0)+(j&511)*16;
            *(uint4*)(y+offset(row,col)) = convert8(x.x,x.y);
            *(uint4*)(y+offset(row,col+8)) = convert8(x.z,x.w);
        }
        // Order generic shared writes before the asynchronous MMA proxy.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        int cur_pid = pid_next;
        prefetch_page<NP>(a,t,cur_pid,first+i+2,end,len,slot);
        int next_p = first + i + 3;
        pid_next = (next_p < end) ? bt_row[next_p] : 0;
        asm volatile("barrier.sync 1;" ::: "memory");
        if constexpr (Q==9) tail.step(t,dst,len-(first+i)*64,a.qk);
    }
    if constexpr (Q==9) tail.finish(a,b,blockIdx.x,t,(float*)raw);
}
DEV float max4(float x) {
    x = fmaxf(x,__shfl_xor_sync(0xffffffff,x,1));
    return fmaxf(x,__shfl_xor_sync(0xffffffff,x,2));
}
DEV float sum4(float x) {
    x += __shfl_xor_sync(0xffffffff,x,1);
    return x + __shfl_xor_sync(0xffffffff,x,2);
}
template<bool PV, bool SMALL>
DEV void matmul(float *acc, const u32 *a, const byte *panel) {
    constexpr int K = PV ? 64 : 128, N = PV ? 128 : 64;
    if constexpr (SMALL) {
        #pragma unroll
        for (int k=0; k<K; k+=16) {
            #pragma unroll
            for (int n=0; n<N; n+=16)
                tail_mma<PV>(acc+n/2,a+k/4,panel,k,n);
        }
    } else {
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for (int n=0; n<N; n+=64) {
            #pragma unroll
            for (int k=0; k<K; k+=16) {
                int off = PV ? offset(k,n) : offset(n,k);
                wg<PV>(acc+n/2,a+k/4,desc(panel+off,PV));
            }
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n"
                     "wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
}
template<int Q, bool SMALL, typename T>
DEV void consumer(const Args& a, int b, int s, int first, int end,
                  int len, const byte *panels) {
    constexpr int M = Q*8;
    int lane = threadIdx.x&31, c = (lane&3)*2;
    int base = SMALL ? 0 : (threadIdx.x>>5)*16;
    int r = base + (lane>>2);
    u32 q[32];
    #pragma unroll
    for (int j=0; j<32; ++j) {
        int row = min(r+(j&1)*8,M-1);
        int col = c+8*(j>>1);
        auto p = (const T*)a.q + (b*Q+row/8)*a.q_stride + (row&7)*128 + col;
        q[j] = pack(float(p[0]),float(p[1]));
    }
    float acc[64] = {}, mx[2] = {EMPTY,EMPTY}, den[2] = {};
    #pragma unroll 1
    for (int i=0; i<end-first; ++i) {
        const byte *k = panels+(i&1)*2*RAW;
        float x[32] = {};
        asm volatile("barrier.sync 1;" ::: "memory");
        matmul<false,SMALL>(x,q,k);
        // Two fragments per lane, each reduced within a group of four.
        // A query can span the last two pages. Mask both when necessary.
        int avail = len - (first+i)*64 - Q + 1;
        if (avail < 64) {
            #pragma unroll
            for (int j=0; j<32; ++j) {
                int col = c+(j>>2)*8+(j&1);
                if (col >= avail+min(r/8+((j>>1)&1),Q-1)) x[j] = EMPTY;
            }
        }
        #pragma unroll
        for (int u=0; u<2; ++u) {
            float m = mx[u];
            #pragma unroll
            for (int j=0; j<8; ++j) {
                int z=4*j+2*u;
                m = fmaxf(m,fmaxf(x[z],x[z+1]));
            }
            m = max4(m);
            // EMPTY rows have zero mass even when every logit is masked.
            float bias = m==EMPTY ? 0.f : -m*a.qk;
            float sum = 0.f;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                int z=4*j+2*u;
                x[z] = exp2f(fmaf(x[z],a.qk,bias));
                x[z+1] = exp2f(fmaf(x[z+1],a.qk,bias));
                sum += x[z]+x[z+1];
            }
            // Online maximum is common to a lane quartet. Defer the
            // denominator's quartet reduction until the end of the split.
            // Skip exp2f + 32 acc*=alpha multiplies when running max is unchanged.
            if (m > mx[u]) {
                float alpha = exp2f((mx[u]-m)*a.qk);
                den[u] *= alpha;
                mx[u] = m;
                #pragma unroll
                for (int j=0; j<16; ++j) {
                    acc[4*j+2*u] *= alpha;
                    acc[4*j+2*u+1] *= alpha;
                }
            }
            den[u] += sum;
        }
        u32 p[16];
        #pragma unroll
        for (int j=0; j<16; ++j) p[j]=pack(x[j*2],x[j*2+1]);
        matmul<true,SMALL>(acc,p,k+16384);
    }
    int ns=a.splits;
    #pragma unroll
    for (int u=0; u<2; ++u) {
        int row = r+8*u;
        float norm=sum4(den[u]);
        if (row<M) {
            float *o=row_part_base(a.part,b,M,row,ns)+(long long)s*128;
            #pragma unroll
            for (int j=0; j<16; ++j)
                *(float2*)(o+j*8+c)=make_float2(acc[4*j+2*u],acc[4*j+2*u+1]);
            if (c==0) {
                row_stats_base(a.part,b,M,row,ns)[s]=make_float2(mx[u],norm);
            }
        }
    }
}

template<int Q, typename T>
__global__ __launch_bounds__((Q==1?160:256),(Q==1?1:2)) void split_kv(Args a) {
    constexpr int NC = Q==1 ? 32 : 128;
    constexpr int NP = 128;
    extern __shared__ __align__(1024) byte shared[];
    int b=blockIdx.y, s=blockIdx.x;
    int len=max(0,a.lens[b]), pages=(len+63)/64;
    int eff_splits = min(a.splits, pages);
    // Inactive splits exit immediately with zero HBM writes;
    // merge reads [0, eff_splits).
    if (s>=eff_splits) return;
    int first=(s*pages)/eff_splits, end=((s+1)*pages)/eff_splits;
    byte *panels=shared+2*RAW;
    // Each verify block starts with 128 registers per thread. The two
    // 128-thread groups exchange registers within the CTA pool. 2 blocks
    // require 65,536 registers and 192 KiB (208 KiB for Q9) of dynamic SMEM.
    if (threadIdx.x>=NC) {
        if constexpr (Q==9)
            asm volatile("setmaxnreg.dec.sync.aligned.u32 96;" ::: "memory");
        else if constexpr (Q!=1)
            asm volatile("setmaxnreg.dec.sync.aligned.u32 64;" ::: "memory");
        producer<NP,Q,T>(a,threadIdx.x-NC,b,first,end,len,shared,panels);
    } else if constexpr (Q==1) {
        consumer<Q,true,T>(a,b,s,first,end,len,panels);
    } else {
        if constexpr (Q==9)
            asm volatile("setmaxnreg.inc.sync.aligned.u32 160;" ::: "memory");
        else
            asm volatile("setmaxnreg.inc.sync.aligned.u32 192;" ::: "memory");
        consumer<Q,false,T>(a,b,s,first,end,len,panels);
    }
}

template<typename T>
__global__ void merge(Args a, int M) {
    int r=blockIdx.x, b=blockIdx.y;
    int tid=threadIdx.x;
    int g=tid>>7;   // 0..3: 4 parallel split-reduction groups of 128 threads
    int d=tid&127;  // 0..127: head dimension
    int len=max(0,a.lens[b]), pages=(len+63)/64;
    int eff=min(a.splits, pages);
    if (eff==0) {
        if (g==0) {
            ((T*)a.out)[((b*M+r)/8)*a.out_stride+(r&7)*128+d]=T(0.f);
        }
        return;
    }
    const float *part_base=row_part_base(a.part,b,M,r,a.splits);
    const float2 *stats_base=row_stats_base(a.part,b,M,r,a.splits);
    __shared__ float weights[528], norm;
    __shared__ float red[3][128];
    // Warp 0 reads contiguous float2(m, l) stats
    // (16x fewer cache lines vs strided layout).
    if (tid<32) {
        float mx=EMPTY;
        for (int s=tid;s<eff;s+=32) {
            float2 st=stats_base[s];
            mx=fmaxf(mx,st.x);
        }
        #pragma unroll
        for (int k=16;k>0;k>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,k));
        float den=0.f;
        for (int s=tid;s<eff;s+=32) {
            float2 st=stats_base[s];
            float w=(st.y==0.f) ? 0.f : exp2f((st.x-mx)*a.qk);
            weights[s]=w;
            den=fmaf(st.y,w,den);
        }
        #pragma unroll
        for (int k=16;k>0;k>>=1) den+=__shfl_xor_sync(0xffffffff,den,k);
        if (tid==0) norm=(den==0.f) ? 0.f : a.vs/den;
    }
    __syncthreads();
    float acc=0.f;
    #pragma unroll 4
    for (int s=g;s<eff;s+=4) {
        float w=weights[s];
        if (w!=0.f) acc=fmaf(w,part_base[(long long)s*128+d],acc);
    }
    if (g>0) {
        red[g-1][d]=acc;
    }
    __syncthreads();
    if (g==0) {
        acc += red[0][d] + red[1][d] + red[2][d];
        ((T*)a.out)[((b*M+r)/8)*a.out_stride+(r&7)*128+d]=T(acc*norm);
    }
}

template<int Q, typename T>
int dispatch(const Args& a,int B,cudaStream_t stream,bool init) {
    constexpr int bytes=SMEM+(Q==9 ? 2048 : 0);
    if (init) {
        return cudaFuncSetAttribute(split_kv<Q,T>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    }
    constexpr int nt=128+(Q==1?32:128);
    split_kv<Q,T><<<dim3(a.splits,B),nt,bytes,stream>>>(a);
    cudaError_t err = cudaGetLastError();
    if (err!=cudaSuccess) return err;
    merge<T><<<dim3(8*Q,B),512,0,stream>>>(a,8*Q);
    return cudaGetLastError();
}
template<typename T>
int route(const Args& a,int b,int q,cudaStream_t stream,bool init) {
    switch (q) {
        case 1: return dispatch<1,T>(a,b,stream,init);
        case 7: return dispatch<7,T>(a,b,stream,init);
        case 8: return dispatch<8,T>(a,b,stream,init);
        case 9: return dispatch<9,T>(a,b,stream,init);
        default: return cudaErrorInvalidValue;
    }
}
extern "C" __attribute__((visibility("default")))
int ergo_launch(Args *a,int b,int q,int fp16,cudaStream_t stream,int init) {
    return fp16 ? route<__half>(*a,b,q,stream,init) : route<bf>(*a,b,q,stream,init);
}
"""


class _Args(ct.Structure):
    _fields_ = (
        [(name, ct.c_void_p) for name in ("q", "k", "v", "bt", "lens", "part", "out")]
        + [("page_stride", ct.c_longlong)]
        + [
            (name, ct.c_int)
            for name in (
                "token_stride",
                "q_stride",
                "out_stride",
                "bt_stride",
                "splits",
            )
        ]
        + [("qk", ct.c_float), ("vs", ct.c_float)]
    )


@functools.lru_cache(None)
def _build():
    from torch.utils.cpp_extension import load_inline

    path = load_inline(
        name="ergo_verify_sm90a_" + hashlib.sha256(_CUDA.encode()).hexdigest()[:12],
        cpp_sources="",
        cuda_sources=_CUDA,
        is_python_module=False,
        no_implicit_headers=True,
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_90a,code=sm_90a",
            "--use_fast_math",
            "-std=c++17",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ],
    )
    launch = ct.CDLL(path).ergo_launch
    launch.argtypes = [
        ct.POINTER(_Args),
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
        ct.c_int,
    ]
    launch.restype = ct.c_int
    return launch


@functools.lru_cache(None)
def _prepare(index):
    with torch.accelerator.device_index(index):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Call prepare() in this worker before capture")
        if torch.cuda.get_device_capability(index) != (9, 0):
            raise RuntimeError("Ergo verify requires SM90a")
        launch = _build()
        for width in (1, 7, 8, 9):
            for half in (0, 1):
                status = launch(ct.byref(_Args()), 0, width, half, None, 1)
                if status:
                    raise RuntimeError(f"CUDA shared memory setup failed: {status}")
        return launch


def prepare(device=None):
    """Call once in every TP worker after selecting the worker's CUDA device."""
    if isinstance(device, int):
        return _prepare(device)
    idx = torch.device(device).index if device is not None else None
    return _prepare(torch.accelerator.current_device_index() if idx is None else idx)


def split_count(batch):
    # Two full blocks/SM across H200's 132 SMs (264 CTAs) by default; configurable
    # up to 528 total CTAs via ERGO_V4_TOTAL_SPLITS / ERGO_V4_B1_SPLITS for long
    # B=1/B=2 contexts (inactive splits exit in 1 cycle with
    # eff_splits=min(splits, pages)).
    total_splits = int(os.environ.get("ERGO_V4_TOTAL_SPLITS", "264"))
    total_splits = max(1, min(528, total_splits))
    if batch == 1:
        b1_splits = int(os.environ.get("ERGO_V4_B1_SPLITS", str(total_splits)))
        return max(1, min(528, b1_splits))
    return max(1, min(528, total_splits // batch))


def _cache_view(x):
    if x.dtype == torch.uint8:
        x = x.view(torch.float8_e4m3fn)
    if x.dtype != torch.float8_e4m3fn:
        raise ValueError("cache must be E4M3FN")
    if x.ndim == 4 and x.shape[1:] in ((1, 64, 128), (64, 1, 128)):
        x = x.view(x.shape[0], 64, 128)
    if (
        x.ndim != 3
        or x.shape[1:] != (64, 128)
        or x.stride(-1) != 1
        or x.stride(1) % 16
        or x.stride(0) % 16
        or x.data_ptr() % 16
    ):
        raise ValueError("expected 16-byte aligned [pages,64,128] cache")
    return x


def run_v4(
    q,
    k_cache,
    v_cache,
    bt,
    seq_lens,
    softmax_scale,
    k_scale,
    v_scale,
    num_splits=None,
    *,
    out=None,
    workspace=None,
):
    """BF16/FP16 Q [batch,width,8,128], arbitrary GPU lengths, E4M3 K/V.

    K/V can be separate or the two strided halves of the vLLM cache.
    bt and seq_lens are device int32 tensors. Scalar scales must be host
    numbers. The workspace, if supplied, holds B*splits*width*8*132 floats.
    As in FlashInfer, callers must supply a valid block table for each length.
    """
    b, width, h, d = q.shape
    if (
        not q.is_cuda
        or q.dtype not in (torch.bfloat16, torch.float16)
        or (h, d) != (8, 128)
        or width not in (1, 7, 8, 9)
        or not 1 <= b <= 65535
    ):
        raise ValueError("expected CUDA BF16/FP16 [B,1|7|8|9,8,128]")
    n = split_count(b) if num_splits is None else num_splits
    if not isinstance(n, int) or not 1 <= n <= 528 or b * n * width * 8 * 132 >= 2**31:
        raise ValueError("invalid split count or workspace too large")
    if (
        bt.ndim != 2
        or bt.shape[0] < b
        or bt.stride(1) != 1
        or bt.dtype != torch.int32
        or seq_lens.dtype != torch.int32
        or seq_lens.shape != (b,)
        or seq_lens.stride(0) != 1
    ):
        raise ValueError(
            "expected int32 block tables [B, pages] and contiguous lengths [B]"
        )
    if any(
        isinstance(scale, torch.Tensor) for scale in (softmax_scale, k_scale, v_scale)
    ):
        raise TypeError("use host scale attributes, never .item() during capture")
    qk = float(softmax_scale * k_scale * math.log2(math.e))
    if not math.isfinite(qk) or qk <= 0 or not math.isfinite(v_scale):
        raise ValueError("invalid attention scales")
    k, v = _cache_view(k_cache), _cache_view(v_cache)
    if k.shape != v.shape or k.stride() != v.stride():
        raise ValueError("K and V must have the same shape and strides")
    if out is None:
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    if out.shape != q.shape or out.dtype != q.dtype:
        raise ValueError("output shape and dtype must match query")
    for t in (q, out):
        if (
            t.stride()[-2:] != (128, 1)
            or t.stride(1) < 1024
            or (b > 1 and t.stride(0) != width * t.stride(1))
        ):
            raise ValueError(
                "query and output need packed heads with a uniform token stride"
            )
    size = b * n * width * 8 * 132
    if workspace is None:
        workspace = torch.empty(size, device=q.device, dtype=torch.float32)
    if (
        workspace.dtype != torch.float32
        or workspace.numel() < size
        or not workspace.is_contiguous()
        or workspace.data_ptr() % 16
    ):
        raise ValueError("workspace must be contiguous aligned FP32 of sufficient size")
    tensors = (q, k, v, bt, seq_lens, workspace, out)
    if any(x.device != q.device for x in tensors):
        raise ValueError("all attention tensors must reside on the same device")
    args = _Args(
        *(x.data_ptr() for x in tensors),
        k.stride(0),
        k.stride(1),
        q.stride(1),
        out.stride(1),
        bt.stride(0),
        n,
        qk,
        float(v_scale),
    )
    with torch.accelerator.device_index(q.device.index):
        launch = _prepare(q.device.index)
        err = launch(
            ct.byref(args),
            b,
            width,
            q.dtype == torch.float16,
            torch.cuda.current_stream().cuda_stream,
            0,
        )
        if err:
            raise RuntimeError(f"Ergo attention CUDA launch failed: {err}")
    return out
