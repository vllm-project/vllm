# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HIP split-KV MFMA decode attention for gfx942.

The kernel covers head_size 512, GQA 8Q/2KV, bf16 KV, and block_size 16.
It uses cooperative K-to-LDS staging and fp32 partials across 64 KV segments.
The cache may use any layout with a stride-1 content dimension, K at content
offset 0, and V at offset 512.
"""

import torch

from vllm.platforms import current_platform

_KERNEL = None


def hd512_mfma_decode_available() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


_SRC = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

using bf16 = __hip_bfloat16;

typedef __attribute__((ext_vector_type(4))) float f32x4;
typedef __attribute__((ext_vector_type(2))) int i32x2;

__device__ __forceinline__ uint pkbf16(float a, float b) {
    return (unsigned)__bfloat16_as_ushort(__float2bfloat16(a))
         | ((unsigned)__bfloat16_as_ushort(__float2bfloat16(b)) << 16);
}

#define KDS_BYTES 16384

extern "C" __global__ void __launch_bounds__(256)
hd512_attn(const bf16* __restrict__ q,
        const bf16* __restrict__ kc,
        const int* __restrict__ bt,
        const int* __restrict__ seqk,
        float* __restrict__ part_o,
        float* __restrict__ part_ml,
        float scale,
        long v_delta, long k_blk, long k_slot, long k_hkv,
        int nseq, int segs, int bt_stride) {
    __shared__ char kds[KDS_BYTES];
    __shared__ float pofs[4][64];   // split-d partial S^T: [warp][16pos*4]
                     // NOTE: must NOT alias kds - warps can still be in their
                     // QK chunk loop (reading kds) when another warp writes.
    const int seq = blockIdx.x;
    const int kvh = blockIdx.y;
    const int seg = blockIdx.z;
    const int lane = threadIdx.x & 63;
    const int warp = threadIdx.x >> 6;
    const int gv = lane >> 4;          // 0..3, fragment group in both GEMMs
    const int nw = lane & 15;          // 0..15, q col (QK) / d mod16 (PV)

    const int slen = seqk[seq];
    const int nblk = (slen + 15) >> 4;
    const int tiles = (nblk + segs - 1) / segs;
    const int b0 = seg * tiles;
    const int b1 = min(nblk - b0, tiles) + b0;

    // partial offsets: [seq,kvh,seg,qh(4),(512|2)]
    const long tail = (((long)(seq * 2 + kvh) * segs + seg) * 4);
    if (b0 >= b1) {
        if (nw < 4) {
            if (gv == 0) {
                part_ml[(tail + lane) * 2] = -INFINITY;
                part_ml[(tail + lane) * 2 + 1] = 0.f;
            }
            float* po = part_o + (tail + nw) * 512 + 128 * warp + 4 * gv;
            #pragma unroll
            for (int c = 0; c < 8; ++c)
                *reinterpret_cast<float4*>(po + 16 * c) = float4{0, 0, 0, 0};
        }
        return;
    }

    const bf16* qrow = q + ((long)(seq * 8 + kvh * 4 + min(nw, 3))) * 512;
    const int* btrow = bt + (long)seq * bt_stride;

    float acc[8][4];
    #pragma unroll
    for (int c = 0; c < 8; ++c)
        #pragma unroll
        for (int t = 0; t < 4; ++t) acc[c][t] = 0.f;

    float m = -INFINITY, l = 1.0f;

    const int swz = 4 * ((lane & 15) & 3);   // fragment read: 4*(row&3)
    const int rld = warp;                     // loader: warp w+rows w, w+4, ...

    // load one block's K rows (coalesced, cooperative) into registers
    auto ldblk = [&](int b, uint4 raw[4]) {
        const bf16* kb = kc + (long)btrow[b] * k_blk + (long)kvh * k_hkv;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = rld + 4 * j;
            raw[j] = *reinterpret_cast<const uint4*>(
                kb + (long)r * k_slot + lane * 8);
        }
    };
    // write register block into LDS with the fragment swizzle
    auto stblk = [&](const uint4 raw[4]) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = rld + 4 * j;
            const int swj = 4 * (r & 3);
            char* dst = kds + r * 1024;
            *reinterpret_cast<uint2*>(dst + (((2 * lane + 0) ^ (swj & 15))) * 8)
                = uint2{raw[j].x, raw[j].y};
            *reinterpret_cast<uint2*>(dst + (((2 * lane + 1) ^ (swj & 15))) * 8)
                = uint2{raw[j].z, raw[j].w};
        }
    };

    {
        uint4 pf[4];
        ldblk(b0, pf);
        __syncthreads();
        stblk(pf);
    }

    for (int b = b0; b < b1; ++b) {
        __syncthreads();                      // stage visible / buffer free below
        uint4 pf[4];
        if (b + 1 < b1) ldblk(b + 1, pf);     // next stage issued before work
        const bf16* vbase = kc + (long)btrow[b] * k_blk + v_delta
                          + (long)kvh * k_hkv;

        // -- QK split-D: warp w covers chunks 8w..8w+7; partial S^T in LDS --
        f32x4 s = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int c2 = 0; c2 < 8; ++c2) {
            const int c = 8 * warp + c2;
            const int u = ((4 * c + gv) ^ (4 * ((lane & 15) & 3)));
            const uint2 ka = *reinterpret_cast<const uint2*>(
                kds + (lane & 15) * 1024 + u * 8);
            const uint2 qb = *reinterpret_cast<const uint2*>(
                qrow + 16 * c + 4 * gv);
            s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                *(i32x2*)&ka, *(i32x2*)&qb,
                f32x4{s[0], s[1], s[2], s[3]}, 0, 0, 0);
        }
        if (nw < 4) {
            float* plo = pofs[warp] + (gv * 4 + nw) * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) plo[i] = s[i];
        }
        __syncthreads();                      // kds reads done + partials staged
        if (b + 1 < b1) stblk(pf);            // stage b+1
        {
            float* pli = pofs[0] + (gv * 4 + nw) * 4;
            float a0 = pli[0], a1 = pli[1], a2 = pli[2], a3 = pli[3];
            #pragma unroll
            for (int w2 = 1; w2 < 4; ++w2) {
                const float* plw = pofs[w2] + (gv * 4 + nw) * 4;
                a0 += plw[0]; a1 += plw[1]; a2 += plw[2]; a3 += plw[3];
            }
            s[0] = a0; s[1] = a1; s[2] = a2; s[3] = a3;
        }

        // -- softmax over slots, valid-q lanes only ------------------------
        const int sl_lo = 4 * gv;             // slots b*16 + sl_lo + i
        const int lim = slen - 16 * b;        // valid slots in this block
        float sv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            sv[i] = (sl_lo + i < lim) ? s[i] * scale : -INFINITY;
        float mx = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3]));
        mx = fmaxf(mx, __shfl_xor_sync(~0ULL, mx, 16));
        mx = fmaxf(mx, __shfl_xor_sync(~0ULL, mx, 32));
        const float m_new = fmaxf(m, mx);
        const float alpha = __expf(m - m_new);
        float psum = 0.f;
        i32x2 pk;
        {
            float p[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                p[i] = __expf(sv[i] - m_new);
                psum += p[i];
            }
            pk.x = pkbf16(p[0], p[1]);
            pk.y = pkbf16(p[2], p[3]);
        }
        psum += __shfl_xor_sync(~0ULL, psum, 16);
        psum += __shfl_xor_sync(~0ULL, psum, 32);
        l = l * alpha + psum;
        m = m_new;

        // -- PV: warp w owns chunks 8w..8w+7; A2 = V^T fragments ----------
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d0 = 16 * (8 * warp + c) + nw;
            i32x2 a2;
            unsigned lo[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                lo[j] = (unsigned)*reinterpret_cast<const unsigned short*>(
                    vbase + (4 * gv + j) * k_slot + d0);
            }
            a2.x = lo[0] | (lo[1] << 16);
            a2.y = lo[2] | (lo[3] << 16);
            f32x4 a = {acc[c][0] * alpha, acc[c][1] * alpha,
                       acc[c][2] * alpha, acc[c][3] * alpha};
            a = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a2, pk, a, 0, 0, 0);
            acc[c][0] = a[0]; acc[c][1] = a[1];
            acc[c][2] = a[2]; acc[c][3] = a[3];
        }
    }

    // -- write partials -----------------------------------------------------
    if (nw < 4) {
        if (gv == 0) {
            part_ml[(tail + lane) * 2] = m;
            part_ml[(tail + lane) * 2 + 1] = l;
        }
        float* po = part_o + (tail + nw) * 512 + 128 * warp + 4 * gv;
        #pragma unroll
        for (int c = 0; c < 8; ++c)
            *reinterpret_cast<float4*>(po + 16 * c) =
                float4{acc[c][0], acc[c][1], acc[c][2], acc[c][3]};
    }
}

extern "C" __global__ void __launch_bounds__(64)
hd512_combine(bf16* __restrict__ out,
           const float* __restrict__ part_o,
           const float* __restrict__ part_ml,
           int nseq, int segs) {
    const int seq = blockIdx.x;
    const int head = blockIdx.y;
    const int kvh = head >> 2;
    const int warp = head & 3;
    const int lane = threadIdx.x;
    const long base = (((long)(seq * 2 + kvh) * segs) * 4 + warp);
    float mstar = -INFINITY;
    for (int sgm = 0; sgm < segs; ++sgm) {
        mstar = fmaxf(mstar, part_ml[(base + (long)sgm * 4) * 2]);
    }
    float acc[8] = {0.f};
    float lstar = 0.f;
    for (int sgm = 0; sgm < segs; ++sgm) {
        const long idx = base + (long)sgm * 4;
        float mm = part_ml[idx * 2];
        float ls = part_ml[idx * 2 + 1];
        if (mm == -INFINITY) continue;
        float w = __expf(mm - mstar);
        lstar += ls * w;
        const float* po = part_o + idx * 512 + lane * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += w * po[i];
    }
    float inv = (lstar == 0.f) ? 0.f : 1.0f / lstar;  // zero-length row -> 0
    bf16* op = out + ((long)(seq * 8 + head)) * 512 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) op[i] = __float2bfloat16(acc[i] * inv);
}

void launch_hd512(at::Tensor q, at::Tensor kc, at::Tensor bt,
                 at::Tensor seqk, at::Tensor part_o, at::Tensor part_ml,
                 at::Tensor out, double scale_d, long v_delta, long k_blk,
                 long k_slot, long k_hkv, long segs, long stream) {
    long nseq = q.size(0);
    float scale = (float)scale_d;
    dim3 grid(nseq, 2, segs);
    int bt_stride = (int)bt.stride(0);
    hd512_attn<<<grid, 256, 0, (hipStream_t)stream>>>(
        (const bf16*)q.data_ptr(), (const bf16*)kc.data_ptr(),
        (const int*)bt.data_ptr(),
        (const int*)seqk.data_ptr(),
        (float*)part_o.data_ptr(), (float*)part_ml.data_ptr(),
        scale, v_delta, k_blk, k_slot, k_hkv,
        (int)nseq, (int)segs, bt_stride);
    dim3 cgrid(nseq, 8, 1);
    hd512_combine<<<cgrid, 64, 0, (hipStream_t)stream>>>(
        (bf16*)out.data_ptr(), (const float*)part_o.data_ptr(),
        (const float*)part_ml.data_ptr(), (int)nseq, (int)segs);
}
"""

_CPP = """
#include <torch/extension.h>
void launch_hd512(at::Tensor q, at::Tensor kc, at::Tensor bt,
                 at::Tensor seqk, at::Tensor part_o, at::Tensor part_ml,
                 at::Tensor out, double scale, long v_delta, long k_blk,
                 long k_slot, long k_hkv, long segs, long stream);
"""


def hd512_get_kernel():
    """Compile (or fetch from the torch-extensions cache) the HIP module."""
    global _KERNEL
    if _KERNEL is None:
        import os

        from torch.utils.cpp_extension import load_inline

        # This CDNA builtin cannot be compiled for RDNA targets in a preset arch list.
        previous_arch = os.environ.get("PYTORCH_ROCM_ARCH")
        os.environ["PYTORCH_ROCM_ARCH"] = "gfx942"
        try:
            _KERNEL = load_inline(
                name="vllm_hd512_mfma_decode",
                cpp_sources=_CPP,
                cuda_sources=_SRC,
                functions=["launch_hd512"],
                with_cuda=True,
                extra_cuda_cflags=["-O3"],
                verbose=False,
            )
        finally:
            if previous_arch is None:
                os.environ.pop("PYTORCH_ROCM_ARCH")
            else:
                os.environ["PYTORCH_ROCM_ARCH"] = previous_arch
    return _KERNEL


#: Number of split-KV segments per sequence (fixed under CUDA graphs).
NUM_SEGMENTS = 64


def hd512_partial_scratch_shape(nseq: int) -> tuple[int, int]:
    """Elements of (part_o, part_ml) scratch for one decode batch."""
    return nseq * 2 * NUM_SEGMENTS * 4 * 512, nseq * 2 * NUM_SEGMENTS * 4 * 2


def hd512_decode_attention(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    part_o: torch.Tensor,
    part_ml: torch.Tensor,
    out: torch.Tensor,
    softmax_scale: float,
) -> None:
    """Split-KV MFMA decode attention.

    Args:
        q: [num_reqs, 8, 512] bf16, one query token per request.
        kv_cache: logical [num_blocks, 2, 16, 2*512] per-layer cache view
            (any physical layout with a stride-1 content dim: K at content
            offset 0, V at +512).
        block_table: [num_reqs, max_blocks] int32, 16-token blocks.
        seq_lens: [num_reqs] int32.
        part_o: fp32 partial-output scratch, partial_scratch_shape(max_reqs).
        part_ml: fp32 max/sum scratch, partial_scratch_shape(max_reqs).
        out: [num_reqs, 8, 512] bf16.
        softmax_scale: attention scale.

    """
    strides = kv_cache.stride()
    assert kv_cache.dtype == torch.bfloat16 and strides[3] == 1, (
        "hd512_mfma_decode requires a bf16 cache with a stride-1 content dim"
    )
    stream = torch.accelerator.current_stream().native_handle
    hd512_get_kernel().launch_hd512(
        q,
        kv_cache,
        block_table,
        seq_lens,
        part_o,
        part_ml,
        out,
        softmax_scale,
        512 * strides[3],  # V delta in elements within the content dim
        strides[0],  # block stride
        strides[2],  # slot (N) stride
        strides[1],  # kv-head (H) stride
        NUM_SEGMENTS,
        stream,
    )
