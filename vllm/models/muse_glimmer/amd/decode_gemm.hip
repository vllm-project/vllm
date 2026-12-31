// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// y[m, n] = G * sum_k x[m, k] * w[n, k], BF16 activations, NVFP4 weights (E2M1, an E4M3 scale per 16), M <= 16.
//
// A workgroup (16 waves, one a CU) holds one part of K, all of it unless `merge`, sliced over its waves. A wave keeps its
// slice of the activations in registers and streams the weights of one tile of N (16 outputs) after another, so a call
// loads the activations once a workgroup and every weight once. The weights set the time: 5 of the 5.8 TB/s a plain
// reader gets, so everything here serves to keep their loads in flight.
// - K is cut into K-tiles of 128. The first `wb` waves take `xb` of them and the others `xs`, so that every SIMD (waves
//   i % 4) has the same work. The oldest waves, which a SIMD serves first, have the larger slices.
// - The registers of a K-tile are refilled as soon as it is decoded, with the same K-tile of the next tile of N.
// - The waves' partial sums of a tile meet in LDS. A workgroup with at most `slots` tiles adds them up after a barrier.
//   With `ring` the slots are reused, and the waves with the smaller slices, which have registers to spare, take turns to
//   add up a finished tile.
// - `merge`: each workgroup writes its part of a tile to a workspace, and the last one to arrive adds the parts.
// No workgroup waits for another one, so any number of them can be resident.
//
// Weights [nt][kt][64 lanes][16 B]: lane 16 g + c holds row 16 t + c, k in [128 j + 32 g, +32).
// Scales  [nt][kt K-tiles of 128 B]: a slice of XK K-tiles is [64 lanes][2 XK B], the lane's two scales a K-tile.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <utility>

#define DEV static __device__ __forceinline__
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef unsigned int v4u __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef __bf16 v2bf __attribute__((ext_vector_type(2)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef unsigned short v2u __attribute__((ext_vector_type(2)));
typedef __amdgpu_buffer_rsrc_t rsrc_t;
// Typed as LDS: a volatile access through a generic pointer stays a flat one, which waits for the weights in flight.
typedef __attribute__((address_space(3))) volatile int lds_int;

namespace {

constexpr int WAVES = 16;

struct Cfg
{
    int wb, xb, xs; // the first wb waves hold xb K-tiles, the others xs
    int ahead;      // tiles of N whose weights are loaded before the first is computed: 1, or 2 when a workgroup has 2
    int slots;      // tiles of N in LDS
    bool ring, merge;
    bool xfirst; // a barrier between the workgroup's activation loads and its first weight load
    int lock;    // a barrier every `lock` tiles, 0 for none
};
constexpr int part_tiles(const Cfg& c) { return c.wb * c.xb + (WAVES - c.wb) * c.xs; }

struct Args
{
    const uint8_t *x, *w, *s;
    const float* g;
    uint8_t* y;
    uint8_t* parts;    // merge: [parts][nt][64 lanes] v4f
    unsigned* arrived; // merge: [nt], 0 between calls
    int m, n, kt;   // rows, outputs, K-tiles
    int own, extra; // tiles of N of a workgroup, and how many workgroups have one more
};

DEV rsrc_t rsrc(const void* p, int n = -1) { return __builtin_amdgcn_make_buffer_rsrc((void*)p, (short)0, n, 0x00020000); }
#define LOAD16(d, v, s, aux) __builtin_bit_cast(v4i, __builtin_amdgcn_raw_buffer_load_b128(d, v, s, aux))
constexpr int STREAM = 2; // nt: a weight line is used once
// Partial sums cross XCDs, whose L2s are not coherent. A device-scope fence would write back the whole L2 (30 us a call);
// sc0|sc1 on the partial sums' own stores and loads writes and reads through (as AITER's splitk_epilogue.py does).
constexpr int THROUGH = 0x11;

DEV void wait_stores() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
// The compiler's scheduler moves nothing across it.
DEV void fence() { __builtin_amdgcn_sched_barrier(0); }
// The wave's LDS operations are done, then the barrier. Loads of weights stay in flight (unlike __syncthreads).
DEV void lds_barrier() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
DEV void order_lds() { asm volatile("" ::: "memory"); } // a wave's LDS operations execute in program order

template <int N>
struct Int
{
    static constexpr int value = N;
};
template <int N, class F>
DEV void static_for(F&& f)
{
    [&]<int... I>(std::integer_sequence<int, I...>) { (f(Int<I>{}), ...); }(std::make_integer_sequence<int, N>{});
}

// 8 BF16 values times 2^-e, as F16: exact unless the result is under F16's normal range. lo and hi are the BF16 pairs
// (2^-e, 0) and (0, 2^-e), so a dot2 gives one value as F32.
// One block of assembly: a dot2's result needs 3 wait states before another VALU instruction reads or overwrites it, and
// the compiler does not see hazards of inline assembly. Each conversion here comes 3 instructions after its last dot2.
// Do not write it with __builtin_amdgcn_fdot2_f32_bf16 in a loop over the elements: clang 24 casts one of the four.
DEV v4i cast16(v4i x, uint32_t lo, uint32_t hi)
{
    int a = x.x, b = x.y, c = x.z, d = x.w, p, q, r, t;
    asm("v_dot2_f32_bf16 %4, %0, %8, 0\n\t"
        "v_dot2_f32_bf16 %5, %1, %8, 0\n\t"
        "v_dot2_f32_bf16 %6, %2, %8, 0\n\t"
        "v_dot2_f32_bf16 %7, %3, %8, 0\n\t"
        "v_dot2_f32_bf16 %0, %0, %9, 0\n\t"
        "v_dot2_f32_bf16 %1, %1, %9, 0\n\t"
        "v_dot2_f32_bf16 %2, %2, %9, 0\n\t"
        "v_dot2_f32_bf16 %3, %3, %9, 0\n\t"
        "v_cvt_pkrtz_f16_f32 %0, %4, %0\n\t"
        "v_cvt_pkrtz_f16_f32 %1, %5, %1\n\t"
        "v_cvt_pkrtz_f16_f32 %2, %6, %2\n\t"
        "v_cvt_pkrtz_f16_f32 %3, %7, %3"
        : "+v"(a), "+v"(b), "+v"(c), "+v"(d), "=&v"(p), "=&v"(q), "=&v"(r), "=&v"(t)
        : "v"(lo), "v"(hi));
    return v4i{a, b, c, d};
}

// 8 E2M1 values times their scale, exact in F16 (6 significant bits)
DEV v8h decode(uint32_t d, v2h sc, float one)
{
    const v2h a = __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(d, one, 0) * sc, b = __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(d, one, 1) * sc;
    const v2h c = __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(d, one, 2) * sc, e = __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(d, one, 3) * sc;
    return v8h{a[0], a[1], b[0], b[1], c[0], c[1], e[0], e[1]};
}

// 1.0, a value of its own at each call. The last tile starts with the same decodes as the loop's; without this the
// compiler computes them ahead of the branch, where they do not fit the registers.
DEV float own_one()
{
    float one;
    asm volatile("s_mov_b32 %0, 1.0" : "=s"(one));
    return one;
}

template <Cfg C>
struct Workgroup
{
    static constexpr int PW = C.slots * 64 > 256 ? C.slots * 64 : 256; // v4i of a wave in LDS; also stages its activations
    const Args& a;
    v4i* lds;
    lds_int *count, *freed; // ring: waves done with the slot's tile; how often the slot was reduced
    int lane, wave, part, nparts, first, own;
    float gscale;

    // Add up the partial sums of the workgroup's tile j and store it as BF16.
    __device__ __forceinline__ void reduce(int slot, int j) const
    {
        const int t = first + j;
        v4f sum = {0, 0, 0, 0};
#pragma unroll
        for(int k = 0; k < WAVES; k++)
        {
            sum += __builtin_bit_cast(v4f, lds[k * PW + slot * 64 + lane]);
            if constexpr(C.ring) // activations and weights are live here: two partial sums at once, added right away
                if(k % 2 == 1) asm volatile("" : "+v"(sum));
        }
        if constexpr(C.merge)
        {
            const int plane = a.n * 64; // bytes of a part
            const rsrc_t ws = rsrc(a.parts);
            __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v4u, sum), ws, lane * 16, part * plane + t * 1024, THROUGH);
            wait_stores();
            unsigned before = 0;
            if(lane == 0) before = atomicInc(a.arrived + t, nparts - 1); // back to 0 at the last part
            if(__builtin_amdgcn_readfirstlane(before) != (unsigned)nparts - 1) return;
            sum = v4f{0, 0, 0, 0};
            for(int p = 0; p < nparts; p++) // one order: the same bits whoever is last
                sum += __builtin_bit_cast(v4f, LOAD16(ws, lane * 16, p * plane + t * 1024, THROUGH));
        }
        const int row = lane & 15;
        const v2bf lo = {(__bf16)sum[0], (__bf16)sum[1]}, hi = {(__bf16)sum[2], (__bf16)sum[3]};
        if(row < a.m)
            *(v2i*)(a.y + ((size_t)row * a.n + 16 * t + 4 * (lane >> 4)) * 2) = v2i{__builtin_bit_cast(int, lo), __builtin_bit_cast(int, hi)};
    }

    // One wave, with the XK K-tiles from k0 on (of all K).
    template <int XK>
    __device__ __forceinline__ void run(int k0) const
    {
        static_assert(XK >= 1 && XK <= 4 && (C.ahead == 1 || C.ahead == 2));
        const rsrc_t wd = rsrc(a.w), sd = rsrc(a.s), xd = rsrc(a.x, a.m * a.kt * 256); // rows past M read as zeros
        // Activations: 16 rows x 64 B a load, two loads a cache line (the MFMA's own order would ask for it four times).
        v4i x[XK][4];
#pragma unroll
        for(int i = 0; i < XK; i++)
#pragma unroll
            for(int q = 0; q < 4; q++) x[i][q] = LOAD16(xd, (lane >> 2) * a.kt * 256 + (lane & 3) * 16 + q * 64 + i * 256, k0 * 256, 0);
        fence();
        if constexpr(C.ring)
        {
            if(wave == 0 && lane < C.slots)
            {
                count[lane] = 0;
                freed[lane] = 0;
            }
        }
        if constexpr(C.ring || C.xfirst) lds_barrier();

        v4i wb[C.ahead][XK];
        uint32_t scales[C.ahead][(XK + 1) / 2];
        // The offsets are all scalar, so no lane register holds them.
        auto load_scales = [&](int r, int t) {
            const int so = (t * a.kt + k0) * 128;
            if constexpr(XK == 1)
                scales[r][0] = __builtin_amdgcn_raw_buffer_load_b16(sd, lane * 2, so, STREAM);
            else if constexpr(XK == 2)
                scales[r][0] = __builtin_amdgcn_raw_buffer_load_b32(sd, lane * 4, so, STREAM);
            else // XK 3: 6 bytes a lane, read as 8
            {
                const v2i v = __builtin_bit_cast(v2i, __builtin_amdgcn_raw_buffer_load_b64(sd, lane * 2 * XK, so, STREAM));
                scales[r][0] = v.x, scales[r][1] = v.y;
            }
        };
        auto load_weights = [&](int r, int i, int t) { wb[r][i] = LOAD16(wd, lane * 16, (t * a.kt + k0 + i) * 1024, STREAM); };
#pragma unroll
        for(int r = 0; r < C.ahead; r++)
        {
            load_scales(r, first + r);
#pragma unroll
            for(int i = 0; i < XK; i++) load_weights(r, i, first + r);
        }
        fence();

        // The activations into the MFMA's operand order through the wave's own LDS: lane 16 g + c, load q: row c, k in
        // [32 g + 8 q, +8).
        v4i* const mine = lds + wave * PW;
#pragma unroll
        for(int i = 0; i < XK; i++)
        {
#pragma unroll
            for(int q = 0; q < 4; q++) mine[q * 64 + (lane & 60) + ((lane + (lane >> 4)) & 3)] = x[i][q];
            __syncwarp();
#pragma unroll
            for(int q = 0; q < 4; q++) x[i][q] = mine[(lane >> 4) * 64 + (lane & 15) * 4 + ((q + ((lane & 15) >> 2)) & 3)];
            __syncwarp();
            fence();
        }
        // Each row times a power of two, cast to F16. The exponent comes from the wave's sum of squares S of the row,
        // which the matrix unit gives as the diagonal of X X^T: |x| <= sqrt(S) < 2^(E / 2), so 2^-e with
        // e = ceil(E / 2) - 15 keeps |x| 2^-e under 2^15. An S that is not finite takes the row's largest exponent.
        v4f gram = {0, 0, 0, 0};
#pragma unroll
        for(int i = 0; i < XK; i++)
#pragma unroll
            for(int q = 0; q < 4; q++)
            {
                const v8bf v = __builtin_bit_cast(v8bf, x[i][q]);
                gram = __builtin_amdgcn_mfma_f32_16x16x32_bf16(v, v, gram, 0, 0, 0);
            }
        // lane 16 g + c holds entries (4 g + v, c), so row c's is in lane 16 (c / 4) + c, entry c % 4
        const float diag = (lane & 2) ? ((lane & 1) ? gram[3] : gram[2]) : ((lane & 1) ? gram[1] : gram[0]);
        const float sq = __shfl(diag, 16 * ((lane & 15) >> 2) + (lane & 15), 64);
        int e = sq < 0x1p-125f ? -78 : ((__builtin_amdgcn_frexp_expf(sq) + 1) >> 1) - 15;
        if(__builtin_expect(__ballot(!(sq < __builtin_inff())) != 0, 0))
        {
            v2u top = {0, 0};
#pragma unroll
            for(int i = 0; i < XK; i++)
#pragma unroll
                for(int q = 0; q < 4; q++)
#pragma unroll
                    for(int v = 0; v < 4; v++) top = __builtin_elementwise_max(top, __builtin_bit_cast(v2u, x[i][q][v] & 0x7fff7fff));
            int l = max((int)top.x, (int)top.y) >> 7;
            l = max(l, __shfl_xor(l, 16, 64));
            l = max(l, __shfl_xor(l, 32, 64));
            e = max(min(l, 254), 30) - 142;
        }
        const float back = __int_as_float((e + 127) << 23) * gscale;
        const uint32_t down = (127 - e) << 7; // 2^-e in BF16
#pragma unroll
        for(int i = 0; i < XK; i++)
#pragma unroll
            for(int q = 0; q < 4; q++) x[i][q] = cast16(x[i][q], down, down << 16);
        fence();

        // ring: this wave reduces the workgroup's tiles due, due + WORKERS, ... once every wave is done with them.
        constexpr int WORKERS = WAVES - C.wb;
        constexpr bool WORKS = C.ring && XK == C.xs;
        static_assert(!C.ring || (C.xs != C.xb && C.slots <= WORKERS), "a worker has at most one tile in the ring");
        int due = wave - C.wb;
        auto duty = [&]() -> bool {
            if constexpr(WORKS)
            {
                const int slot = due % C.slots, turn = due / C.slots;
                if(__builtin_amdgcn_readfirstlane(freed[slot]) != turn || __builtin_amdgcn_readfirstlane(count[slot]) != WAVES) return false;
                fence();
                reduce(slot, due);
                order_lds();
                if(lane == 0)
                {
                    count[slot] = 0;
                    order_lds();
                    freed[slot] = turn + 1;
                }
                due += WORKERS;
                fence();
                return true;
            }
            return false;
        };

        // The workgroup's tile j, its weights in buffers R. REFILL: each K-tile's registers take tile j + 1's as soon as
        // they are decoded, so loads are always in flight, in the order of use.
        auto compute = [&](auto refill, auto group, int j, float one) {
            constexpr int R = decltype(group)::value;
            uint32_t sc[(XK + 1) / 2];
#pragma unroll
            for(int i = 0; i < (XK + 1) / 2; i++) sc[i] = scales[R][i];
            v4f acc = {0, 0, 0, 0};
            static_for<XK>([&](auto ic) {
                constexpr int i = decltype(ic)::value;
                const v2h sp = (i & 1) ? __builtin_amdgcn_cvt_scalef32_pk_f16_fp8(sc[i / 2], one, 1)
                                       : __builtin_amdgcn_cvt_scalef32_pk_f16_fp8(sc[i / 2], one, 0);
#pragma unroll
                for(int q = 0; q < 4; q++)
                {
                    const v8h wv = decode(wb[R][i][q], q < 2 ? sp.xx : sp.yy, one);
                    acc = __builtin_amdgcn_mfma_f32_16x16x32_f16(wv, __builtin_bit_cast(v8h, x[i][q]), acc, 0, 0, 0);
                }
                if constexpr(decltype(refill)::value)
                {
                    fence();
                    if constexpr(i == 0) load_scales(R, first + j + 1);
                    load_weights(R, i, first + j + 1);
                    fence();
                }
            });
            const v4i sum = __builtin_bit_cast(v4i, acc * back);
            fence();
            if constexpr(C.ring)
            {
                const int slot = j % C.slots, turn = j / C.slots;
                // While the slot's last tile is not reduced: a wave with a duty does it here too, so no wave waits for one
                // that waits.
                for(bool stored = false; !stored;)
                {
                    if(__builtin_amdgcn_readfirstlane(freed[slot]) == turn)
                    {
                        lds[wave * PW + slot * 64 + lane] = sum;
                        order_lds();
                        if(lane == 0) (void)__atomic_fetch_add(count + slot, 1, __ATOMIC_RELAXED);
                        stored = true;
                    }
                    else
                        __builtin_amdgcn_s_sleep(1);
                    duty();
                }
            }
            else
                lds[wave * PW + j * 64 + lane] = sum;
            if constexpr(C.lock > 0)
                if(j % C.lock == C.lock - 1) lds_barrier();
        };

        if constexpr(C.ahead == 2) // exactly two tiles
        {
            compute(Int<0>{}, Int<0>{}, 0, 1.0f);
            compute(Int<0>{}, Int<1>{}, 1, 1.0f);
        }
        else
        {
            for(int j = 0; j + 1 < own; j++) compute(Int<1>{}, Int<0>{}, j, 1.0f);
            compute(Int<0>{}, Int<0>{}, own - 1, own_one());
        }
        if constexpr(WORKS)
            while(due < own)
                if(!duty()) __builtin_amdgcn_s_sleep(1);
    }
};

template <Cfg C>
__global__ __launch_bounds__(64 * WAVES) __attribute__((amdgpu_waves_per_eu(4))) void decode_gemm(Args a)
{
    using W = Workgroup<C>;
    __shared__ v4i lds[WAVES * W::PW];
    lds_int *count = nullptr, *freed = nullptr;
    if constexpr(C.ring) // 10 slots without them fill the LDS
    {
        __shared__ int flags[2][C.slots];
        count = (lds_int*)flags[0], freed = (lds_int*)flags[1];
    }
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), id = blockIdx.y;
    const W g{a, lds, count, freed, (int)threadIdx.x & 63, wave, (int)blockIdx.x, (int)gridDim.x, id * a.own + min(id, a.extra), a.own + (id < a.extra), a.g[0]};
    const int from = blockIdx.x * part_tiles(C);
    if constexpr(C.wb < WAVES)
    {
        if(wave < C.wb)
            g.template run<C.xb>(from + wave * C.xb);
        else
            g.template run<C.xs>(from + C.wb * C.xb + (wave - C.wb) * C.xs);
    }
    else
        g.template run<C.xb>(from + wave * C.xb);
    if constexpr(!C.ring)
    {
        lds_barrier();
        for(int j = wave; j < g.own; j += WAVES) g.reduce(j, j);
    }
}

template <Cfg C>
int launch(hipStream_t stream, Args a, int workgroups)
{
    const int nt = a.n / 16, parts = a.kt / part_tiles(C);
    a.own = nt / workgroups, a.extra = nt % workgroups;
    const int most = a.own + (a.extra > 0);
    if(a.n % 16 || a.kt % part_tiles(C) || (parts > 1) != C.merge) return hipErrorInvalidValue;
    if(a.own < 2 || (!C.ring && most > C.slots) || (C.ahead == 2 && most != 2)) return hipErrorInvalidValue;
    (void)hipGetLastError(); // an earlier call's error is not this launch's
    hipLaunchKernelGGL((decode_gemm<C>), dim3(parts, workgroups), dim3(64 * WAVES), 0, stream, a);
    return hipGetLastError();
}

} // namespace

extern "C" {

// One launch of up to 16 rows: y [m, n] BF16 from x [m, k] BF16, the packed codes w and scales s, and the FP32 scale g.
// parts and arrived are the workspace of K 19968, null for the other shapes. Returns the launch's hipError_t.
// The slices are those decode_gemm.py orders the scales for: 4 K-tiles for the first 4 waves and 3 for the others, or 2
// for each. 256 workgroups for the 256 CUs of an MI355X; a GPU with fewer CUs runs them in turn.
int muse_glimmer_decode_gemm(const void* x, const void* w, const void* s, const void* g, void* y, void* parts, void* arrived,
                             int m, int n, int k, hipStream_t stream)
{
    const Args a = {(const uint8_t*)x, (const uint8_t*)w, (const uint8_t*)s, (const float*)g, (uint8_t*)y,
                    (uint8_t*)parts, (unsigned*)arrived, m, n, k / 128, 0, 0};
    if(m < 1 || m > 16) return hipErrorInvalidValue;
    //                                         wb xb xs ahead slots ring  merge  xfirst lock
    if(n == 39936 && k == 6656) return launch<Cfg{4, 4, 3, 1, 10, false, false, false, 0}>(stream, a, 256);
    if(n == 6656 && k == 19968) return launch<Cfg{4, 4, 3, 1, 5, false, true, true, 0}>(stream, a, 85);
    if(n == 8704 && k == 6656) return launch<Cfg{4, 4, 3, 1, 3, false, false, true, 1}>(stream, a, 256);
    if(n == 6656 && k == 4096) return launch<Cfg{16, 2, 2, 2, 2, false, false, false, 0}>(stream, a, 208);
    if(n == 202048 && k == 6656) return launch<Cfg{4, 4, 3, 1, 8, true, false, false, 0}>(stream, a, 256);
    return hipErrorInvalidValue;
}

} // extern "C"
