// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// y[m, n] = G / GX * sum_k x[m, k] * w[n, k] for 17 to 128 rows, NVFP4 weights and scales in the orders of decode_gemm.py's `pack` and
// `pack_scales`. The activations are BF16, or F16 for activations that were rounded to NVFP4: E2M1 times its E4M3 scale is exact in F16.
//
// A workgroup owns NW * CT tiles of N (16 outputs each). Its waves split them in NW groups, K in KW ranges and the rows in RW groups of RT tiles
// of 16; KP workgroups share K. A wave walks its range of K in steps of 128 and multiplies a step's activations with the weights of its CT tiles.
// - The matrix unit and the loads of a compute unit are both close to their limit here, so everything serves to overlap them. Weights and
//   activations are loaded two steps ahead, and the loads and the weights' decode sit between the matrix instructions.
// - The NW waves that need the same activations load a part each and share them through the LDS, with a barrier a step.
// - A load costs a compute unit about 26 cycles whether it brings 2 or 16 bytes a lane, so a slice of the scales is one load of 8 bytes a lane.
// - The steps are unrolled: with a loop the compiler cannot tell which loads have arrived, and waits for more of them than it needs.
// - The waves' partial sums meet in the LDS, a row tile at a time. With KP > 1 they go to a workspace, and the last workgroup to arrive adds them.
//   All sums have one order, so a call's bits do not depend on timing. No workgroup waits for another one.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <utility>

#define DEV static __device__ __forceinline__
#define LAMBDA __attribute__((always_inline))
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef unsigned int v4u __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef __bf16 v2bf __attribute__((ext_vector_type(2)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
typedef __amdgpu_buffer_rsrc_t rsrc_t;

namespace {

struct Cfg
{
    int rt, rw;     // tiles of 16 rows a wave, and waves the rows are split over
    int ct, nw;     // tiles of N a wave, and waves they are split over
    int kw, kp;     // waves and workgroups K is split over
    int runs;       // runs of K-tiles a wave
    bool half;      // F16 instead of BF16
    bool pairs;     // the slices of the scales hold 2 K-tiles (K 4096), not 4 and 3
};
constexpr int run_tiles(const Cfg& c) { return c.pairs ? 8 : 13; }
constexpr int DEPTH = 2;
constexpr int LDS_VEC = 163840 / 16; // the LDS of a compute unit, in v4i

struct Args
{
    const uint8_t *x, *w, *s;
    const float *g, *gx; // the weight's global scale, and the activations' (null: 1)
    uint8_t* y;
    uint8_t* parts;    // KP > 1: [KP][nt][row tiles][64 lanes] v4f
    unsigned* arrived; // KP > 1: [groups of NW * CT tiles][waves], 0 between calls
    int m, n, kt;      // rows, outputs, K-tiles
};

DEV rsrc_t rsrc(const void* p, int n) { return __builtin_amdgcn_make_buffer_rsrc((void*)p, (short)0, n, 0x00020000); }
#define LOAD16(d, v, s, aux) __builtin_bit_cast(v4i, __builtin_amdgcn_raw_buffer_load_b128(d, v, s, aux))
constexpr int STREAM = 2;     // nt: a weight line is used once
constexpr int THROUGH = 0x11; // sc0|sc1: partial sums cross XCDs, whose L2s are not coherent (as in decode_gemm.hip)
// The compiler's scheduler moves nothing across it.
DEV void fence() { __builtin_amdgcn_sched_barrier(0); }
// The wave's LDS operations are done, then the barrier. Loads from memory stay in flight.
DEV void lds_barrier() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }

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

// 1.0, a value of its own at each call: a scale is converted again for each use, or the result would hold registers in between.
DEV float own_one()
{
    float one;
    asm volatile("s_mov_b32 %0, 1.0" : "=s"(one));
    return one;
}

// Emits the instruction that computes v here: the compiler would sink it to its use, where the matrix unit waits for it.
// The instruction itself is never inline assembly, since the compiler does not see that a matrix instruction before or after needs wait states.
template <class T>
DEV void pin(T& v) { asm volatile("" : "+v"(v)); }

// Eight E2M1 values times their scale, exact in BF16 and in F16 (6 significant bits), one instruction at a time, to place them between matrix
// instructions. `sc` holds a lane's two scales in its half HALFWORD, and `second` picks one.
template <bool HALF>
struct Decode
{
    static constexpr int OPS = HALF ? 9 : 13;
    v2f pair[2], scale32;
    v2h value[4], scale16;

    template <int I, int HALFWORD>
    __device__ __forceinline__ void op(uint32_t d, uint32_t sc, bool second, float one, v4i& out)
    {
        if constexpr(HALF)
        {
            if constexpr(I == 0)
                scale16 = __builtin_amdgcn_cvt_scalef32_pk_f16_fp8(sc, 1.0f, HALFWORD);
            else if constexpr(I <= 4)
                value[I - 1] = __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(d, 1.0f, I - 1);
            else
            {
                int v = __builtin_bit_cast(int, (v2h)(value[I - 5] * (second ? scale16.yy : scale16.xx)));
                pin(v);
                out[I - 5] = v;
            }
        }
        else if constexpr(I == 0)
        {
            scale32 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp8(sc, one, HALFWORD);
            // Both halves of a pair are scaled by the lower half. With two waves a SIMD, MI355X gave wrong products in this kernel, others at
            // each call, when the instruction read the scale's upper half for both.
            if(second)
            {
                scale32 = scale32.yy;
                pin(scale32);
            }
        }
        else // twice: convert two pairs to F32, scale them, and take their upper halves, which are BF16
        {
            constexpr int half = (I - 1) / 6, at = (I - 1) % 6, p = at & 1;
            if constexpr(at < 2)
                pair[p] = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(d, 1.0f, half * 2 + p);
            else if constexpr(at < 4)
            {
                pair[p] *= scale32.xx;
                pin(pair[p]);
            }
            else
            {
                const v2i bits = __builtin_bit_cast(v2i, pair[p]); // as a whole: clang casts the wrong element of a pair
                int v = __builtin_amdgcn_perm(bits.y, bits.x, 0x07060302);
                pin(v);
                out[half * 2 + p] = v;
            }
        }
    }

    template <int FROM, int TO, int HALFWORD>
    __device__ __forceinline__ void ops(uint32_t d, uint32_t sc, bool second, float one, v4i& out)
    {
        if constexpr(FROM < TO)
        {
            op<FROM, HALFWORD>(d, sc, second, one, out);
            ops<FROM + 1, TO, HALFWORD>(d, sc, second, one, out);
        }
    }
};

// A slice of the scales: 2 bytes a lane for each of its K-tiles, together. A run of K-tiles is whole slices: 4, 3, 3 and 3, or 2, 2, 2 and 2.
struct Slice
{
    int id, at, len; // of a step: its slice, its place in it, and the slice's K-tiles
};
template <Cfg C>
constexpr Slice slice_of(int step)
{
    const int run = step / run_tiles(C), i = step % run_tiles(C);
    if(C.pairs) return {run * 4 + i / 2, i % 2, 2};
    return i < 4 ? Slice{run * 4, i, 4} : Slice{run * 4 + 1 + (i - 4) / 3, (i - 4) % 3, 3};
}

template <Cfg C>
__global__ __launch_bounds__(C.nw * C.rw * C.kw * 64) void wide_gemm(Args a)
{
    constexpr int RT = C.rt, CT = C.ct, WAVES = C.nw * C.rw * C.kw, RUN = run_tiles(C), STEPS = C.runs * RUN;
    constexpr int XT = RT / C.nw, XL = XT * 4; // row tiles of activations that a wave loads, and its loads a step
    constexpr int TILE = 320, GROUP = RT * TILE;
    static_assert(RT % C.nw == 0 && 2 * C.rw * C.kw * GROUP <= LDS_VEC && WAVES * CT * 64 <= LDS_VEC);
    // All of the LDS, so that a compute unit holds one workgroup.
    __shared__ v4i lds[LDS_VEC];
    const int lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int kw = wave % C.kw, rw = wave / C.kw % C.rw, nw = wave / (C.kw * C.rw), part = blockIdx.x, nt = a.n / 16;
    const int first = (blockIdx.y * C.nw + nw) * CT, row0 = rw * RT * 16; // the wave's first tile of N and first row
    const int c = lane & 15, g = lane >> 4;

    const int run0 = (part * C.kw + kw) * C.runs;
    auto tile_of = [&](int step) LAMBDA -> int { // the K-tile of a step
        const unsigned run = run0 + step / RUN, i = step % RUN, r = run & 3;
        if constexpr(C.pairs) return run * RUN + i;
        return (run >> 2) * 52 + (i < 4 ? 4 * r + i : 12 + 9 * r + i); // of each 52: 4 slices of 4 K-tiles, then 12 of 3
    };
    // A buffer's bounds check leaves out the scalar offset, so it only holds for what is in the lane's: a row tile has a buffer of its own, whose
    // rows past M read as zeros, and tiles of N past the end read the last one. Their results are not stored.
    const int xrow = a.kt * 256; // bytes of a row
    auto x_of = [&](int tile) LAMBDA {
        const int row = row0 + 16 * (nw * XT + tile);
        return rsrc(a.x + (size_t)row * xrow, row < a.m ? (a.m - row) * xrow : 0);
    };
    auto n_tile = [&](int i) LAMBDA { return first + i < nt ? first + i : nt - 1; };
    const rsrc_t wd = rsrc(a.w, nt * a.kt * 1024), sd = rsrc(a.s, nt * a.kt * 128 + 16);

    // A chunk is 8 values of K. Load q of a row tile brings 16 rows of 64 B: lane 4 row + b has chunk 4 q + b. The matrix unit takes chunk
    // 4 g + q of row c in lane 16 g + c as operand q. In the LDS chunk 4 g + b of a row is at row + 20 b + 80 g, which keeps any 16
    // neighbouring lanes of a load, a write and a read in different banks and takes one address for each of them.
    const int from = (lane >> 2) * a.kt * 256 + (lane & 3) * 16, in = (lane >> 2) + 20 * (lane & 3), out = c + 80 * g;
    v4i* const mine = lds + (rw * C.kw + kw) * 2 * GROUP; // two steps
    v4i ahead[XT][4], now[2][RT], w[DEPTH][CT];
    auto load_x = [&](v4i(&x)[XT][4], int e, int step) LAMBDA {
        x[e >> 2][e & 3] = LOAD16(x_of(e >> 2), from + (e & 3) * 64, tile_of(step) * 256, 0);
    };
    auto put = [&](const v4i(&x)[XT][4], int e, int step) LAMBDA {
        mine[(step & 1) * GROUP + (nw * XT + (e >> 2)) * TILE + in + 80 * (e & 3)] = x[e >> 2][e & 3];
    };
    auto get = [&](int step, int q) LAMBDA {
        const v4i* const p = mine + (step & 1) * GROUP + out;
#pragma unroll
        for(int r = 0; r < RT; r++) now[q & 1][r] = p[r * TILE + 20 * q];
    };
    auto load_w = [&](int i, int step) LAMBDA { w[step % DEPTH][i] = LOAD16(wd, lane * 16, (n_tile(i) * a.kt + tile_of(step)) * 1024, STREAM); };
    v2i scales[2][CT]; // the slice in use, and the next
    auto load_slice = [&](int i, int step) LAMBDA { // step: the slice's first
        const Slice s = slice_of<C>(step);
        scales[s.id & 1][i] = __builtin_bit_cast(v2i, __builtin_amdgcn_raw_buffer_load_b64(sd, lane * 2 * s.len, (n_tile(i) * a.kt + tile_of(step)) * 128, STREAM));
    };

    v4i start[XT][4];
#pragma unroll
    for(int e = 0; e < XL; e++) load_x(start, e, 0);
    fence();
#pragma unroll
    for(int i = 0; i < CT; i++) load_slice(i, 0);
#pragma unroll
    for(int i = 0; i < CT; i++) load_w(i, 0);
    fence();
#pragma unroll
    for(int e = 0; e < XL; e++) load_x(ahead, e, 1);
    fence();
#pragma unroll
    for(int step = 1; step < DEPTH; step++)
    {
#pragma unroll
        for(int i = 0; i < CT; i++) load_w(i, step);
        fence();
    }
#pragma unroll
    for(int e = 0; e < XL; e++) put(start, e, 0);
    lds_barrier();

    v4f acc[CT][RT];
#pragma unroll
    for(int i = 0; i < CT; i++)
#pragma unroll
        for(int r = 0; r < RT; r++) acc[i][r] = v4f{0, 0, 0, 0};
    static_for<STEPS>([&](auto step_) LAMBDA {
        constexpr int step = decltype(step_)::value;
        constexpr Slice slice = slice_of<C>(step);
        auto scale = [&](int i) LAMBDA -> uint32_t { return scales[slice.id & 1][i][slice.at >> 1]; };
        get(step, 0);
        fence();
        v4i word[2]; // decoded: the one in use, and the next
        static_for<4>([&](auto q_) LAMBDA {
            constexpr int q = decltype(q_)::value;
            const float one = own_one();
            if constexpr(q < 3) get(step, q + 1);
            fence();
            static_for<CT>([&](auto i_) LAMBDA {
                constexpr int i = decltype(i_)::value, at = q * CT + i, next = at + 1, nq = next / CT, ni = next % CT, HALFWORD = slice.at & 1;
                Decode<C.half> decode;
                if constexpr(at == 0)
                {
                    decode.template ops<0, Decode<C.half>::OPS, HALFWORD>(w[step % DEPTH][0][0], scale(0), false, one, word[0]);
                    fence();
                }
                // The activations' loads are spread over the words before the weights' loads, or over all of them: a burst of loads blocks the
                // wave, and the others then wait for it at the barrier.
                constexpr int XW = XL <= 3 * CT ? 3 * CT : 4 * CT, X0 = XL < XW ? XW - XL : 0, SPAN = XW - X0;
                constexpr bool LOADS = at >= X0 && at < XW;
                constexpr int e0 = LOADS ? (at - X0) * XL / SPAN : 0, e1 = LOADS ? (at + 1 - X0) * XL / SPAN : 0;
                static_for<RT>([&](auto r_) LAMBDA {
                    constexpr int r = decltype(r_)::value, OPS = Decode<C.half>::OPS;
                    if constexpr(C.half)
                        acc[i][r] = __builtin_amdgcn_mfma_f32_16x16x32_f16(__builtin_bit_cast(v8h, word[at & 1]), __builtin_bit_cast(v8h, now[q & 1][r]), acc[i][r], 0, 0, 0);
                    else
                        acc[i][r] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(v8bf, word[at & 1]), __builtin_bit_cast(v8bf, now[q & 1][r]), acc[i][r], 0, 0, 0);
                    fence();
                    if constexpr(r == 0 && at < CT && step > 0 && slice.at == 0 && step + slice.len < STEPS) load_slice(at, step + slice.len);
                    if constexpr(r == 0 && q == 3 && step + DEPTH < STEPS) load_w(i, step + DEPTH);
                    fence();
                    if constexpr(r == RT / 2 - 1)
#pragma unroll
                        for(int e = e0; e < e1; e++)
                        {
                            if constexpr(step + 1 < STEPS) put(ahead, e, step + 1);
                            fence();
                            if constexpr(step + 2 < STEPS) load_x(ahead, e, step + 2);
                            fence();
                        }
                    if constexpr(next < 4 * CT)
                        decode.template ops<OPS * r / RT, OPS*(r + 1) / RT, HALFWORD>(w[step % DEPTH][ni][nq], scale(ni), nq >= 2, one, word[next & 1]);
                    fence();
                });
            });
            fence();
        });
        if constexpr(step + 1 < STEPS && C.nw > 1) lds_barrier(); // a wave alone reads what it wrote itself, in order
        if constexpr(step == 0)
#pragma unroll
            for(int i = 0; i < CT; i++) load_slice(i, slice.len);
    });

    const float scale = a.gx ? a.g[0] / a.gx[0] : a.g[0];
    const int plane = nt * C.rw * RT * 1024; // bytes of a part
    const rsrc_t ws = rsrc(a.parts, C.kp * plane);
    auto store = [&](int i, int r, v4f sum) LAMBDA {
        const int row = row0 + r * 16 + c, t = first + i;
        const v2bf lo = {(__bf16)sum[0], (__bf16)sum[1]}, hi = {(__bf16)sum[2], (__bf16)sum[3]};
        if(t < nt && row < a.m) *(v2i*)(a.y + ((size_t)row * a.n + 16 * t + 4 * g) * 2) = v2i{__builtin_bit_cast(int, lo), __builtin_bit_cast(int, hi)};
    };
#pragma unroll
    for(int r = 0; r < RT; r++)
    {
        lds_barrier();
#pragma unroll
        for(int i = 0; i < CT; i++) lds[(wave * CT + i) * 64 + lane] = __builtin_bit_cast(v4i, acc[i][r]);
        lds_barrier();
        for(int i = kw; i < CT; i += C.kw)
        {
            v4f sum = {0, 0, 0, 0};
#pragma unroll
            for(int o = 0; o < C.kw; o++) sum += __builtin_bit_cast(v4f, lds[(((nw * C.rw + rw) * C.kw + o) * CT + i) * 64 + lane]);
            sum *= scale;
            if constexpr(C.kp == 1)
                store(i, r, sum);
            else if(first + i < nt)
                __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(v4u, sum), ws, lane * 16, part * plane + ((first + i) * C.rw * RT + rw * RT + r) * 1024, THROUGH);
        }
    }
    if constexpr(C.kp > 1)
    {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        unsigned before = 0;
        if(lane == 0) before = atomicInc(a.arrived + blockIdx.y * WAVES + wave, C.kp - 1); // back to 0 at the last part
        if(__builtin_amdgcn_readfirstlane(before) != C.kp - 1u) return;
        for(int i = kw; i < CT && first + i < nt; i += C.kw)
#pragma unroll
            for(int r = 0; r < RT; r++)
            {
                v4f sum = {0, 0, 0, 0};
#pragma unroll
                for(int p = 0; p < C.kp; p++)
                    sum += __builtin_bit_cast(v4f, LOAD16(ws, lane * 16, p * plane + ((first + i) * C.rw * RT + rw * RT + r) * 1024, THROUGH));
                store(i, r, sum);
            }
    }
}

template <Cfg C>
int launch(hipStream_t stream, const Args& a)
{
    if(a.n % 16 || a.kt != C.kp * C.kw * C.runs * run_tiles(C) || a.m > C.rw * C.rt * 16) return hipErrorInvalidValue;
    if(C.kp > 1 && !(a.parts && a.arrived)) return hipErrorInvalidValue;
    (void)hipGetLastError(); // an earlier call's error is not this launch's
    const int tiles = C.nw * C.ct;
    hipLaunchKernelGGL((wide_gemm<C>), dim3(C.kp, (a.n / 16 + tiles - 1) / tiles), dim3(C.nw * C.rw * C.kw * 64), 0, stream, a);
    return hipGetLastError();
}

} // namespace

extern "C" {

// One launch of 1 to 128 rows: y [m, n] BF16 from x [m, k], the packed codes w and scales s, and the FP32 scale g. x is F16 if gx is not null,
// its values are then multiplied by 1 / gx too, and BF16 otherwise. parts and arrived are the workspace that wide_gemm.py makes. Returns the
// launch's hipError_t. All workgroups of a launch fit the 256 compute units of an MI355X, but for the vocabulary's 1,263, which run in turn.
// SHAPE selects the weight shape a library is built for.
int muse_glimmer_wide_gemm(const void* x, const void* w, const void* s, const void* g, const void* gx, void* y, void* parts, void* arrived,
                           int m, int n, int k, hipStream_t stream)
{
    const Args a = {(const uint8_t*)x, (const uint8_t*)w, (const uint8_t*)s, (const float*)g, (const float*)gx, (uint8_t*)y,
                    (uint8_t*)parts, (unsigned*)arrived, m, n, k / 128};
    if(m < 1 || m > 128) return hipErrorInvalidValue;
    //                                    rt rw ct nw kw kp runs half   pairs
#if SHAPE == 0 // the merged gate and up projections, 39936 x 6656
    if(!gx) return hipErrorInvalidValue;
    if(m <= 32) return launch<Cfg{2, 1, 5, 2, 4, 1, 1, true, false}>(stream, a);
    if(m <= 64) return launch<Cfg{4, 1, 5, 2, 4, 1, 1, true, false}>(stream, a);
    return launch<Cfg{8, 1, 5, 2, 2, 1, 2, true, false}>(stream, a);
#elif SHAPE == 1 // down projection, 6656 x 19968
    if(!gx) return hipErrorInvalidValue;
    if(m <= 32) return launch<Cfg{2, 1, 5, 2, 2, 6, 1, true, false}>(stream, a);
    if(m <= 64) return launch<Cfg{4, 1, 5, 2, 2, 6, 1, true, false}>(stream, a);
    return launch<Cfg{8, 1, 5, 2, 2, 6, 1, true, false}>(stream, a);
#elif SHAPE == 2 // the merged Q, K, V and output gate, 8704 x 6656
    if(gx) return hipErrorInvalidValue;
    if(m <= 32) return launch<Cfg{2, 1, 3, 1, 4, 1, 1, false, false}>(stream, a);
    if(m <= 64) return launch<Cfg{4, 1, 3, 1, 4, 1, 1, false, false}>(stream, a);
    return launch<Cfg{4, 2, 5, 1, 2, 2, 1, false, false}>(stream, a);
#elif SHAPE == 3 // attention output, 6656 x 4096
    if(gx) return hipErrorInvalidValue;
    if(m <= 32) return launch<Cfg{2, 1, 2, 1, 4, 1, 1, false, true}>(stream, a);
    if(m <= 64) return launch<Cfg{4, 1, 2, 1, 4, 1, 1, false, true}>(stream, a);
    return launch<Cfg{4, 2, 2, 1, 2, 1, 2, false, true}>(stream, a);
#elif SHAPE == 4 // vocabulary, 202048 x 6656
    if(gx) return hipErrorInvalidValue;
    if(m <= 32) return launch<Cfg{2, 1, 5, 2, 4, 1, 1, false, false}>(stream, a);
    if(m <= 64) return launch<Cfg{4, 1, 5, 2, 4, 1, 1, false, false}>(stream, a);
    return launch<Cfg{8, 1, 5, 2, 2, 1, 2, false, false}>(stream, a);
#endif
}

} // extern "C"
