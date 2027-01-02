/* Single-forward paged decode K7 small-batch variant of v8 -- bf16, gfx950 only. Eight transport waves.
 * K7 canvas: SQ = SF8_SQ rows per request (8 verify + 16 mask = 24), VL = SF8_VL (8); the MFMA query tile
 * stays 32 rows (rows >= SQ are pads: clamped Q loads, masked as keys via N = plen + SQ, never stored). Workspace
 * partials/LSE keep a 32-row stride per request (SQW); the packed inline K/V/Q/out tensors use SQ.
 * SF8_FLAT_Q96=1 packs four heads x 24 rows into three query waves per parity. Waves 3 and 7
 * are DMA-only, never skipped at barriers. Q loads/masks and FP32 scatters use the mapped head/row.
 *
 * Lineage: v6 (gfx942) kept the wave mapping (4 waves, wave = head pair x
 * tile parity, one GQA group per workgroup), the FP32 partials and the
 * combine, and the schedule discipline (one MFMA per issue slot with a VALU
 * slice after it). v8 replaces everything that gfx950 makes unnecessary:
 *  - K/V go global -> LDS with global_load_lds_dwordx4 (16 B per lane, no
 *    ring registers, no ds_write, no register transposes); the LDS swizzles
 *    are applied by choosing each lane's global source chunk.
 *  - V fragments are read transposed with ds_read_b64_tr_b16 straight from
 *    row-major V in LDS; K fragments with ds_read_b128.
 *  - MFMAs are v_mfma_f32_32x32x16_bf16 (32 cycles, twice the K of gfx942's
 *    32x32x8); the cross-half row max uses v_permlane32_swap; bf16 packing
 *    uses v_cvt_pk_bf16_f32.
 *  - 160 KB LDS: 8 stages of 32-key tiles (16 KB each), so three periods of
 *    tiles are in flight (96 KB per CU) and the kernel is HBM-bound.
 * All LDS reads are ordinary loads so the compiler's lgkmcnt accounting is
 * exact; the DMA is inline asm (invisible to the compiler) and its
 * completion is counted by hand with vmcnt (the only VMEM ops in the loop).
 */
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <type_traits>
#include <cstdint>

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx950__)

namespace sf_flat {

struct QueryAddress {
    int head;
    int row;
};

__host__ __device__ constexpr bool consumer_wave(int wave_tile) {
    return wave_tile < 3;
}

__host__ __device__ constexpr QueryAddress query_address(int head_group, int wave_tile,
                                                   int tile_row) {
    // Producer-only waves use a valid dummy address, but never load or store Q.
    const int flat = wave_tile < 3 ? wave_tile * 32 + tile_row : 95;
    return {head_group * 4 + flat / 24, flat % 24};
}

}  // namespace sf_flat

namespace sf_pages {

constexpr int BATCHES = 8;

constexpr int page_entries(int threads) { return BATCHES * threads; }
constexpr int split_tile_capacity(int threads) { return page_entries(threads) / 2; }
constexpr int lds_bytes(int ring_bytes, int threads) {
    static_assert(sizeof(int) == 4, "page-table entries must be 32 bits");
    return ring_bytes + page_entries(threads) * sizeof(int);
}

constexpr std::int64_t required_split_tiles(std::int64_t prefix_bound, int query_rows,
                                           int tile_keys, std::int64_t splits) {
    const std::int64_t tiles = (prefix_bound + query_rows + tile_keys - 1) / tile_keys;
    return (tiles + splits - 1) / splits;
}

}  // namespace sf_pages

typedef __bf16 bf16;
typedef float fx16 __attribute__((ext_vector_type(16)));
typedef bf16 v8bf __attribute__((ext_vector_type(8)));
typedef bf16 v2bf __attribute__((ext_vector_type(2)));
typedef short v4i16 __attribute__((ext_vector_type(4)));
typedef unsigned int v2u32 __attribute__((ext_vector_type(2)));
typedef unsigned int v4u32 __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
typedef float v4f __attribute__((ext_vector_type(4)));

typedef __bf16 kv_t;

#define SF8_LDS __attribute__((address_space(3)))
#define SF8_GLOBAL __attribute__((address_space(1)))

#ifndef SF8_RESCALE_THRESHOLD
#define SF8_RESCALE_THRESHOLD 8.0f
#endif

namespace sf8 {

constexpr int KN = 32;             // keys per tile
constexpr int D = 128;
constexpr int NW = 8;              // waves: head = w & 3, tile parity = w >> 2 (two waves per SIMD)
constexpr int HEADS_PER_WAVE = 1;
constexpr int THREADS = NW * 64;
constexpr int HPW = 4;             // query heads per workgroup (one GQA group)
constexpr int H = 8;
constexpr int SQ = 24;      // SF rows per request in the packed tensors (K7: 8 verify + 16 mask = 24)
constexpr int VL = 8;      // verify rows
constexpr int SQW = 32;            // query-tile / workspace rows per request
static_assert(SQ <= SQW && VL < SQ, "K7 variant: SQ <= 32, VL < SQ");
static_assert(SQ == 24 && VL == 8 && SQW == 32 && HPW == 4 && H == 8 && NW == 8,
              "flat Q96 requires K7/P1 and the unchanged eight-wave DMA layout");
constexpr int STAGES = 8;  // 32-key tiles; a period consumes two (one per parity)
constexpr int RING_PERIODS = STAGES / 2;
constexpr int DEPTH = 2;
static_assert(DEPTH >= 2 && DEPTH <= RING_PERIODS - 2, "the stages of periods p-1 and p must stay intact");
constexpr int KV_ROW_BYTES = D * 2;
constexpr int CHUNK_ELEMS = 8;  // elements per 16-byte chunk
constexpr int K_TILE_BYTES = KN * KV_ROW_BYTES;   // 8 KB
constexpr int V_TILE_BYTES = KN * KV_ROW_BYTES;
constexpr int STAGE_BYTES = K_TILE_BYTES + V_TILE_BYTES;
constexpr int RING_BYTES = STAGES * STAGE_BYTES;  // 131072
constexpr int PAGE_BATCHES = sf_pages::BATCHES;
constexpr int PAGE_LDS_INTS = sf_pages::page_entries(THREADS);
constexpr int PAGE_SPLIT_TILES = sf_pages::split_tile_capacity(THREADS);
constexpr int LDS_BYTES = sf_pages::lds_bytes(RING_BYTES, THREADS);
// 2 tiles x (1 K + 1 V) x 1 KB per wave
constexpr int DMA_PER_WAVE_PER_PERIOD = 4;
static_assert(RING_BYTES == 131072, "eight 16 KB stages");

// ---- MFMA / VALU helpers ---------------------------------------------------
__device__ __forceinline__ fx16 mma(v8bf a, v8bf b, fx16 c) {
#if defined(__gfx950__)
    return __builtin_amdgcn_mfma_f32_32x32x16_bf16(a, b, c, 0, 0, 0);
#else
    return c;
#endif
}
__device__ __forceinline__ float fast_exp2(float x) { return __builtin_amdgcn_exp2f(x); }
// Exact AGPR <-> VGPR copies of a 16-register accumulator done by the matrix
// pipe (D = 0 x 0 + C). The O accumulators live in AGPRs; any compiler-visible
// VALU on them (the rare rescale) made the allocator keep a VGPR shadow of
// all 128 registers, refreshed at the top of every period. Routing the rare
// path through these copies keeps the VALU off the AGPR values.
__device__ __forceinline__ fx16 acc_to_vgpr(fx16 a) {
    v8bf z = {};
    fx16 t = mma(z, z, a);
    asm volatile("" : "+v"(t));
    return t;
}
__device__ __forceinline__ fx16 acc_to_agpr(fx16 t) {
    v8bf z = {};
    fx16 a = mma(z, z, t);
    asm volatile("" : "+a"(a));
    return a;
}

// Row max across the two half-waves (lane l and l^32 hold the two 16-key
// halves of one query row). The swap is inline asm on two private copies:
// with the builtin, the compiler treated permlane32_swap(x, x) as returning
// two equal values and folded max(r0, r1) to r0, which after the two-register
// swap is the lane's own max in lanes < 32 and the partner's max in lanes >= 32
// (LSE = -1e30*scale or +inf on rows whose live keys sat in one half-wave).
__device__ __forceinline__ float max_halves(float x) {
#if defined(__gfx950__)
    float a = x, b = x;
    asm volatile("s_nop 1\n\tv_permlane32_swap_b32 %0, %1" : "+v"(a), "+v"(b));
    return fmaxf(x, fmaxf(a, b));
#else
    return x;
#endif
}
// Two floats -> packed bf16 (v_cvt_pk_bf16_f32, round to nearest even).
__device__ __forceinline__ unsigned int pack2_bf16(float a, float b) {
    v2f x = {a, b};
    v2bf y = __builtin_convertvector(x, v2bf);
    return __builtin_bit_cast(unsigned int, y);
}
typedef int v2i32 __attribute__((ext_vector_type(2)));
// Eight e4m3fn bytes (two dwords, byte order = element order) -> eight bf16 (exact).
__device__ __forceinline__ v8bf fp8x8_to_bf16(unsigned int lo, unsigned int hi) {
    const v2bf a = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(lo, 1.0f, false);
    const v2bf b = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(lo, 1.0f, true);
    const v2bf c = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(hi, 1.0f, false);
    const v2bf d = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(hi, 1.0f, true);
    return v8bf{a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]};
}

// ---- LDS layout -------------------------------------------------------------
// K tile: [32 rows][16 chunks of 16 B]; chunk slot = chunk ^ (row & 7), so the
// eight rows a K-fragment read touches at one logical chunk hit distinct
// 16-byte bank groups. V tile: [32 rows][16 chunks]; slot = chunk ^ (4 * (row
// & 3)), so the four consecutive keys of a transposed read hit four distinct
// 64-byte bank groups (and the other 16-lane group's dims the other halves).
// fp8: [32 rows][8 chunks of 16 B] for K and V, slot = chunk ^ ((row >> 1) & 7): the 16 rows of a
// K b128 read (fixed chunk) and the 8 keys x 2 halves of a V tr8 read hit distinct 16-byte groups.
__device__ __forceinline__ int k_slot(int row, int chunk) { return chunk ^ (row & 7); }
__device__ __forceinline__ int v_slot(int row, int chunk) { return chunk ^ ((row & 3) << 2); }
__device__ __forceinline__ unsigned int k_byte(int row, int chunk) { return (unsigned int)(row * KV_ROW_BYTES + (k_slot(row, chunk) << 4)); }
__device__ __forceinline__ unsigned int v_byte(int row, int chunk) { return (unsigned int)(K_TILE_BYTES + row * KV_ROW_BYTES + (v_slot(row, chunk) << 4)); }
// Tile row and 16-byte LDS slot of this lane's DMA (bf16: rows 4w + lane/16; fp8: rows 8 (w & 3) + lane/8
// of tile w >> 2), and the page half (16-row page of the 32-row tile) those rows lie in.
__device__ __forceinline__ int dma_row(int w, int lane) { return w * 4 + (lane >> 4); }
__device__ __forceinline__ int dma_slot(int lane) { return lane & 15; }
__device__ __forceinline__ int dma_half(int w) { return w >> 2; }

// ---- Canvas mask ------------------------------------------------------------
__device__ __forceinline__ int sf_row_position(int row, int acc0) {
    return row < VL ? row : acc0 + 1 + (row - VL);
}

struct Geometry {
    const kv_t *__restrict__ CK;
    const kv_t *__restrict__ CV;
    const kv_t *__restrict__ IK;
    const kv_t *__restrict__ IV;
    const kv_t *__restrict__ IKm;   // mask rows of the canvas (rows VL.. of each request)
    const kv_t *__restrict__ IVm;
    const kv_t *__restrict__ zero_row;
    const int *__restrict__ block_row;
    int max_blocks;
    int plen;
    int N;
    int live_prefix_start;
    int inline_row_base;      // r * VL  (logical rows)
    int inline_row_base_m;    // r * (SQ - VL)  (mask rows)
    int kh;
    int cache_block_stride, cache_token_stride, cache_head_stride;
    int inline_k_row_stride, inline_k_head_stride, inline_k_row_stride_m;
    int inline_v_row_stride, inline_v_head_stride, inline_v_row_stride_m;
};

// Page (block-table entry) holding rows 16*half .. +16 of tile kb.
__device__ __forceinline__ int page_index(const Geometry &geo, int kb, int half) {
    return min(((kb * KN) >> 4) + half, geo.max_blocks - 1);
}

// Source row for tile position kpos when the tile is not entirely live
// prefix: paged prefix row, inline tail row, or the zero row. Branch-free.
__device__ __forceinline__ const kv_t *resolve_row(const Geometry &geo, int kpos, size_t page,
                                                   const kv_t *__restrict__ cache,
                                                   const kv_t *__restrict__ inl, const kv_t *__restrict__ inlm,
                                                   int inl_row_stride, int inl_row_stride_m, int inl_head_stride) {
    const kv_t *paged = cache + page + (size_t)(kpos & 15) * geo.cache_token_stride;
    const int ir = kpos - geo.plen;   // inline row of the request: < VL logical (verify) rows, else mask rows
    const kv_t *inline_row =
        (ir < VL ? inl + (size_t)(geo.inline_row_base + ir) * inl_row_stride
                 : inlm + (size_t)(geo.inline_row_base_m + ir - VL) * inl_row_stride_m) +
        (size_t)geo.kh * inl_head_stride;
    const bool is_prefix = kpos < geo.plen;
    const bool live = is_prefix ? (kpos >= geo.live_prefix_start) : (kpos < geo.N);
    const kv_t *src = is_prefix ? paged : inline_row;
    return live ? src : geo.zero_row;
}

// ---- LDS DMA ----------------------------------------------------------------
// One 16-byte-per-lane global -> LDS load: lane l's bytes land at lds_base +
// 16 l (M0 holds the wave-uniform LDS base). Inline asm on purpose: the
// compiler's waitcnt pass would otherwise insert vmcnt(0) before every LDS
// read it cannot prove disjoint from the DMA's destination.
// 1 = anchor the score accumulators in VGPRs after every QK MFMA. Rejected
// on gfx950/ROCm 7.0: the compiler still homes them in AGPRs and copies 16
// registers out and back around each MFMA (608 accvgpr moves per period).
// 1 = parity-1 waves run softmax+PV of the previous tile before this tile's
// QK, so the two waves of a SIMD pair MFMA phases with VALU phases.
__device__ __forceinline__ void dma16(const kv_t *src, unsigned int lds_base) {
    asm volatile("s_mov_b32 m0, %1\n\ts_nop 0\n\tglobal_load_lds_dwordx4 %0, off"
                 :
                 : "v"(src), "s"(lds_base)
                 : "memory", "m0");
}
template <int N>
__device__ __forceinline__ void wait_vm() {
    asm volatile("s_waitcnt vmcnt(%0)" : : "i"(N) : "memory");
}
__device__ __forceinline__ void lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// Per-lane DMA source pointers of one tile for this wave: K rows 4w +
// lane/16 at chunk slot lane%16, and the same rows of V. Rows 4w..4w+3
// lie in page half w >> 2.
struct DmaSrc {
    const kv_t *k[1];
    const kv_t *v[1];
};
// Per-lane constant part of the paged source pointers: cache base + head +
// row-in-page + swizzled chunk (chunk = slot ^ swz, an involution). A full
// prefix tile then costs one 64-bit page offset plus four adds.
__device__ __forceinline__ DmaSrc lane_bases(const Geometry &geo, int w, int lane) {
    DmaSrc b;
    const int slot = dma_slot(lane);
#pragma unroll
    for (int j = 0; j < 1; ++j) {
        const int row = dma_row(w, lane);
        const size_t off = (size_t)geo.kh * geo.cache_head_stride + (size_t)(row & 15) * geo.cache_token_stride;
        b.k[j] = geo.CK + off + k_slot(row, slot) * CHUNK_ELEMS;
        b.v[j] = geo.CV + off + v_slot(row, slot) * CHUNK_ELEMS;
    }
    return b;
}
__device__ __forceinline__ DmaSrc dma_sources(const Geometry &geo, const DmaSrc &lb, int kb, int w, int lane, int page_idx) {
    DmaSrc s;
    const int kb0 = kb * KN;
    const bool full = (kb0 + KN <= geo.plen) && (kb0 >= geo.live_prefix_start);
    const size_t page_off = (size_t)page_idx * geo.cache_block_stride;
    if (full) {
#pragma unroll
        for (int j = 0; j < 1; ++j) {
            s.k[j] = lb.k[j] + page_off;
            s.v[j] = lb.v[j] + page_off;
        }
        return s;
    }
    const size_t page = page_off + (size_t)geo.kh * geo.cache_head_stride;
    const int slot = dma_slot(lane);
#pragma unroll
    for (int j = 0; j < 1; ++j) {
        const int row = dma_row(w, lane);
        const kv_t *krow = resolve_row(geo, kb0 + row, page, geo.CK, geo.IK, geo.IKm, geo.inline_k_row_stride, geo.inline_k_row_stride_m, geo.inline_k_head_stride);
        const kv_t *vrow = resolve_row(geo, kb0 + row, page, geo.CV, geo.IV, geo.IVm, geo.inline_v_row_stride, geo.inline_v_row_stride_m, geo.inline_v_head_stride);
        s.k[j] = krow + k_slot(row, slot) * CHUNK_ELEMS;
        s.v[j] = vrow + v_slot(row, slot) * CHUNK_ELEMS;
    }
    return s;
}
// Issue this wave's eight DMAs of one period: tiles (2q, 2q+1) into stages
// (2(q&3), 2(q&3)+1).
__device__ __forceinline__ void dma_issue(unsigned int sm_base, int q, int w, const DmaSrc &a, const DmaSrc &b) {
    const unsigned int st0 = sm_base + (unsigned int)(2 * (q & (RING_PERIODS - 1))) * STAGE_BYTES;
    const unsigned int st1 = st0 + STAGE_BYTES;
    const unsigned int rows = (unsigned int)(w * 4) * 256;
    dma16(a.k[0], st0 + rows);
    dma16(a.v[0], st0 + K_TILE_BYTES + rows);
    dma16(b.k[0], st1 + rows);
    dma16(b.v[0], st1 + K_TILE_BYTES + rows);
}

// The same eight DMAs in four pairs (k = 0..3: A's K rows, A's V rows, B's
// K rows, B's V rows), to be spread over the period: issued back to back
// after the barrier, the four waves' 32 KB burst blocked issue for ~700
// cycles (the memory pipe accepts requests at its delivery rate).
__device__ __forceinline__ void dma_issue_pair(unsigned int sm_base, int q, int w, const DmaSrc &a, const DmaSrc &b, int k) {
    const unsigned int st0 = sm_base + (unsigned int)(2 * (q & (RING_PERIODS - 1))) * STAGE_BYTES;
    const unsigned int st1 = st0 + STAGE_BYTES;
    const unsigned int rows = (unsigned int)(w * 4) * 256;
    const DmaSrc &t = (k < 2) ? a : b;
    const unsigned int base = ((k < 2) ? st0 : st1) + ((k & 1) ? K_TILE_BYTES : 0u) + rows;
    dma16((k & 1) ? t.v[0] : t.k[0], base);
}

}  // namespace sf8

extern "C" __global__ void __launch_bounds__(sf8::THREADS, 1)
sf_decode_v8(const bf16 *__restrict__ Q, const bf16 *__restrict__ Qm, const kv_t *__restrict__ IK,
                   const kv_t *__restrict__ IKm, const kv_t *__restrict__ IV, const kv_t *__restrict__ IVm, const kv_t *__restrict__ CK,
                   const kv_t *__restrict__ CV, const kv_t *__restrict__ zero_row,
                   const int *__restrict__ block_table,
                   const int *__restrict__ prefix_lens,
                   bf16 *__restrict__ O, float *__restrict__ LSE, int max_blocks,
                   int cache_block_stride, int cache_token_stride,
                   int cache_head_stride, int query_row_stride, int query_row_stride_m,
                   int query_head_stride, int inline_k_row_stride, int inline_k_row_stride_m,
                   int inline_k_head_stride, int inline_v_row_stride, int inline_v_row_stride_m,
                   int inline_v_head_stride, float scale_log2e, int num_splits,
                   int sliding_window, int num_requests,
                   const int *__restrict__ pool_plan, const int *__restrict__ pool_counts) {
    using namespace sf8;
    extern __shared__ __attribute__((aligned(16))) bf16 sm[];

    const int slot_x = blockIdx.x, grid_hg = blockIdx.y;
    const int r = __builtin_amdgcn_readfirstlane(pool_plan[2 * slot_x]);
    if (r < 0 || r >= num_requests) return;
    const int split = __builtin_amdgcn_readfirstlane(pool_plan[2 * slot_x + 1]);
    const int active_splits = __builtin_amdgcn_readfirstlane(pool_counts[r]);
    const int head_group = grid_hg;
    const int tid = threadIdx.x, lane = tid & 63, c32 = lane & 31, g = lane >> 5;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int hw = w & 3;
    const int par = w >> 2;
    const bool query_wave = sf_flat::consumer_wave(hw);
    const auto query = sf_flat::query_address(head_group, hw, c32);
    const int hA = query.head;
    const int kh = head_group;
    const int qrow = query.row;

    Geometry geo;
    geo.CK = CK; geo.CV = CV; geo.IK = IK; geo.IV = IV; geo.IKm = IKm; geo.IVm = IVm; geo.zero_row = zero_row;
    geo.block_row = block_table + (size_t)r * max_blocks;
    geo.max_blocks = max_blocks;
    geo.plen = prefix_lens[r];
    geo.N = geo.plen + SQ;
    geo.live_prefix_start =
        (sliding_window > 0 && geo.plen >= sliding_window) ? geo.plen - sliding_window + 1 : 0;
    geo.inline_row_base = r * VL;
    geo.inline_row_base_m = r * (SQ - VL);
    geo.kh = kh;
    geo.cache_block_stride = cache_block_stride;
    geo.cache_token_stride = cache_token_stride;
    geo.cache_head_stride = cache_head_stride;
    geo.inline_k_row_stride = inline_k_row_stride;
    geo.inline_k_row_stride_m = inline_k_row_stride_m;
    geo.inline_v_row_stride_m = inline_v_row_stride_m;
    geo.inline_k_head_stride = inline_k_head_stride;
    geo.inline_v_row_stride = inline_v_row_stride;
    geo.inline_v_head_stride = inline_v_head_stride;

    // Canvas rows attend through the request's first verify row (the anchor).
    constexpr int acc0 = 0;

    const int numKB = (geo.N + KN - 1) / KN;
    const int kb_begin = (numKB * split) / active_splits;
    const int kb_end = (numKB * (split + 1)) / active_splits;
    const size_t row_head_count = (size_t)num_requests * SQW * H;
    const int ps = split * 2 + par;
    const size_t lse_idxA = ((size_t)(r * SQW + qrow) * H + hA);
    if (kb_begin >= kb_end) {
        if (query_wave && g == 0) {
            LSE[lse_idxA * (2 * num_splits) + ps] = -__builtin_inff();
        }
    } else {
    const int n = kb_end - kb_begin;
    const int kb_last = kb_end - 1;
    auto tile_of = [&](int t) { return min(kb_begin + t, kb_last); };
    const int num_periods = (n + 1) / 2;

    // Q fragments: lane (c32, g) holds its mapped head/row at dims 16 ds + 8 g .. +8.
    v8bf qf[1][8];
    if (query_wave) {
        const int qr = min(qrow, SQ - 1);   // legacy pad rows re-read the last real row
        const bf16 *q_ptr = (qr < VL ? Q + (size_t)(r * VL + qr) * query_row_stride
                                     : Qm + (size_t)(r * (SQ - VL) + qr - VL) * query_row_stride_m) +
                            (size_t)hA * query_head_stride + g * 8;
#pragma unroll
        for (int ds = 0; ds < 8; ++ds) qf[0][ds] = *reinterpret_cast<const v8bf *>(q_ptr + ds * 16);
    } else {
#pragma unroll
        for (int ds = 0; ds < 8; ++ds) qf[0][ds] = v8bf{};
    }
    // (waited below, together with the prologue DMAs: one HBM round trip
    // instead of Q, then block table, then DMA fill)

    // LDS byte addressing. K fragment ds: chunk 2 ds + g of row c32. V
    // transposed reads: in each 16-lane group (gg = lane / 16, il = lane %
    // 16) input lane il supplies key k0 + il/4 at dims 32 f + 16 (gg & 1) +
    // 4 (il & 3); k0 = 16 kb + 4 (gg >> 1) + 8 rd. Output lane o then holds
    // dim 32 f + 16 (gg & 1) + o%16 for keys k0..k0+3 (see the probe).
    const unsigned int sm_base = (unsigned int)(size_t)((SF8_LDS bf16 *)sm);
    unsigned int k_off[8];
#pragma unroll
    for (int ds = 0; ds < 8; ++ds) k_off[ds] = k_byte(c32, 2 * ds + g);
    unsigned int vt_off[4];
    {
        const int gg = lane >> 4, il = lane & 15;
        const int key_lo = 4 * (gg >> 1) + (il >> 2);  // + 16 kb + 8 rd
        const int chunk_lo = 2 * (gg & 1) + ((il & 3) >> 1);  // + 4 f
        const int half = (il & 1);
#pragma unroll
        for (int f = 0; f < 4; ++f)
            vt_off[f] = v_byte(key_lo, 4 * f + chunk_lo) + half * 8;
    }
    auto lds_k = [&](unsigned int stage_base, int ds) __attribute__((always_inline)) {
        return *reinterpret_cast<const SF8_LDS v8bf *>((SF8_LDS char *)0 + (stage_base + k_off[ds]));
    };
    auto lds_vt = [&](unsigned int vbase_f, int kb, int rd) __attribute__((always_inline)) {
        const unsigned int addr = vbase_f + (unsigned int)((16 * kb + 8 * rd) * 256);
#if defined(__gfx950__)
        return __builtin_amdgcn_ds_read_tr16_b64_v4i16(
            reinterpret_cast<SF8_LDS v4i16 *>((SF8_LDS char *)0 + addr));
#else
        v4i16 z = {}; (void)addr; return z;
#endif
    };

    fx16 acc_o[1][4];
#pragma unroll
    for (int hh = 0; hh < 1; ++hh)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int rr = 0; rr < 16; ++rr) acc_o[hh][j][rr] = 0.f;
    float m_run[1] = {-1e30f}, l_run[1] = {0.f};
    const int query_position = sliding_window > 0 ? geo.plen + sf_row_position(qrow, acc0) : 0;
    fx16 acc_s[1];
    v8bf ka[8], vb[2][4], pa[1][2];

    // ---- softmax pieces (as v6, with permlane swap and cvt_pk) --------------
#define SB() __builtin_amdgcn_sched_barrier(0)
    float mx[1];
    auto mask_tail = [&](auto hh_tag, int t) __attribute__((always_inline)) {
        constexpr int hh = decltype(hh_tag)::value;
        const int kb0 = (kb_begin + t) * KN;
        const bool full_prefix_tile = (kb0 + KN <= geo.plen) && (kb0 >= geo.live_prefix_start);
        if (!full_prefix_tile || sliding_window > 0) {
            const int allow_limit = qrow < VL ? qrow : acc0;
#pragma unroll
            for (int rr = 0; rr < 16; ++rr) {
                const int keyidx = (rr / 4) * 8 + g * 4 + (rr % 4);
                const int kpos = kb0 + keyidx;
                const int inline_row = kpos - geo.plen;
                const bool is_inline = inline_row >= 0;
                const bool kv_ver = inline_row < VL;
                const bool allow_tail = kv_ver ? (inline_row <= allow_limit) : (qrow >= VL);
                bool ok = (kpos < geo.N) & (kpos >= geo.live_prefix_start) & (!is_inline | allow_tail);
                if (sliding_window > 0) {
                    const int row_pos = kv_ver ? inline_row : acc0 + 1 + (inline_row - VL);
                    const int key_position = is_inline ? geo.plen + row_pos : kpos;
                    const int distance = abs(query_position - key_position);
                    ok &= distance < sliding_window;
                }
                acc_s[hh][rr] = ok ? acc_s[hh][rr] : -__builtin_inff();
            }
        }
    };
    auto max_piece = [&](auto hh_tag, auto r0_tag) __attribute__((always_inline)) {  // 8 rows
        constexpr int hh = decltype(hh_tag)::value, r0 = decltype(r0_tag)::value;
        float m0 = -1e30f, m1 = -1e30f;
#pragma unroll
        for (int rr = r0; rr < r0 + 8; rr += 2) {
            m0 = fmaxf(m0, acc_s[hh][rr]);
            m1 = fmaxf(m1, acc_s[hh][rr + 1]);
        }
        mx[hh] = r0 == 0 ? fmaxf(m0, m1) : fmaxf(mx[hh], fmaxf(m0, m1));
        asm volatile("" : "+v"(mx[hh]));
    };
    auto rescale = [&](auto hh_tag) __attribute__((always_inline)) {
        constexpr int hh = decltype(hh_tag)::value;
        const float m_new = fmaxf(m_run[hh], max_halves(mx[hh]) * scale_log2e);
        const bool lane_needs = (m_new - m_run[hh]) > SF8_RESCALE_THRESHOLD;
        // Cold: the allocator must place the VGPR copies of the AGPR-resident
        // accumulators inside this block, not at the top of every period.
        if (__builtin_expect(__ballot(lane_needs) != 0, 0)) {
            float corr = fast_exp2(m_run[hh] - m_new);
            l_run[hh] *= corr;
            float row_corr[16];
#pragma unroll
            for (int rr = 0; rr < 16; ++rr) row_corr[rr] = __shfl(corr, (rr / 4) * 8 + g * 4 + (rr % 4));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                fx16 t = acc_to_vgpr(acc_o[hh][j]);
#pragma unroll
                for (int rr = 0; rr < 16; ++rr) t[rr] *= row_corr[rr];
                acc_o[hh][j] = acc_to_agpr(t);
            }
            m_run[hh] = m_new;
        }
    };
    v2f ssum2[1], xh[1], eh[1];
    v4u32 packed[1][2];
    // Slice i of 9: fma + exps of pair i, pack + row-sum of pair i-1.
    auto exp_piece = [&](auto hh_tag, auto i_tag) __attribute__((always_inline)) {
        constexpr int hh = decltype(hh_tag)::value, i = decltype(i_tag)::value;
        if constexpr (i == 0) ssum2[hh] = v2f{0.f, 0.f};
        if constexpr (i < 8) {
            constexpr int sstep = i / 4, e = i % 4;
            v2f x = {fmaf(acc_s[hh][sstep * 8 + 2 * e], scale_log2e, -m_run[hh]),
                     fmaf(acc_s[hh][sstep * 8 + 2 * e + 1], scale_log2e, -m_run[hh])};
            asm volatile("" : "+v"(x));
            xh[hh] = x;
        }
        if constexpr (i > 0) {
            constexpr int pi = i - 1, psstep = pi / 4, pe = pi % 4;
            packed[hh][psstep][pe] = pack2_bf16(eh[hh].x, eh[hh].y);
            ssum2[hh] += eh[hh];
            asm volatile("" : "+v"(packed[hh][psstep]), "+v"(ssum2[hh]));
        }
        if constexpr (i < 8) {
            v2f ev = {fast_exp2(xh[hh].x), fast_exp2(xh[hh].y)};
            asm volatile("" : "+v"(ev));
            eh[hh] = ev;
        }
        if constexpr (i == 8) {
            // packed[hh][kb] holds keys {16 kb + 4 g + i, 16 kb + 8 + 4 g + i}:
            // the MFMA k order the transposed V reads reproduce.
            pa[hh][0] = __builtin_bit_cast(v8bf, packed[hh][0]);
            pa[hh][1] = __builtin_bit_cast(v8bf, packed[hh][1]);
            l_run[hh] += ssum2[hh].x + ssum2[hh].y;
        }
    };
    auto qk1 = [&](auto hh_tag, auto ds_tag) __attribute__((always_inline)) {
        constexpr int hh = decltype(hh_tag)::value, ds = decltype(ds_tag)::value;
        if constexpr (ds == 0) { for (int rr = 0; rr < 16; ++rr) acc_s[hh][rr] = 0.f; }
        acc_s[hh] = mma(ka[ds], qf[hh][ds], acc_s[hh]);
        // Naming the O accumulators too sizes the kernel's AGPR budget (clang's
        // amdgpu-agpr-alloc: the largest inline-asm AGPR operand set) for scores
        // plus O; sized for one fragment, O lived in VGPRs and went through
        // a[0:15] around every PV MFMA.
        asm volatile("" : "+a"(acc_s[hh]), "+a"(acc_o[hh][0]), "+a"(acc_o[hh][1]), "+a"(acc_o[hh][2]),
                     "+a"(acc_o[hh][3]));
        if constexpr (ds == 7) asm volatile("" : "+v"(acc_s[hh]));
    };
    auto pv1 = [&](auto hh_tag, auto q_tag) __attribute__((always_inline)) {  // q = 4 kb + f
        constexpr int hh = decltype(hh_tag)::value, q = decltype(q_tag)::value;
        acc_o[hh][q % 4] = mma(pa[hh][q / 4], vb[q / 4][q % 4], acc_o[hh][q % 4]);
        // Anchor in the AGPR class: the O accumulators live in AGPRs (the
        // MFMA reads and writes them there); a "+v" anchor made the compiler
        // copy 16 registers out and back around every MFMA.
        asm volatile("" : "+a"(acc_o[hh][q % 4]));
    };
    auto read_k = [&](unsigned int stage_base) __attribute__((always_inline)) {
#pragma unroll
        for (int ds = 0; ds < 8; ++ds) ka[ds] = lds_k(stage_base, ds);
    };
    // One VGPR add per f (anchored so the compiler cannot split it into 16
    // stage+offset adds); the kb/rd steps are immediate offsets.
    auto read_v = [&](unsigned int stage_base) __attribute__((always_inline)) {
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            unsigned int vbase_f = stage_base + vt_off[f];
            asm volatile("" : "+v"(vbase_f));
#pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                v4i16 lo = lds_vt(vbase_f, kb, 0);
                v4i16 hi = lds_vt(vbase_f, kb, 1);
                vb[kb][f] = __builtin_bit_cast(v8bf, __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7));
            }
        }
    };
    using I0 = std::integral_constant<int, 0>;
    using I1 = std::integral_constant<int, 1>;
    using I2 = std::integral_constant<int, 2>;
    using I3 = std::integral_constant<int, 3>;
    using I4 = std::integral_constant<int, 4>;
    using I5 = std::integral_constant<int, 5>;
    using I6 = std::integral_constant<int, 6>;
    using I7 = std::integral_constant<int, 7>;
    using I8 = std::integral_constant<int, 8>;

    // ---- prologue: block-table slice, DMA periods 0 and 1, Q; one round trip ----
    // Block-table slice of this split (pages 2 kb_begin .. 2 kb_last + 1) in
    // LDS behind the ring: the per-period page lookups are then LDS reads,
    // which the compiler's lgkmcnt bookkeeping orders exactly; a scalar load
    // was waited for (lgkmcnt(0)) at the top of every period instead.
    int *lds_pages = reinterpret_cast<int *>(reinterpret_cast<char *>(sm) + RING_BYTES);
    const int page0 = 2 * kb_begin;
    // Host guards bound every split by PAGE_SPLIT_TILES; do not truncate its page slice.
    const int page_cnt = max(min(2 * n, geo.max_blocks - page0), 1);
    // All of this thread's slice entries are loaded in one batch (stored
    // below, after the DMA issue): one round trip instead of one per entry.
    static_assert(PAGE_LDS_INTS == PAGE_BATCHES * THREADS, "complete page batch per thread");
    int page_batch[PAGE_BATCHES];
#pragma unroll
    for (int k = 0; k < PAGE_BATCHES; ++k)
        page_batch[k] = geo.block_row[min(page0 + min(tid + k * THREADS, page_cnt - 1), geo.max_blocks - 1)];
    auto lds_page = [&](int kb, int half) __attribute__((always_inline)) {
        const int idx = min(max(page_index(geo, kb, half) - page0, 0), page_cnt - 1);
        return lds_pages[idx];
    };
    const DmaSrc lb = lane_bases(geo, w, lane);
    // DMA depth: two periods ahead (8 KB in flight per wave saturates the
    // LDS-DMA path, section 17.1), so the stage of period p-1 stays intact
    // during period p and the skewed waves can re-read V there.
    DmaSrc dsA, dsB;  // sources of period p+2's tiles, issued at the top of period p
    {
        int pages[2 * DEPTH + 2];
#pragma unroll
        for (int t = 0; t < 2 * DEPTH + 2; ++t) pages[t] = geo.block_row[page_index(geo, tile_of(t), dma_half(w))];
#pragma unroll
        for (int q = 0; q < DEPTH; ++q) {
            DmaSrc a = dma_sources(geo, lb, tile_of(2 * q), w, lane, pages[2 * q]);
            DmaSrc b = dma_sources(geo, lb, tile_of(2 * q + 1), w, lane, pages[2 * q + 1]);
            dma_issue(sm_base, q, w, a, b);
        }
        dsA = dma_sources(geo, lb, tile_of(2 * DEPTH), w, lane, pages[2 * DEPTH]);
        dsB = dma_sources(geo, lb, tile_of(2 * DEPTH + 1), w, lane, pages[2 * DEPTH + 1]);
        // Unconditional (clamped) stores: a predicated store leaves the load
        // "pending" in the compiler's vmcnt model, and the loop then waits
        // vmcnt(0) -- i.e. for the DMAs -- before reusing those registers.
#pragma unroll
        for (int k = 0; k < PAGE_BATCHES; ++k)
            lds_pages[min(tid + k * THREADS, page_cnt - 1)] = page_batch[k];
        wait_vm<0>();  // Q fragments and both DMA periods land together
        lds_barrier();
    }
    // pages of period 3's tiles; from here on read one period ahead of use
    int pgA_next = lds_page(tile_of(2 * DEPTH + 2), dma_half(w));
    int pgB_next = lds_page(tile_of(2 * DEPTH + 3), dma_half(w));

    // Phase blocks. QK reads K first; V is read just before PV (so K and V
    // fragments are never live together); softmax works from registers.
    auto stage_of = [&](int q) { return sm_base + (unsigned int)(2 * (q & (RING_PERIODS - 1)) + par) * STAGE_BYTES; };
    auto qk_block = [&](unsigned int st, auto dma_k, int dma_a, int dma_b) __attribute__((always_inline)) {
        read_k(st);
        qk1(I0{}, I0{}); SB(); qk1(I0{}, I1{}); SB(); dma_k(dma_a); SB(); qk1(I0{}, I2{}); SB(); qk1(I0{}, I3{}); SB();
        qk1(I0{}, I4{}); SB(); dma_k(dma_b); SB(); qk1(I0{}, I5{}); SB(); qk1(I0{}, I6{}); SB(); qk1(I0{}, I7{}); SB();
    };
    auto softmax_block = [&](int tt, auto dma_k, int dma_a) __attribute__((always_inline)) {
        mask_tail(I0{}, tt); SB(); max_piece(I0{}, I0{}); max_piece(I0{}, I8{}); SB(); rescale(I0{}); SB();
        exp_piece(I0{}, I0{}); SB(); exp_piece(I0{}, I1{}); exp_piece(I0{}, I2{}); SB();
        exp_piece(I0{}, I3{}); SB(); dma_k(dma_a); SB(); exp_piece(I0{}, I4{}); exp_piece(I0{}, I5{}); SB();
        exp_piece(I0{}, I6{}); SB(); exp_piece(I0{}, I7{}); exp_piece(I0{}, I8{}); SB();
    };
    auto pv_block = [&](unsigned int st, auto dma_k, int dma_a) __attribute__((always_inline)) {
        read_v(st); SB();
        pv1(I0{}, I0{}); SB(); pv1(I0{}, I1{}); SB(); pv1(I0{}, I2{}); SB(); pv1(I0{}, I3{}); SB(); dma_k(dma_a); SB();
        pv1(I0{}, I4{}); SB(); pv1(I0{}, I5{}); SB(); pv1(I0{}, I6{}); SB(); pv1(I0{}, I7{}); SB();
    };
    auto period_tail = [&](int p) __attribute__((always_inline)) {
        // Sources of period p+3's tiles (issued at the top of period p+1) from
        // pages read one period ago; then the pages for period p+4.
        dsA = dma_sources(geo, lb, tile_of(2 * p + 2 * DEPTH + 2), w, lane, __builtin_amdgcn_readfirstlane(pgA_next));
        dsB = dma_sources(geo, lb, tile_of(2 * p + 2 * DEPTH + 3), w, lane, __builtin_amdgcn_readfirstlane(pgB_next));
        pgA_next = lds_page(tile_of(2 * p + 2 * DEPTH + 4), dma_half(w));
        pgB_next = lds_page(tile_of(2 * p + 2 * DEPTH + 5), dma_half(w));
    };

    // One loop per wave role (a shared body would carry the skewed role's
    // live scores across the back-edge for every wave and spill). Period p:
    // DMA period p+2's tiles into the stages last read in period p-2; at the
    // end wait for period p+1's DMAs (vmcnt <= 4) and publish with one
    // barrier. Bottom-tested (num_periods >= 1) so the epilogue's AGPR copies
    // stay out of the header.
    const bool skew = par == 1;
    if (!skew) {
        // In-order role: QK, softmax, PV of this period's tile.
        int p = 0;
        do {
            const int t = 2 * p + par;
            const bool has_tile = query_wave && t < n;
            auto dma_k = [&](int k) __attribute__((always_inline)) { dma_issue_pair(sm_base, p + DEPTH, w, dsA, dsB, k); };
            const unsigned int st = stage_of(p);
            if (has_tile) {
                qk_block(st, dma_k, 0, 1);
                softmax_block(t, dma_k, 2);
                pv_block(st, dma_k, 3);
            } else {
                dma_k(0); dma_k(1); dma_k(2); dma_k(3);
            }
            period_tail(p);
            wait_vm<(DEPTH - 1) * DMA_PER_WAVE_PER_PERIOD>();  // period p+1's tiles have landed
            lds_barrier();
        } while (++p < num_periods);
    } else {
        // Skewed role (shares its SIMD with an in-order wave): softmax and PV
        // of the previous period's tile (scores carried in registers, V
        // re-read from its still-intact stage) while the partner runs QK
        // MFMAs, then QK of this period's tile while the partner is in
        // softmax/PV.
        int p = 0;
        do {
            const int t = 2 * p + par;
            const bool has_tile = query_wave && t < n;
            const bool has_prev = query_wave && p >= 1 && (t - 2) < n;
            auto dma_k = [&](int k) __attribute__((always_inline)) { dma_issue_pair(sm_base, p + DEPTH, w, dsA, dsB, k); };
            if (has_prev) {
                softmax_block(t - 2, dma_k, 0);
                pv_block(stage_of(p - 1), dma_k, 1);
            } else {
                dma_k(0); dma_k(1);
            }
            if (has_tile) qk_block(stage_of(p), dma_k, 2, 3);
            else { dma_k(2); dma_k(3); }
            period_tail(p);
            wait_vm<(DEPTH - 1) * DMA_PER_WAVE_PER_PERIOD>();
            lds_barrier();
        } while (++p < num_periods);
        // Softmax + PV of the last tile: its stage was last written two
        // periods before the final DMAs, so it is intact.
        const int t_last = 2 * (num_periods - 1) + 1;
        if (query_wave && t_last < n) {
            auto dma_none = [&](int) {};
            softmax_block(t_last, dma_none, 0);
            pv_block(stage_of(num_periods - 1), dma_none, 0);
        }
    }
    wait_vm<0>();  // trailing (clamped, dead) DMAs must land before the wave exits

    // Merge half-wave sums and scatter to the original head/row workspace.
    // The normalization shuffle still indexes the MFMA tile, not the mapped row.
    if (query_wave) {
#pragma unroll
        for (int hh = 0; hh < 1; ++hh) {
            float l = l_run[hh] + __shfl_xor(l_run[hh], 32);
            const float inv_l_self = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
            for (int rr = 0; rr < 16; ++rr) {
                const int tile_q = (rr / 4) * 8 + g * 4 + (rr % 4);
                const float inv_l = __shfl(inv_l_self, tile_q);
                const auto dst_query = sf_flat::query_address(head_group, hw, tile_q);
                const size_t out_base = ((size_t)(r * SQW + dst_query.row) * H + dst_query.head + hh) * D;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const size_t row_head = out_base / D;
                    bf16 *dst = O + (row_head * (2 * num_splits) + ps) * D + j * 32 + c32;
                    // Retain the existing rounding, but store its native BF16 bytes.
                    *dst = (bf16)(acc_o[hh][j][rr] * inv_l);
                }
            }
            if (g == 0) {
                const float lse_v = l > 0.f ? m_run[hh] + log2f(l) : -__builtin_inff();
                LSE[(lse_idxA + hh) * (2 * num_splits) + ps] = lse_v;
            }
        }
    }
    }  // active split

}

#endif  // gfx950 or host
