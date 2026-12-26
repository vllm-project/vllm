# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cluster MLA query RMSNorm, Q_B projection, W_UK absorption and paged FP8 KV insert.
Static weights load before the PDL wait; current-token data is consumed after it.

DSA (`dsa=True`, Kimi K3.1): the normalized q_c rows are also stored for the indexer
query projection. On FlashMLA sparse the query rows are BF16 and the KV row is written
in the fp8_ds_mla layout (per 128-column power-of-two scales, BF16 k_pe); with `fp8`
(FlashInfer sparse) both are per-tensor FP8 as for dense MLA, or (`nvfp4`, prims_ts)
the query is per-tensor FP8 and the KV row is written in the nvfp4_ds_mla layout."""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int64, Uint32

from vllm import envs

from ..common import watchdog as wd
from ..common.primitives import (
    alloc,
    asm,
    at,
    bf16x2,
    bits_float,
    copy_evict,
    copy_g2s,
    copy_s2cluster,
    div_rn,
    ds_tile_scale,
    float_bits,
    fma,
    fma2,
    fp8_bits,
    launch,
    ldmatrix,
    load_bf16x8,
    load_volatile,
    load_words,
    mma_into,
    mul2,
    multicast_words,
    nvfp4_scale,
    pack_e2m1,
    pack_fp8,
    prefetch_l2,
    published,
    query_norm_rsqrt,
    smem_words,
    store_bf16_pair,
    store_fp8_pair,
    store_shared_words,
    store_words,
    unpack_bf16,
    view,
    wait,
    warp_sum,
    zeros,
)

KP = 1536 + 32  # padded Q_B / x row (elements): 3136 B, conflict-free 16 B fragments
# The smallest batch on the tiled kernel (per head count):
# its 16-request tiles beat FP32 FMAs from B4 at 12 heads and from B6 at 6 heads;
# other head counts (TP1 / DEP: 96) tile from B4.
TILED_FROM = {12: 4, 6: 6}


def tiled_from(heads: int) -> int:
    """The smallest batch MlaQuery tiles at `heads` local heads."""
    return TILED_FROM.get(heads, 4)


# The TP8+DCP8 (12 local heads) DSA query crosses the DCP gather as FP8
# (VLLM_K31_DSA_FP8_QWIRE=0: as BF16). The sender's FP8 branch computes
# e4m3_satfinite(f32(bf16(v)) * q_scale_inv) with the same
# cvt.rn.satfinite.e4m3x2.f32 the BF16-wire receiver (dsa.wire_wait) applies to
# the received BF16, and q_scale_inv is the layer's replicated per-tensor
# constant, so FlashInfer's FP8 operand is bitwise the BF16 wire's at half the
# wire bytes and without the receiver conversion kernel.
FP8_QWIRE = envs.VLLM_K31_DSA_FP8_QWIRE


def fp8_query_wire(heads, dcp):
    """Whether the FP8 query wire replaces the BF16 wire at (heads, dcp)."""
    return FP8_QWIRE and (heads, dcp) == (12, 8)


def bf16_dsa_exchange(heads, dcp, fp8, *, nvfp4_kv):
    """BF16 Q for standard FP8 KV only. Routed weight format is independent."""
    if fp8_query_wire(heads, dcp):
        return False
    return fp8 and not nvfp4_kv and (heads, dcp) in ((12, 8), (6, 16))


Q_SENT = 0xFFFFFFFF  # q mailbox sentinel: four FP8 0xFF bytes, never written
# fp8_ds_mla row: 512 FP8 latent bytes, 4 FP32 tile scales, 64 BF16 k_pe.
DS_SCALES, DS_ROPE = 512, 528
# nvfp4_ds_mla row (352 B): 512 E2M1 latent values, 64 unscaled E4M3 k_pe, then the
# E4M3 scales of the 32 16-value blocks (block s at byte 8 * (s % 4) + s // 4).
NVFP4_ROPE, NVFP4_SCALES = 256, 320


@cute.jit
def pow2_ceil(value: Float32):
    """exp2(ceil(log2(value))) of a positive normal FP32, bit-exact."""
    bits = Uint32(float_bits(value))
    exponent = bits >> 23
    if bits & 0x7FFFFF:
        exponent += 1
    return bits_float(exponent << 23)


@cute.jit
def half_warp_max(value: Float32):
    for shift in cutlass.range_constexpr(3, -1, -1):
        value = cute.arch.fmax(value, cute.arch.shuffle_sync_bfly(value, 1 << shift))
    return value


class MlaQuery:
    """A cluster splits one head's 192 Q_B rows; each CTA then absorbs its share of the
    512 latent columns. Small batches (below TILED_FROM) are served by one CTA per
    cluster part with FP32 FMAs; wider batches tile 16-64 requests per CTA (one wave
    of 96 CTAs at B64 for both head counts) and use BF16 MMAs (FP32 accumulation).

    `dcp` (decode context parallel size; args then end with this parity's local q
    mailbox, its multicast address and the rank): each CTA also multicasts the query
    bytes it wrote into head block `rank` of every rank's Lamport q mailbox
    (mla.dcp.DcpBox), then polls its share of the gathered mailbox until no word is
    the sentinel, so the next kernel reads the gathered query. DSA publishes BF16
    rows into a mailbox of `q_heads` (FlashMLA's padding) rows per token. Above 64
    rows (several tiles per head, more CTAs than one wave) each tile polls only its
    own tokens, so a resident tile never waits for one that is not yet scheduled.

    DSA query overlap (dsa.overlap): `store_qc=False` leaves the q_c rows to
    QueryNorm and `poll=False` leaves the mailbox poll to QueryWait.

    Stock numerics: K3 MLA normalizes q_a as the Triton fused_q_kv_rmsnorm, K3.1 DSA
    (`dsa`) as vllm_c's rms_norm and writes as concat_and_cache_(ds_)mla. A per-tensor
    FP8 KV row is divided by k_scale (`args[8]`) as concat_and_cache_mla does under
    DSA, and multiplied by its inverse (`args[8]`) as K3 MLA's fused insert does.
    """

    def __init__(
        self,
        heads: int,
        batch: int,
        *,
        q_b_cp_async: bool = False,
        dcp: int = 0,
        dsa: bool = False,
        fp8: bool = False,
        nvfp4: bool = False,
        q_heads: int = 0,
        store_qc: bool = True,
        poll: bool = True,
        late: bool = False,
        release: bool = True,
        pdl: bool = True,
        rep: bool = False,
    ):
        assert not nvfp4 or (dsa and fp8), "nvfp4_ds_mla takes the FP8 DSA query"
        # k31-gb300 DSA-6 hybrid: also insert every row into the replicated latent pool
        # (the two args before the stream: pool [rows, 576] bytes, its slots [B] int64).
        assert not rep or (dsa and fp8 and not nvfp4), rep
        self.rep = rep
        # The q_a RMSNorm in the Triton form (K3 MLA), else vllm_c's (K3.1 DSA).
        self.triton_norms = not dsa
        tiled = tiled_from(heads)
        self.heads, self.batch, self.wide = heads, batch, batch >= tiled
        self.dcp, self.dsa = dcp, dsa
        self.qc_rows, self.poll = dsa and store_qc, dcp and poll
        # DSA "late" query overlap (TP): launched after the indexer's last kernel,
        # whose inputs it does not read, it runs beside it and waits for it (the
        # PDL dependency) only at its end, so the sparse core still waits for both.
        assert not late or (dsa and not dcp), "late: the TP DSA query only"
        self.late = late
        # release: launch the next kernel early (PDL); off when it reads this
        # kernel's outputs before its own PDL wait (FlashInfer prims_ts' split-KV
        # decode after a late query).
        self.release = release
        # fp8_ds_mla cache with a BF16 query (FlashMLA sparse), else per-tensor FP8.
        self.ds = dsa and not fp8
        # Keep the cache writer selected by self.ds and self.nvfp4. The wire
        # carries the BF16 result before the recipient applies the FI scale.
        native_wire = dsa and bf16_dsa_exchange(heads, dcp, fp8, nvfp4_kv=nvfp4)
        if native_wire:
            assert q_heads == 128
            self.poll = False  # the conversion kernel polls the BF16 sentry
        self.q_bf16 = self.ds or native_wire
        self.nvfp4 = nvfp4  # nvfp4_ds_mla KV rows (FlashInfer prims_ts)
        # q mailbox geometry: rows per token, element bytes, args index of the box.
        self.q_heads = q_heads or dcp * heads
        self.q_bytes, self.box_arg = 2 if self.q_bf16 else 1, 12 if dsa else 11
        self.cluster = 16 if heads == 6 and not self.wide else 8
        self.rows, self.latent = 192 // self.cluster, 512 // self.cluster
        self.groups, self.p_per_group = 256 // self.latent, self.latent // 2
        self.tokens = 1 if batch == 2 else min(batch, 8)
        if self.wide:
            self.tokens = 16 if batch <= 16 else 32 if batch <= 32 or heads < 8 else 64
        self.grid = (self.cluster, heads, (batch + self.tokens - 1) // self.tokens)
        self.tile_poll = self.wide and batch > 64
        carveout = 100 if batch > 1 else None
        # pdl: launch with programmatic dependency (land early, wait in-kernel);
        # off: start only once the kernel it follows completes.
        self.options = dict(
            cluster=self.cluster, preferred_smem_carveout=carveout, pdl=pdl
        )
        self.q_b_cp_async = q_b_cp_async

    @cute.jit
    def __call__(self, *args):
        kernel = self.tiled if self.wide else self.kernel
        launch(kernel, args, self.grid, 256, **self.options)

    @cute.jit
    def live(self, token):
        return cutlass.const_expr(not self.wide) or token < self.batch

    @cute.jit
    def publish(self, args, tok0, tid):
        """DCP: this CTA's query bytes (latent columns L*part.. as 16 B, the rope rows
        of Q_B rows R*part.. as 4 B multicast stores) -> every rank's q mailbox (FP8
        bytes are never 0xFF: no word is the sentinel)."""
        output = args[10]
        box_mc, rank = args[self.box_arg + 1 : self.box_arg + 3]
        part, head, _ = cute.arch.block_idx()
        R, L, E = self.rows, self.latent, self.q_bytes
        per: cutlass.Constexpr = 16 // E  # elements per 16 B chunk
        chunks: cutlass.Constexpr = L // per
        items: cutlass.Constexpr = chunks + R * E // 4
        pitch: cutlass.Constexpr = 576 * E
        cute.arch.sync_threads()
        for i in range(tid, self.tokens * items, 256):
            t, w = i // items, i % items
            p = R * part + (4 // E) * (w - chunks)  # Q_B row of a rope word
            row = (tok0 + t) * self.q_heads + rank * self.heads + head
            if w < chunks:
                col = L * part + per * w
                if self.live(tok0 + t):
                    words = load_words(
                        at(output, tok0 + t, head, col), count=4, mutable=True
                    )
                    multicast_words(box_mc + Int64(row) * pitch + col * E, words)
            elif self.live(tok0 + t) & (p >= 128):
                col = 512 + p - 128
                word = load_words(
                    at(output, tok0 + t, head, col), count=1, mutable=True
                )
                address = box_mc + Int64(row) * pitch + col * E
                multicast_words(address, word, kind="b32")

    @cute.jit
    def gathered(self, args, tid, tok0=0):
        """DCP: poll this CTA's share of the gathered mailbox (16 B chunks of the
        B x DCP*H x 576 bytes) until every rank's bytes have landed (`tile_poll`:
        the share of this tile's tokens from `tok0`)."""
        mailbox = args[self.box_arg]
        part, head, tile = cute.arch.block_idx()
        row: cutlass.Constexpr = 36 * self.q_bytes  # 16 B chunks per head row
        token: cutlass.Constexpr = self.dcp * self.heads * row  # published per token
        tiles: cutlass.Constexpr = 1 if self.tile_poll else self.grid[2]
        threads: cutlass.Constexpr = self.grid[0] * self.grid[1] * tiles * 256
        polled: cutlass.Constexpr = self.tokens if self.tile_poll else self.batch
        chunks: cutlass.Constexpr = polled * token
        if cutlass.const_expr(self.tile_poll):
            first = tok0 * token + (head * self.cluster + part) * 256 + tid
            last = (tok0 + min(self.tokens, self.batch - tok0)) * token - 1
        else:
            first = ((tile * self.heads + head) * self.cluster + part) * 256 + tid
            last = chunks - 1  # threads past the end re-poll it
        for i0 in cutlass.range_constexpr(0, -(-chunks // threads), 8):
            n: cutlass.Constexpr = min(8, -(-chunks // threads) - i0)
            picks = [min(first + (i0 + i) * threads, last) for i in range(n)]
            sources = [
                mailbox.iterator + (c // token * self.q_heads * row + c % token) * 16
                for c in picks
            ]
            loads = [load_volatile(source, count=4) for source in sources]
            for i in cutlass.range_constexpr(n):  # the loads above are in flight
                words = loads[i]
                wd_t10 = wd.start()
                while not published(words, sentinel=Q_SENT):
                    words = load_volatile(sources[i], count=4)
                    wd.check(wd_t10, "mla.query.qpoll", src=i, seen=words[0], address=wd.addr(sources[i]))
                wd.passed("mla.query.qpoll")

    @cute.kernel
    def kernel(self, args):
        qkv, w_qa, w_kva, w_qb, w_uk, cache, slots, q_scale_inv = args[0:8]
        k_scale_inv, eps, output = args[8:11]
        tid, _, _ = cute.arch.thread_idx()
        part, head, tok0 = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        B, R, L, G = self.tokens, self.rows, self.latent, self.groups
        smem = cutlass.utils.SmemAllocator()
        qb = alloc(smem, BFloat16, (R, 1536), 128)
        uk = alloc(smem, BFloat16, (128, L))
        qa = alloc(smem, BFloat16, 1536)
        xq = alloc(smem, BFloat16, (B, 1536))
        qrow = alloc(smem, Float32, (R, B))
        qn = alloc(smem, Float32, (B, 128))
        red = alloc(smem, Float32, (G, B, L))
        ss = alloc(smem, Float32, (8, max(B, 2)))
        if cutlass.const_expr(not self.q_b_cp_async):
            barw = smem.allocate(cutlass.Uint64, 8)
        barq = smem.allocate(cutlass.Uint64, 8)
        if tid == 0:
            if cutlass.const_expr(not self.q_b_cp_async):
                cute.arch.mbarrier_init(barw, 1)
            cute.arch.mbarrier_init(barq, 1)
            cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(not self.q_b_cp_async):
                cute.arch.mbarrier_arrive_and_expect_tx(barw, R * 1536 * 2)
                copy_evict(
                    qb.iterator,
                    w_qb.iterator + (head * 192 + part * R) * 1536,
                    size=R * 1536 * 2,
                    barrier=barw,
                )
            cute.arch.mbarrier_arrive_and_expect_tx(barq, B * 128 * 4)
        cute.arch.cluster_arrive_relaxed()
        for c in range(tid, 128 * L // 8, 256):
            p, j = c // (L // 8), c % (L // 8)
            copy_evict(uk.iterator + p * L + j * 8, at(w_uk, head, p, part * L + j * 8))
        if tid < 192:
            copy_evict(qa.iterator + tid * 8, w_qa.iterator + tid * 8)
        cute.arch.cp_async_commit_group()
        if cutlass.const_expr(self.q_b_cp_async):
            for c in range(tid, R * 1536 // 8, 256):
                dst = qb.iterator + c * 8
                src = w_qb.iterator + (head * 192 + part * R) * 1536 + c * 8
                copy_evict(dst, src)
            cute.arch.cp_async_commit_group()
        self.pdl_start()
        qsi = q_scale_inv[0]
        xv = cute.make_rmem_tensor((B, 8), Float32)
        for b in cutlass.range_constexpr(B):
            total = Float32(0)
            if (tid < 192) & self.live(tok0 + b):
                values = load_bf16x8(at(qkv, tok0 + b, tid * 8), mutable=True)
                for i in cutlass.range_constexpr(8):
                    xv[b, i] = values[i]
                    total = fma(values[i], values[i], total)
            total = warp_sum(total)
            if lane == 0:
                ss[warp, b] = total
        cute.arch.cp_async_wait_group(1 if self.q_b_cp_async else 0)
        cute.arch.sync_threads()
        if tid < 192:
            weights = load_bf16x8(qa.iterator + tid * 8, shared=True)
            for b in cutlass.range_constexpr(B):
                total = Float32(0)
                for w in cutlass.range_constexpr(8):
                    total += ss[w, b]
                rr = query_norm_rsqrt(total, eps, triton=self.triton_norms)
                for i in cutlass.range_constexpr(8):
                    xq[b, tid * 8 + i] = BFloat16(xv[b, i] * rr * weights[i])
        cute.arch.sync_threads()
        if cutlass.const_expr(self.qc_rows):
            self.store_qc(args, xq.iterator, 1536, tok0, B, (part, head), tid)
        if cutlass.const_expr(self.q_b_cp_async):
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
        else:
            wait(barw)
        for row in range(warp, R, 8):
            acc = zeros((B, 2), Float32)
            for chunk in cutlass.range_constexpr(6):
                k = (chunk * 32 + lane) * 8
                weights = load_bf16x8(qb.iterator + row * 1536 + k, shared=True)
                for b in cutlass.range_constexpr(B):
                    values = load_bf16x8(xq.iterator + b * 1536 + k, shared=True)
                    for i in cutlass.range_constexpr(8):
                        acc[b, i % 2] = fma(weights[i], values[i], acc[b, i % 2])
            for b in cutlass.range_constexpr(B):
                value = warp_sum(acc[b, 0] + acc[b, 1])
                if lane == 0:
                    qrow[row, b] = Float32(BFloat16(value))
        cute.arch.sync_threads()
        cute.arch.cluster_wait()
        nrows = min(R, max(0, 128 - R * part))
        for i in range(tid, nrows * B * self.cluster, 256):
            dst, jb = i % self.cluster, i // self.cluster
            j, b = jb % nrows, jb // nrows
            cute.arch.store_async_dsmem(
                qn.iterator + b * 128 + R * part + j, float_bits(qrow[j, b]), barq, dst
            )
        for i in range(tid, R * B, 256):
            j, b = i % R, i // R
            p = R * part + j
            if (p >= 128) & self.live(tok0 + b):
                if cutlass.const_expr(self.q_bf16):
                    output[tok0 + b, head, 512 + p - 128] = BFloat16(qrow[j, b])
                else:
                    output[tok0 + b, head, 512 + p - 128] = fp8_bits(qrow[j, b] * qsi)
        wait(barq)
        latent_col, group = tid % L, tid // L
        acc = zeros((B, 2), Float32)
        for i in cutlass.range_constexpr(self.p_per_group):
            p = group * self.p_per_group + i
            w = Float32(uk[p, latent_col])
            for b in cutlass.range_constexpr(B):
                acc[b, i % 2] = fma(qn[b, p], w, acc[b, i % 2])
        for b in cutlass.range_constexpr(B):
            red[group, b, latent_col] = acc[b, 0] + acc[b, 1]
        cute.arch.sync_threads()
        for i in range(tid, L * B, 256):
            b, ll = i // L, i % L
            value = Float32(0)
            for g in cutlass.range_constexpr(G):
                value += red[g, b, ll]
            if self.live(tok0 + b):
                if cutlass.const_expr(self.q_bf16):
                    output[tok0 + b, head, L * part + ll] = BFloat16(value)
                else:
                    rounded = Float32(BFloat16(value))
                    output[tok0 + b, head, L * part + ll] = fp8_bits(rounded * qsi)
        if cutlass.const_expr(self.dcp):
            self.publish(args, tok0, tid)
        valid = (head == 0) & (part < B) & self.live(tok0 + part)
        if cutlass.const_expr(self.ds):
            self.insert_ds(args, ss, tok0, part, valid, tid)
        elif cutlass.const_expr(self.nvfp4):
            self.insert_nvfp4(args, ss, tok0, part, valid, tid)
        else:
            self.insert(args, ss, tok0, part, valid, tid)
        if cutlass.const_expr(self.poll):
            self.gathered(args, tid)
        if cutlass.const_expr(self.late):
            cute.arch.griddepcontrol_wait()

    @cute.jit
    def pdl_start(self):
        """The PDL wait for the kernel before (late: none, see __init__) and the
        early launch of the next one."""
        if cutlass.const_expr(not self.late):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.release):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def kv_fp8(self, value, scale):
        """The pre-FP8 value of a per-tensor FP8 KV element: under DSA divided by
        k_scale (concat_and_cache_mla), else times its inverse (K3 MLA's insert)."""
        if cutlass.const_expr(self.dsa):  # noqa: SIM108 (compile time)
            value = div_rn(value, scale)
        else:
            value = value * scale
        return value

    @cute.jit
    def insert(self, args, ss, tok0, j, valid, tid):
        """RMSNorm the current latent KV row of request tok0 + j and write it, with
        k_pe, to its FP8 cache slot."""
        qkv, w_kva, (cache, slots), (k_scale_inv, eps) = (
            args[0],
            args[2],
            args[5:7],
            args[8:10],
        )
        lane, warp = tid % 32, tid // 32
        slot = cutlass.Int64(-1)
        rslot = cutlass.Int64(-1)
        if valid:
            slot = slots[tok0 + j]
            if cutlass.const_expr(self.rep):
                rslot = args[-1][tok0 + j]
        if (slot >= 0) | (rslot >= 0):
            ks = k_scale_inv[0]  # k_scale under DSA, else its inverse
            xx = cute.make_rmem_tensor(8, Float32)
            total = Float32(0)
            if tid < 64:
                values = load_bf16x8(at(qkv, tok0 + j, 1536 + tid * 8), mutable=True)
                for i in cutlass.range_constexpr(8):
                    xx[i] = values[i]
                    total = fma(values[i], values[i], total)
            total = warp_sum(total)
            cute.arch.sync_threads()
            if (lane == 0) & (warp < 2):
                ss[warp, 0] = total
            cute.arch.sync_threads()
            page, offset = slot // cache.shape[1], slot % cache.shape[1]
            if tid < 64:
                mean = fma(ss[0, 0] + ss[1, 0], Float32(1 / 512), eps)
                rr = cute.math.rsqrt(mean, fastmath=True)
                weights = load_bf16x8(w_kva.iterator + tid * 8)
                for i in cutlass.range_constexpr(8):
                    normed = Float32(BFloat16(xx[i] * rr * weights[i]))
                    byte = fp8_bits(self.kv_fp8(normed, ks))
                    if slot >= 0:
                        cache[page, offset, tid * 8 + i] = byte
                    if cutlass.const_expr(self.rep):
                        if rslot >= 0:
                            args[-2][rslot, tid * 8 + i] = byte
            elif tid < 72:
                c = tid - 64
                values = load_bf16x8(at(qkv, tok0 + j, 2048 + c * 8), mutable=True)
                for i in cutlass.range_constexpr(8):
                    value = self.kv_fp8(values[i], ks)
                    byte = fp8_bits(value)
                    if slot >= 0:
                        cache[page, offset, 512 + c * 8 + i] = byte
                    if cutlass.const_expr(self.rep):
                        if rslot >= 0:
                            args[-2][rslot, 512 + c * 8 + i] = byte

    @cute.jit
    def insert_ds(self, args, ss, tok0, j, valid, tid):
        """`insert` in the fp8_ds_mla layout: each 128-column tile of the RMSNormed
        BF16 latent is scaled by the stock writer's exp2(ceil(log2(max(amax / 448,
        1e-4)))) (16 lanes per tile), and k_pe is stored unquantized."""
        qkv, w_kva, (cache, slots), eps = args[0], args[2], args[5:7], args[9]
        lane, warp = tid % 32, tid // 32
        slot = cutlass.Int64(-1)
        if valid:
            slot = slots[tok0 + j]
        if slot >= 0:
            xx = cute.make_rmem_tensor(8, Float32)
            total = Float32(0)
            if tid < 64:
                values = load_bf16x8(at(qkv, tok0 + j, 1536 + tid * 8), mutable=True)
                for i in cutlass.range_constexpr(8):
                    xx[i] = values[i]
                    total = fma(values[i], values[i], total)
            total = warp_sum(total)
            cute.arch.sync_threads()
            if (lane == 0) & (warp < 2):
                ss[warp, 0] = total
            cute.arch.sync_threads()
            page, offset = slot // cache.shape[1], slot % cache.shape[1]
            if tid < 64:
                mean = fma(ss[0, 0] + ss[1, 0], Float32(1 / 512), eps)
                rr = cute.math.rsqrt(mean, fastmath=True)
                weights = load_bf16x8(w_kva.iterator + tid * 8)
                amax = Float32(0)
                for i in cutlass.range_constexpr(8):
                    xx[i] = Float32(BFloat16(xx[i] * rr * weights[i]))
                    amax = cute.arch.fmax(amax, abs(xx[i]))
                amax = half_warp_max(amax)
                scale = ds_tile_scale(amax)
                inverse = Float32(1) / scale
                words = [
                    pack_fp8(tuple(xx[4 * w + i] * inverse for i in range(4)))
                    for w in range(2)
                ]
                store_words(at(cache, page, offset, tid * 8), tuple(words))
                if lane % 16 == 0:
                    tile_scale = at(cache, page, offset, DS_SCALES + 4 * (tid // 16))
                    store_words(tile_scale, (float_bits(scale),))
            elif tid < 72:
                c = tid - 64
                words = load_words(
                    at(qkv, tok0 + j, 2048 + c * 8), count=4, mutable=True
                )
                store_words(at(cache, page, offset, DS_ROPE + c * 16), words)

    @cute.jit
    def insert_nvfp4(self, args, ss, tok0, j, valid, tid):
        """`insert` in the nvfp4_ds_mla layout (byte-exact with vLLM's writer): each
        16-value block of the RMSNormed BF16 latent (two lanes) gets the E4M3 scale
        sf = max(amax / 6, 2^-9) and is stored as E2M1 of x * (1 / sf); k_pe is
        stored as unscaled E4M3."""
        qkv, w_kva, (cache, slots), eps = args[0], args[2], args[5:7], args[9]
        lane, warp = tid % 32, tid // 32
        slot = cutlass.Int64(-1)
        if valid:
            slot = slots[tok0 + j]
        if slot >= 0:
            xx = cute.make_rmem_tensor(8, Float32)
            total = Float32(0)
            if tid < 64:
                values = load_bf16x8(at(qkv, tok0 + j, 1536 + tid * 8), mutable=True)
                for i in cutlass.range_constexpr(8):
                    xx[i] = values[i]
                    total = fma(values[i], values[i], total)
            total = warp_sum(total)
            cute.arch.sync_threads()
            if (lane == 0) & (warp < 2):
                ss[warp, 0] = total
            cute.arch.sync_threads()
            page, offset = slot // cache.shape[1], slot % cache.shape[1]
            if tid < 64:
                mean = fma(ss[0, 0] + ss[1, 0], Float32(1 / 512), eps)
                rr = cute.math.rsqrt(mean, fastmath=True)
                weights = load_bf16x8(w_kva.iterator + tid * 8)
                amax = Float32(0)
                for i in cutlass.range_constexpr(8):
                    xx[i] = Float32(BFloat16(xx[i] * rr * weights[i]))
                    amax = cute.arch.fmax(amax, abs(xx[i]))
                amax = cute.arch.fmax(amax, cute.arch.shuffle_sync_bfly(amax, 1))
                code, inverse = nvfp4_scale(amax)
                word = pack_e2m1(tuple(xx[i] * inverse for i in range(8)))
                store_words(at(cache, page, offset, tid * 4), (word,))
                if lane % 2 == 0:
                    s = tid // 2
                    byte = NVFP4_SCALES + 8 * (s % 4) + s // 4
                    cache[page, offset, byte] = cutlass.Uint8(code)
            elif tid < 72:
                c = tid - 64
                values = load_bf16x8(at(qkv, tok0 + j, 2048 + c * 8), mutable=True)
                words = tuple(
                    pack_fp8(tuple(values[4 * w + i] for i in range(4)))
                    for w in range(2)
                )
                store_words(at(cache, page, offset, NVFP4_ROPE + c * 8), words)

    @cute.jit
    def store_qc(self, args, rows, pitch, tok0, tokens, block, tid):
        """DSA: the first CTA stores the `tokens` normalized q_c rows staged at
        `rows` (`pitch` elements apart), 16 B per thread and chunk."""
        if (block[0] == 0) & (block[1] == 0):
            for c in range(tid, tokens * 192, 256):
                t, chunk = c // 192, c % 192
                if self.live(tok0 + t):
                    source = rows + t * pitch + chunk * 8
                    words = load_words(source, count=4, shared=True)
                    store_words(at(args[11], tok0 + t, chunk * 8), words)

    @cute.kernel
    def tiled(self, args):
        """B>8: T requests per CTA. Q_B fragments load to registers before the PDL
        wait; in-place RMSNorm of the staged rows, split-K Q_B MMAs over the warps,
        nope rows gathered from the six producing CTAs by bulk DSMEM copies (into the
        dead x rows), then W_UK MMAs (warp w owns latent columns 8w..8w+7)."""
        qkv, w_qa, w_qb, w_uk, q_scale_inv = (args[i] for i in (0, 1, 3, 4, 7))
        eps, output = args[9], args[10]
        tid, _, _ = cute.arch.thread_idx()
        part, head, tok0 = cute.arch.block_idx()
        tok0 *= self.tokens
        smem = cutlass.utils.SmemAllocator()
        T, R, L = self.tokens, self.rows, self.latent
        MT, senders = T // 16, (128 + R - 1) // R
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        xq = alloc(smem, BFloat16, (T, KP), 128)
        uk = alloc(smem, BFloat16, (128, L + 8), 128)  # 144 B rows for ldmatrix
        qa = alloc(smem, BFloat16, 1536)
        ss = alloc(smem, Float32, (8, 2))
        barq = smem.allocate(cutlass.Uint64, 8)
        # After the Q_B MMAs the x rows hold the split-K partials, then our nope rows
        # and the six producers' (peers write them only after our cluster arrival).
        red = view(xq.iterator, 0, Float32, (8, T * R // 32, 32), (T * R, 32, 1))
        qblk = view(xq.iterator, 8 * T * R * 4, BFloat16, (T, R), (R, 1))
        qn = view(xq.iterator, 9 * T * R * 4, BFloat16, (senders, T, R), (T * R, R, 1))
        if tid == 0:
            cute.arch.mbarrier_init(barq, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.mbarrier_arrive_and_expect_tx(barq, senders * T * R * 2)
        # Split-K Q_B: warp w owns k = 192w..192w+191 (8 values per lane and 32-wide
        # chunk; the x fragments use the same permutation). L2 now, registers later.
        rows = head * 192 + part * R + group
        qb_at = [
            [
                at(w_qb, rows + 8 * n, (6 * warp + cc) * 32 + 8 * quarter)
                for n in range(3)
            ]
            for cc in range(6)
        ]
        for chunk in qb_at:
            for address in chunk:
                prefetch_l2(address)
        for c in range(tid, 128 * L // 8, 256):
            p, j = c // (L // 8), c % (L // 8)
            dst = uk.iterator + p * (L + 8) + j * 8
            copy_evict(dst, at(w_uk, head, p, part * L + j * 8))
        if tid < 192:
            copy_evict(qa.iterator + tid * 8, w_qa.iterator + tid * 8)
        cute.arch.cp_async_commit_group()
        self.pdl_start()
        for c in range(tid, T * 192, 256):
            t, j = c // 192, c % 192
            if self.live(tok0 + t):
                copy_g2s(xq.iterator + t * KP + j * 8, at(qkv, tok0 + t, j * 8))
        cute.arch.cp_async_commit_group()
        qsi = q_scale_inv[0]
        # The KV insert overlaps the staging of x (CTA j of the tile owns request j).
        j = head * self.cluster + part
        valid = (j < T) & self.live(tok0 + j)
        if cutlass.const_expr(self.ds):
            self.insert_ds(args, ss, tok0, j, valid, tid)
        elif cutlass.const_expr(self.nvfp4):
            self.insert_nvfp4(args, ss, tok0, j, valid, tid)
        else:
            self.insert(args, ss, tok0, j, valid, tid)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        # Packed FP32 pairs: the same IEEE ops in the same order as the scalar form.
        gamma = []
        for i in cutlass.range_constexpr(6):
            gamma += list(load_bf16x8(qa.iterator + 256 * i + 8 * lane, shared=True))
        for pair in cutlass.range_constexpr(T // 16):  # requests warp + 8k, two at once
            xrows = [xq.iterator + (warp + 16 * pair + 8 * h) * KP for h in range(2)]
            values: list = []
            rr: list = []
            for h in cutlass.range_constexpr(2):
                values.append([])
                for i in cutlass.range_constexpr(6):
                    for word in smem_words(xrows[h] + 256 * i + 8 * lane):
                        values[h] += list(unpack_bf16(word))
            for h in cutlass.range_constexpr(2):
                zero = Float32(0), Float32(0)
                chains = [zero, zero]  # (0, 1), (2, 3): element e feeds chain e % 4
                for e in cutlass.range_constexpr(0, 48, 2):
                    x = values[h][e], values[h][e + 1]
                    chains[e % 4 // 2] = fma2(x, x, chains[e % 4 // 2])
                (c0, c1), (c2, c3) = chains
                total = warp_sum((c0 + c1) + (c2 + c3))
                rr.append(query_norm_rsqrt(total, eps, triton=self.triton_norms))
            for h in cutlass.range_constexpr(2):
                for i in cutlass.range_constexpr(6):
                    words = []
                    for e in cutlass.range_constexpr(8 * i, 8 * i + 8, 2):
                        x = values[h][e], values[h][e + 1]
                        y = mul2(mul2(x, (rr[h], rr[h])), (gamma[e], gamma[e + 1]))
                        words.append(bf16x2(*y))
                    store_shared_words(xrows[h] + 256 * i + 8 * lane, tuple(words))
        qbr = [[load_words(address, count=4) for address in chunk] for chunk in qb_at]
        cute.arch.sync_threads()
        if cutlass.const_expr(self.qc_rows):
            self.store_qc(args, xq.iterator, KP, tok0, T, (part, head), tid)
        acc = zeros((MT * 3, 4), Float32)
        for cc in cutlass.range_constexpr(6):
            k = (6 * warp + cc) * 32 + 8 * quarter
            z = qbr[cc]
            for m in cutlass.range_constexpr(MT):
                x, y = (
                    load_words(xq.iterator + r * KP + k, count=4, shared=True)
                    for r in (16 * m + group, 16 * m + group + 8)
                )
                for n in cutlass.range_constexpr(3):
                    for s in cutlass.range_constexpr(2):
                        a = (x[2 * s], y[2 * s], x[2 * s + 1], y[2 * s + 1])
                        b = (z[n][2 * s], z[n][2 * s + 1])
                        mma_into(acc[m * 3 + n, None], a, b, bf16=True)
        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed()  # x is consumed: peers may fill qn
        for i in cutlass.range_constexpr(MT * 12):
            red[warp, i, lane] = acc[i // 4, i % 4]
        cute.arch.sync_threads()
        for e in range(tid, T * R, 256):
            i, ln = e // 32, e % 32
            value = Float32(0)
            for w in cutlass.range_constexpr(8):
                value += red[w, i, ln]
            value = Float32(BFloat16(value))
            tile, c = i // 4, i % 4
            t = 16 * (tile // 3) + ln // 4 + 8 * (c // 2)
            r = 8 * (tile % 3) + 2 * (ln % 4) + c % 2
            p = R * part + r
            if p < 128:
                qblk[t, r] = BFloat16(value)
            elif self.live(tok0 + t):
                if cutlass.const_expr(self.q_bf16):
                    output[tok0 + t, head, 512 + p - 128] = BFloat16(value)
                else:
                    output[tok0 + t, head, 512 + p - 128] = fp8_bits(value * qsi)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        cute.arch.cluster_wait()
        if (part < senders) & (tid < self.cluster):
            copy_s2cluster(
                qn.iterator + part * T * R, qblk.iterator, barq, tid, size=T * R * 2
            )
        wait(barq)
        cute.arch.cluster_arrive_relaxed()  # peers may exit once qblk is delivered
        b_frags = [
            ldmatrix(uk.iterator + (32 * kp + lane) * (L + 8) + 8 * warp, trans=True)
            for kp in range(4)
        ]
        for m in cutlass.range_constexpr(MT):
            out = zeros(4, Float32)
            t = 16 * m + lane % 8 + 8 * ((lane // 8) % 2)
            for ks in cutlass.range_constexpr(8):
                p = 16 * ks + 8 * (lane // 16)
                a = ldmatrix(qn.iterator + ((p // R) * T + t) * R + p % R)
                b = b_frags[ks // 2][2 * (ks % 2) : 2 * (ks % 2) + 2]
                mma_into(out, a, b, bf16=True)
            for h in cutlass.range_constexpr(2):  # rows group, group + 8: 2 bytes
                row = 16 * m + group + 8 * h
                if self.live(tok0 + row):
                    col = L * part + 8 * warp + 2 * quarter
                    if cutlass.const_expr(self.q_bf16):
                        pair = at(output, tok0 + row, head, col)
                        store_bf16_pair(pair, out[2 * h], out[2 * h + 1])
                    else:
                        lo, hi = (
                            Float32(BFloat16(out[2 * h + e])) * qsi for e in range(2)
                        )
                        store_fp8_pair(at(output, tok0 + row, head, col), lo, hi)
        if cutlass.const_expr(self.dcp):
            self.publish(args, tok0, tid)
        cute.arch.cluster_wait()
        if cutlass.const_expr(self.poll):
            self.gathered(args, tid, tok0)
        if cutlass.const_expr(self.late):
            cute.arch.griddepcontrol_wait()


@asm()
def store_both(pointer, scratch, low, high):
    code = "{ .reg .b16 pair; cvt.rn.satfinite.e4m3x2.f32 pair,$3,$2; "
    code += "st.global.b16 [$0],pair; st.shared.b16 [$1],pair; }"
    return code, "l,r,f,f,~{memory}", (pointer, scratch, low, high)


class VerifyPairQuery(MlaQuery):
    """Two k5 requests. One warp per live RMS row, eight for the Q_B and
    absorb MMAs. Reuse the norm weights' shared storage for multicast so
    the sender never reloads the freshly converted FP8 query from HBM.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert (self.heads, self.batch, self.dcp, self.q_heads) == (12, 12, 8, 128)
        assert self.wide and self.dsa and self.release and self.grid == (8, 12, 1)
        assert self.tokens == 16 and self.q_bytes == 1
        assert not (
            self.qc_rows
            or self.poll
            or self.rep
            or self.nvfp4
            or self.q_bf16
            or self.ds
            or self.options["pdl"]
            or self.q_b_cp_async
        )
        self.options["min_blocks_per_mp"] = 2

    @cute.jit
    def __call__(self, *args):
        kernel = self.tiled if self.wide else self.kernel
        launch(kernel, args, self.grid, 384, **self.options)

    @cute.jit
    def publish_scratch(self, args, tok0, tid, scratch):
        """DCP: this CTA's query bytes (latent columns L*part.. as 16 B, the rope rows
        of Q_B rows R*part.. as 4 B multicast stores) -> every rank's q mailbox (FP8
        bytes are never 0xFF: no word is the sentinel)."""
        box_mc, rank = args[self.box_arg + 1 : self.box_arg + 3]
        part, head, _ = cute.arch.block_idx()
        R, L, E = self.rows, self.latent, self.q_bytes
        per: cutlass.Constexpr = 16 // E  # elements per 16 B chunk
        chunks: cutlass.Constexpr = L // per
        items: cutlass.Constexpr = chunks + R * E // 4
        pitch: cutlass.Constexpr = 576 * E
        cute.arch.sync_threads()
        # 16 rows x 10 items. Even with 384 threads, no lane loops twice.
        for i in range(tid, self.tokens * items, 256):
            t, w = i // items, i % items
            p = R * part + (4 // E) * (w - chunks)  # Q_B row of a rope word
            row = (tok0 + t) * self.q_heads + rank * self.heads + head
            if w < chunks:
                col = L * part + per * w
                if self.live(tok0 + t):
                    words = load_words(at(scratch, t, per * w), count=4, shared=True)
                    multicast_words(box_mc + Int64(row) * pitch + col * E, words)
            elif self.live(tok0 + t) & (p >= 128):
                col = 512 + p - 128
                word = load_words(
                    at(scratch, t, L + (4 // E) * (w - chunks)), count=1, shared=True
                )
                address = box_mc + Int64(row) * pitch + col * E
                multicast_words(address, word, kind="b32")

    @cute.kernel
    def tiled(self, args):
        """Stage Q_B and absorb weights, then publish the two live requests."""
        qkv, w_qa, w_qb, w_uk, q_scale_inv = (args[i] for i in (0, 1, 3, 4, 7))
        eps, output = args[9], args[10]
        tid, _, _ = cute.arch.thread_idx()
        part, head, tok0 = cute.arch.block_idx()
        tok0 *= self.tokens
        smem = cutlass.utils.SmemAllocator()
        T, R, L = self.tokens, self.rows, self.latent
        MT, senders = T // 16, (128 + R - 1) // R
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        xq = alloc(smem, BFloat16, (12, KP), 128)
        uk = alloc(smem, BFloat16, (128, L + 8), 128)  # 144 B rows for ldmatrix
        qa = alloc(smem, BFloat16, 1536)
        qb16 = alloc(smem, BFloat16, (16, 1536), 128)
        ss = alloc(smem, Float32, (8, 2))
        qbbar = smem.allocate(cutlass.Uint64, 8)
        barq = smem.allocate(cutlass.Uint64, 8)
        # After the Q_B MMAs the x rows hold the split-K partials, then our nope rows
        # and the six producers' (peers write them only after our cluster arrival).
        red = view(xq.iterator, 0, Float32, (8, T * R // 32, 32), (T * R, 32, 1))
        qblk = view(xq.iterator, 8 * T * R * 4, BFloat16, (T, R), (R, 1))
        qn = view(xq.iterator, 9 * T * R * 4, BFloat16, (senders, T, R), (T * R, R, 1))
        if tid == 0:
            cute.arch.mbarrier_init(barq, 1)
            cute.arch.mbarrier_init(qbbar, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.mbarrier_arrive_and_expect_tx(barq, senders * T * R * 2)
            cute.arch.mbarrier_arrive_and_expect_tx(qbbar, 16 * 1536 * 2)
        rows = head * 192 + part * R + group
        if warp < 8:
            for cc in cutlass.range_constexpr(6):
                prefetch_l2(at(w_qb, rows + 16, (6 * warp + cc) * 32 + 8 * quarter))
        for c in range(tid, 128 * L // 8, 384):
            p, j = c // (L // 8), c % (L // 8)
            dst = uk.iterator + p * (L + 8) + j * 8
            copy_evict(dst, at(w_uk, head, p, part * L + j * 8))
        if tid < 192:
            copy_evict(qa.iterator + tid * 8, w_qa.iterator + tid * 8)
        cute.arch.cp_async_commit_group()
        cute.arch.griddepcontrol_wait()
        for c in range(tid, 12 * 192, 384):
            t, j = c // 192, c % 192
            if self.live(tok0 + t):
                copy_g2s(xq.iterator + t * KP + j * 8, at(qkv, tok0 + t, j * 8))
        cute.arch.cp_async_commit_group()
        qsi = q_scale_inv[0]
        # The KV insert overlaps the staging of x (CTA j of the tile owns request j).
        j = head * self.cluster + part
        valid = (j < T) & self.live(tok0 + j)
        if cutlass.const_expr(self.ds):
            self.insert_ds(args, ss, tok0, j, valid, tid)
        elif cutlass.const_expr(self.nvfp4):
            self.insert_nvfp4(args, ss, tok0, j, valid, tid)
        else:
            self.insert(args, ss, tok0, j, valid, tid)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if tid == 0:
            copy_evict(
                qb16.iterator,
                w_qb.iterator + (head * 192 + part * R) * 1536,
                size=16 * 1536 * 2,
                barrier=qbbar,
            )
        cute.arch.griddepcontrol_launch_dependents()
        # Packed FP32 pairs: the same IEEE ops in the same order as the scalar form.
        # One live RMS row per warp, no work for padding. Unpack gamma
        # by chunk after the row's reduction, keeping four FMA chains.
        token = warp
        ptr = xq.iterator + token * KP
        zero = Float32(0), Float32(0)
        chains = [zero, zero]
        values = []
        for i in cutlass.range_constexpr(6):
            for word in smem_words(ptr + 256 * i + 8 * lane):
                values += list(unpack_bf16(word))
        for e in cutlass.range_constexpr(0, 48, 2):
            x_pair = values[e], values[e + 1]
            chains[e % 4 // 2] = fma2(x_pair, x_pair, chains[e % 4 // 2])
        (c0, c1), (c2, c3) = chains
        total = warp_sum((c0 + c1) + (c2 + c3))
        rr = query_norm_rsqrt(total, eps, triton=self.triton_norms)
        for i in cutlass.range_constexpr(6):
            gamma = load_bf16x8(qa.iterator + 256 * i + 8 * lane, shared=True)
            words = []
            for e in cutlass.range_constexpr(0, 8, 2):
                x_pair = values[8 * i + e], values[8 * i + e + 1]
                y_pair = mul2(mul2(x_pair, (rr, rr)), (gamma[e], gamma[e + 1]))
                words.append(bf16x2(*y_pair))
            store_shared_words(ptr + 256 * i + 8 * lane, tuple(words))
        qbr = cute.make_rmem_tensor((6, 4), Uint32)
        if warp < 8:
            for cc in cutlass.range_constexpr(6):
                frag = load_words(
                    at(w_qb, rows + 16, (6 * warp + cc) * 32 + 8 * quarter), count=4
                )
                for u in cutlass.range_constexpr(4):
                    qbr[cc, u] = frag[u]
        wait(qbbar)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.qc_rows):
            self.store_qc(args, xq.iterator, KP, tok0, T, (part, head), tid)
        # Gamma is dead across the preceding CTA barrier. 16*96 bytes
        # fit in the original 3072. Latent occupies 0..63, RoPE 64..87.
        scratch = view(qa.iterator, 0, cutlass.Uint8, (T, 96), (96, 1))
        acc = zeros((MT * 3, 4), Float32)
        if warp < 8:
            for cc in cutlass.range_constexpr(6):
                k = (6 * warp + cc) * 32 + 8 * quarter
                z = [
                    load_words(
                        qb16.iterator + (group + 8 * n) * 1536 + k, count=4, shared=True
                    )
                    for n in range(2)
                ]
                z.append((qbr[cc, 0], qbr[cc, 1], qbr[cc, 2], qbr[cc, 3]))
                for m in cutlass.range_constexpr(MT):
                    x, y = (
                        load_words(xq.iterator + r * KP + k, count=4, shared=True)
                        for r in (group, (group % 4) + 8)
                    )
                    for n in cutlass.range_constexpr(3):
                        for s in cutlass.range_constexpr(2):
                            a = (x[2 * s], y[2 * s], x[2 * s + 1], y[2 * s + 1])
                            b = (z[n][2 * s], z[n][2 * s + 1])
                            mma_into(acc[m * 3 + n, None], a, b, bf16=True)
        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed()  # x is consumed: peers may fill qn
        if warp < 8:
            for i in cutlass.range_constexpr(MT * 12):
                red[warp, i, lane] = acc[i // 4, i % 4]
        cute.arch.sync_threads()
        for e in range(tid, T * R, 384):
            i, ln = e // 32, e % 32
            value = Float32(0)
            for w in cutlass.range_constexpr(8):
                value += red[w, i, ln]
            value = Float32(BFloat16(value))
            tile, c = i // 4, i % 4
            t = 16 * (tile // 3) + ln // 4 + 8 * (c // 2)
            r = 8 * (tile % 3) + 2 * (ln % 4) + c % 2
            p = R * part + r
            if p < 128:
                qblk[t, r] = BFloat16(value)
            elif self.live(tok0 + t):
                if cutlass.const_expr(self.q_bf16):
                    output[tok0 + t, head, 512 + p - 128] = BFloat16(value)
                else:
                    byte = fp8_bits(value * qsi)
                    output[tok0 + t, head, 512 + p - 128] = byte
                    scratch[t, L + r] = byte
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        cute.arch.cluster_wait()
        if (part < senders) & (tid < self.cluster):
            copy_s2cluster(
                qn.iterator + part * T * R, qblk.iterator, barq, tid, size=T * R * 2
            )
        wait(barq)
        cute.arch.cluster_arrive_relaxed()  # peers may exit once qblk is delivered
        if warp < 8:
            b_frags = [
                ldmatrix(
                    uk.iterator + (32 * kp + lane) * (L + 8) + 8 * warp, trans=True
                )
                for kp in range(4)
            ]
            for m in cutlass.range_constexpr(MT):
                out = zeros(4, Float32)
                t = 16 * m + lane % 8 + 8 * ((lane // 8) % 2)
                for ks in cutlass.range_constexpr(8):
                    p = 16 * ks + 8 * (lane // 16)
                    a = ldmatrix(qn.iterator + ((p // R) * T + t) * R + p % R)
                    b = b_frags[ks // 2][2 * (ks % 2) : 2 * (ks % 2) + 2]
                    mma_into(out, a, b, bf16=True)
                for h in cutlass.range_constexpr(2):  # rows group, group + 8: 2 bytes
                    row = 16 * m + group + 8 * h
                    if self.live(tok0 + row):
                        col = L * part + 8 * warp + 2 * quarter
                        if cutlass.const_expr(self.q_bf16):
                            pair = at(output, tok0 + row, head, col)
                            store_bf16_pair(pair, out[2 * h], out[2 * h + 1])
                        else:
                            lo, hi = (
                                Float32(BFloat16(out[2 * h + e])) * qsi
                                for e in range(2)
                            )
                            store_both(
                                at(output, tok0 + row, head, col),
                                at(scratch, row, 8 * warp + 2 * quarter),
                                lo,
                                hi,
                            )
        if cutlass.const_expr(self.dcp):
            self.publish_scratch(args, tok0, tid, scratch)
        cute.arch.cluster_wait()
        if cutlass.const_expr(self.poll):
            self.gathered(args, tid, tok0)
        if cutlass.const_expr(self.late):
            cute.arch.griddepcontrol_wait()
