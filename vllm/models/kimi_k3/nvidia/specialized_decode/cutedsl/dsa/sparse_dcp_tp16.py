# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DCP16 sparse attention decode and the pushed DcpValue of one request (8 verify
rows) in one launch (sparse_dcp_tp16.cu), bitwise equal to SparseDcpDecodePx +
DcpValue: the same outputs, pushes to the other DCP ranks and mailbox re-arms.

The CUDA library is built from source at first use (common/cuda_lib.py) for each
DcpBox capacity it addresses and launched with PDL on the current stream. It is used
for DCP16, six heads and pitch 3040. The two-request q8 form batches two
one-request kernels, preserving their FP8 attention and FP32 merge order.
Its reference is two separate B1 launches. FlashInfer at 16 rows can round
differently. Prepare the paired form only after all ranks agree on the layout.
VLLM_KIMI_K3_TP16_WIDE_VERIFY=1 adds the same form for three and four requests,
or for four requests of six rows (three blocks of eight rows), and takes it with
an FP32 KDA conv cache.

K31_TP32_SPARSE_DCP=1 (default off) adds the DCP32 form (sparse_dcp_tp32.cu: 3 heads,
32 sources, merge in three 8-CTA clusters of one head), bitwise equal to
SparseDcpDecode(Px) + DcpValue at DCP 32, for the same eligible steps."""

import os

import ctypes
import math
from pathlib import Path

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform

from ..common import cuda_lib
from ..mla.dcp import UNORDERED_UNSAFE
from .attn_fi import KERNELS

logger = init_logger(__name__)

SOURCE = Path(__file__).with_suffix(".cu")
SOURCE32 = Path(__file__).with_name("sparse_dcp_tp32.cu")
B, H, DCP, QH, ROW, TOPK, PITCH, GATE_COL = 8, 6, 16, 128, 576, 2048, 3040, 2112
TP32_ON = os.environ.get("K31_TP32_SPARSE_DCP", "0") not in ("", "0")
TP16_ON = os.environ.get("K31_TP16_SPARSE_DCP", "0") not in ("", "0")
# (DCP, heads) -> source; the DCP32 form takes the projection pitch as a define.
VARIANTS = {(16, 6): SOURCE, (32, 3): SOURCE32}
_libs: dict = {}


class Params(ctypes.Structure):
    _fields_ = [  # type: ignore[assignment]
        (name, ctypes.c_void_p)
        for name in (
            "q",
            "kv",
            "rows",
            "valid",
            "proj",
            "lens",
            "out",
            "peers",
            "lse_peers",
            "box_partial",
            "box_lse",
            "w_uv",
        )
    ] + [
        ("scale_log2", ctypes.c_float),
        ("out_scale", ctypes.c_float),
        ("parity", ctypes.c_int),
        ("rank", ctypes.c_int),
    ]


def library(cap, dcp=DCP, heads=H, pitch=PITCH, *, reqs=1, q=B):
    """The library for DcpBox capacity `cap` (and DCP size / heads / projection
    pitch, 8-row blocks per launch and verify rows per request), or None (build
    failed: default path)."""
    key = cap if (dcp, heads) == (DCP, H) else (cap, dcp, heads, pitch)
    if reqs > 1:
        assert (dcp, heads, pitch) == (DCP, H, PITCH)
        key = ("reqs", reqs, cap, q)
    if key not in _libs:
        defines: tuple = (f"DCP_BOX_CAP={cap}",)
        if UNORDERED_UNSAFE:  # K31_DCP_UNORDERED_UNSAFE (mla.dcp)
            defines += ("SDCP_UNORDERED_UNSAFE=1",)
        if (dcp, heads) != (DCP, H):
            defines += (f"SDCP_PITCH={pitch}",)
        if reqs > 1:
            defines += (f"SDCP_REQS={reqs}",)
            if q != B:
                defines += (f"SDCP_Q={q}",)
        lib = cuda_lib.load(VARIANTS[dcp, heads], defines=defines)
        if lib is not None:
            lib.dsa_launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            lib.dsa_launch.restype = ctypes.c_int
            lib.dsa_setup.restype = ctypes.c_int
            if lib.dsa_setup():
                logger.warning_once("Kimi K3 TP16 sparse DCP: setup failed")
                lib = None
        _libs[key] = lib
    return _libs[key]


def make_params(box, parity, w_uv, scale_log2, k_scale, batch=B, pitch=PITCH, q=B):
    """The launch's static fields from the layer's DcpBox / DcpMailbox (q mailbox,
    partial / LSE boxes and their peers), W_UV [H, 512, 128] (strides (131072, 1,
    512)) and the scales."""
    mail = box.mailbox(batch)
    cap = box.cap
    DCP, H = box.size, box.heads  # noqa: N806 (the variant's)
    assert box.q.shape == (2, cap, QH, ROW) and box.q.element_size() == 1
    assert box.q.is_contiguous(), box.q.shape
    assert mail.partial.shape == (2, DCP, cap, H, 512), mail.partial.shape
    assert mail.partial.is_contiguous()
    assert mail.lse.shape == (2, DCP, cap, H) and mail.lse.is_contiguous()
    assert mail.peers.numel() == DCP and mail.lse_peers.numel() == DCP
    assert w_uv.shape == (H, 512, 128) and w_uv.stride() == (131072, 1, 512)
    assert w_uv.dtype == torch.bfloat16
    p = Params()
    p.q = box.q.data_ptr()
    p.peers, p.lse_peers = mail.peers.data_ptr(), mail.lse_peers.data_ptr()
    p.box_partial, p.box_lse = mail.partial.data_ptr(), mail.lse.data_ptr()
    p.w_uv = w_uv.data_ptr()
    p.scale_log2, p.out_scale = float(scale_log2), float(k_scale)
    p.parity, p.rank = int(parity), int(box.rank)
    p.keep = (box, mail, w_uv)
    assert batch in (B, 2 * B, 3 * B, 4 * B)
    p.batch = batch
    p.lib = library(cap, DCP, H, pitch, reqs=batch // B, q=q)
    p.pitch, p.heads = pitch, H
    return p


def launch(p, kv, rows, valid, projected, lens, out):
    batch = p.batch
    if batch > B:
        assert kv.element_size() == 1 and kv.stride(1) == 1
        assert valid.numel() >= batch and rows.stride(0) == TOPK
        assert valid.stride(0) == lens.stride(0) == 1
        assert out.dtype == projected.dtype == torch.bfloat16
        assert projected.shape[1] >= GATE_COL + H * 128
    assert kv.stride(0) * kv.element_size() == ROW and rows.shape == (batch, TOPK)
    assert rows.stride(1) == 1 and rows.dtype == torch.int32
    assert valid.dtype == torch.int32 and lens.dtype == torch.int32
    assert projected.shape[0] == batch and projected.stride(0) == p.pitch
    assert projected.stride(1) == 1 and lens.numel() >= batch // B
    assert out.shape == (batch, p.heads * 128) and out.is_contiguous()
    p.kv, p.rows, p.valid = kv.data_ptr(), rows.data_ptr(), valid.data_ptr()
    p.proj, p.lens, p.out = projected.data_ptr(), lens.data_ptr(), out.data_ptr()
    stream = ctypes.c_void_p(torch.cuda.current_stream(out.device).cuda_stream)
    rc = p.lib.dsa_launch(ctypes.byref(p), stream)
    if rc:
        raise RuntimeError(f"Kimi K3 TP16 sparse DCP: launch failed ({rc})")
    return out


# ---------------------------------------------------------------------------------------------------------------
# k31-gb300 DSACHAIN: hybrid (head-parallel) DSA core at TP32 / DCP32, 3 heads per rank. Two switches:
#   K31DSA_HYB_REP=1 (block_table, read at import): the rep slot-mapping buffer (no kernel runs until a pool asks);
#   K31DSA_HYB32=1 (read when the decode is built): every DCP32 3-head DSA layer gets a replicated FP8 latent pool
#     (HybPool, K31DSA_HYB_POOL_TOK rows of 576 B; row = the token's virtual slot = DCP row * 32 + owner rank in
#     block-major form), filled by MlaQuery (decode: every verify row on every rank, compile_core `rep`) and by the
#     prefill KV insert (all tokens, the same concat_and_cache_mla bytes as the owner's row). When the exchange merge
#     emitted this step's selected keys as pool rows (indexer_stage.hyb_ok: the merge's emit-all, DSACL), the core is
#     hyb_hcore4 at H=3: this rank's 3 heads over the 2048 pool rows of each verify row, 8 x 16-CTA clusters, one
#     DSMEM exchange, W_UV + the served gate epilogue -> the same `out` [8, 384] BF16, q read from this rank's own
#     mailbox rows (no q all-gather needed). Otherwise that step runs the fused DCP32 core.
# Numerics: same-dtype reorder of the DCP core (32-key softmax sub-blocks, FP32 split merge, one BF16 O rounding):
# 1-GPU relRMS vs FP64 0.014 at H=3 (DCP-arith emulation 0.016). Both switches off: bitwise the fused DCP32 path.
POOLS: dict = {}  # MLA cache data_ptr -> HybPool
_hyb32: dict = {}


def hyb32_on():
    return os.environ.get("K31DSA_HYB32", "0") == "1"


class HybPool:
    """One DSA layer's replicated latent pool and its slot source."""

    def __init__(self, kv, device, dcp):
        from .query_stage import hyb_pool_rows

        assert not torch.cuda.is_current_stream_capturing(), "HybPool: allocate outside graph capture"
        self.kv, self.dcp, self.device = kv, dcp, device
        self.pool = torch.zeros((hyb_pool_rows(), ROW), dtype=torch.uint8, device=device)
        # until the block table registers its rep slots: every row PAD (no insert)
        self.none = torch.full((4096,), -1, dtype=torch.int64, device=device)

    def rep_slots(self, slots):
        """The replicated slots of the tokens whose local DCP slots are `slots` (a row view of the block
        table's slot mappings): the same group's row of its rep mapping (block_table.HYB_REP)."""
        from vllm.v1.worker.gpu import block_table as bt

        reg = getattr(bt, "HYB_REP", None)
        if reg is None:
            return self.none
        bt.HYB_REP_ON = True  # the block table computes the rep slots from the next step on
        base, rep = reg
        size = base.element_size()
        off = slots.data_ptr() - base.data_ptr()
        if off < 0 or off >= base.numel() * size:
            return self.none
        g = off // (base.stride(0) * size)
        col = (off - g * base.stride(0) * size) // size
        return rep[g, col:]


def zero_pools():
    """Bench (vllm bench forward): the cases zero their KV blocks; the pools follow."""
    for p in POOLS.values():
        p.pool.zero_()


def hyb32_kernel():
    """hyb_hcore4 at H=3 for the TP32 projection rows (pitch 2656, gate at 2112) and the q mailbox row stride."""
    if "fn" not in _hyb32:
        import sys

        for k, v in (("HC3_WREG", "1"), ("HC5_SUB", "1"), ("HC5_GATE", "1"), ("HC6_TRIG", "post"),
                     ("HC7_QPOST", "1")):
            os.environ.setdefault(k, v)
        os.environ["HC5_QRS"] = str(QH * ROW)
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        import hyb_hcore4  # noqa: PLC0415

        hyb_hcore4.PITCH, hyb_hcore4.GATE_COL, hyb_hcore4.QRS = 2656, GATE_COL, QH * ROW
        hyb_hcore4.GATE[0] = True
        _hyb32["fn"] = hyb_hcore4.compiled(3, B, 2, False)
    return _hyb32["fn"]


def _install_prefill_insert():
    """Hybrid: every KV insert outside the 8-row decode (prefill, mixed steps) into an MLA cache that has a
    replicated pool also writes the pool at the tokens' virtual slots: the same concat_and_cache_mla, so the
    pool's bytes equal the owner rank's cache row bit for bit. No pool: unchanged."""
    from vllm.v1.attention.backend import MLAAttentionImpl

    base = MLAAttentionImpl.do_kv_cache_update
    if getattr(base, "_k31_hyb", False):
        return

    def do_kv_cache_update(self, kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale,
                           skip_scale=False):
        base(self, kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale, skip_scale)
        hp = POOLS.get(kv_cache.data_ptr()) if POOLS and kv_cache.numel() else None
        if hp is None:
            return
        rep = hp.rep_slots(slot_mapping)
        n = slot_mapping.numel()
        if rep is hp.none or rep.numel() < n:
            logger.warning_once("Kimi K3 hybrid DSA: prefill insert without rep slots (pool not filled)")
            return
        from vllm import _custom_ops as ops

        vbs = kv_cache.shape[1] * hp.dcp
        pool = hp.pool[: (hp.pool.shape[0] // vbs) * vbs].view(-1, vbs, ROW).view(kv_cache.dtype)
        ops.concat_and_cache_mla(kv_c_normed, k_pe.squeeze(1), pool, rep[:n], kv_cache_dtype=kv_cache_dtype,
                                 scale=k_scale, skip_scale=skip_scale)

    do_kv_cache_update._k31_hyb = True
    MLAAttentionImpl.do_kv_cache_update = do_kv_cache_update


if not hyb32_on():  # a resident server re-imports this module per arm: hybrid off -> no rep slot-mapping kernel
    try:
        from vllm.v1.worker.gpu import block_table as _bt

        _bt.HYB_REP_ON = False
    except Exception:  # noqa: BLE001
        pass


def _fits(rows, proj, out):
    return (
        proj.shape == (rows, PITCH)
        and proj.stride() == (PITCH, 1)
        and out.shape == (rows, H * 128)
        and out.is_contiguous()
        and proj.dtype == out.dtype == torch.bfloat16
    )


def _pair_params(runtime, layers, caches_of):
    """{rows: launch parameters} per layer. All 24 DSA layers share one BF16
    exchange. Never choose a subset."""
    from .... import nvfp4_view
    from .query_stage import gate_columns

    box = runtime.dsa_dcp_box
    cache = runtime.cache_config
    wide = envs.VLLM_KIMI_K3_TP16_WIDE_VERIFY
    q = runtime.q
    batches = (2 * B, 3 * B, 4 * B) if wide else (2 * B,)
    steps = (B, *batches)
    if wide and q == 6:  # four requests: three blocks of eight rows
        batches, steps = (3 * B,), (6, 12, 18, 24)
    if not (
        TP16_ON
        and not hyb32_on()
        and runtime.batches == steps
        and len(layers) == 24
        and current_platform.is_device_capability((10, 3), runtime.device.index)
        and not nvfp4_view.enabled(runtime.backbone.config)
        and cache.cache_dtype == "fp8"
        and (wide or cache.mamba_cache_dtype == "bfloat16")
        and cache.mamba_ssm_cache_dtype == "float32"
        and box is not None
        and (box.size, box.rank, box.heads, box.q_heads) == (DCP, runtime.rank, H, QH)
        and box.interleave == 1
        and box.cap == 64
        and box.q.dtype == torch.uint8
        and gate_columns(H) == (GATE_COL, GATE_COL + H * 128)
    ):
        return None
    mail = box.mailbox(batches[0])
    if not (
        all(mail is box.mailbox(b) for b in batches)
        and mail.format == "bf16"
        and mail.partial.dtype == torch.bfloat16
        and mail.lse.dtype == torch.float32
        and mail.peers.dtype == mail.lse_peers.dtype == torch.int64
        and mail.peers.is_contiguous()
        and mail.lse_peers.is_contiguous()
        and library(box.cap) is not None
        and all(library(box.cap, reqs=b // B, q=q) is not None for b in batches)
    ):
        return None
    params = []
    for i, attention in enumerate(layers):
        core = attention.core
        index = core.indexer_stage
        kv = caches_of(attention.layer.self_attn)[0]
        layer = core.layer
        scale = core.impl.scale * layer._q_scale_float * layer._k_scale_float
        if not (
            core.box is box
            and core.parity == i % 2
            and core.heads == H
            and core.fp8
            and not core.nvfp4
            and core.fi is not None
            and core.fi.fmt == "native"
            and core.fi.topk == TOPK
            and (q != B or (core.cores.get((B, B)) == "sparse" and core.pushes(B, B)))
            and all(core.cores.get((b, q)) in KERNELS for b in batches)
            and not any(core.cores_ab.get((b, q)) for b in batches)
            and all(core.pitches.get(b) == PITCH for b in batches)
            and index.fp4
            and 0 < index.local_topk <= TOPK
            and index.dcp_rows.stride() == (TOPK, 1)
            and index.dcp_valid.stride() == (1,)
            and index.dcp_rows.dtype == index.dcp_valid.dtype == torch.int32
            and kv.ndim == 3
            and kv.element_size() == 1
            and kv.shape[-1] == ROW
            and kv.stride(0) % ROW == 0
            and kv.stride()[1:] == (ROW, 1)
            and all(_fits(b, *attention.storage[b]) for b in batches)
            and math.isfinite(scale)
            and scale > 0
            and math.isfinite(layer._k_scale_float)
            and layer._k_scale_float > 0
        ):
            return None
        args = box, core.parity, core.query_stage.weights[4]
        scales = scale * math.log2(math.e), layer._k_scale_float
        params.append(
            {(b, q): make_params(*args, *scales, b, PITCH, q) for b in batches}
        )
    return params


def prepare_pair(runtime, caches_of):
    """Make the same decision across the TP group, even on a partial JIT failure."""
    import torch.distributed as dist

    # A node without nvcc or enough resident producer clusters must not
    # switch the rest of its peers into a different mailbox protocol.
    layers = [a for a in runtime.attention.values() if a.kind == "dsa"]
    try:
        params = _pair_params(runtime, layers, caches_of)
    except (
        AssertionError,
        AttributeError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
    ) as exc:
        logger.warning_once("Kimi K3 paired sparse DCP unavailable: %s", exc)
        params = None
    ready = torch.tensor(
        [int(params is not None)], device=runtime.device, dtype=torch.int32
    )
    dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=runtime.group)
    enabled = bool(ready.item())
    for i, a in enumerate(layers):
        a.core.tp16_pair = params[i] if enabled else None
    logger.info(
        "Kimi K3 TP16 paired sparse DCP (rows, q)=%s rank=%d layers=%d",
        sorted(params[0]) if enabled else [],
        runtime.rank,
        len(layers) if enabled else 0,
    )


def install(mod):
    """Use the prepared fused core on the supported DCP verify shapes."""
    cls = mod.PreparedDsa
    base_run_dcp = cls.run_dcp
    base_init = cls.__init__
    base_prepare = cls.prepare_cache

    def prepare_cache(self, kv):
        self.hyb_pool = None
        if not hyb32_on():
            try:
                from vllm.v1.worker.gpu import block_table as _bt

                _bt.HYB_REP_ON = False  # switched off on a resident server: no rep slot-mapping kernel
            except Exception:  # noqa: BLE001
                pass
        v = variant(self)
        if hyb32_on() and v is not None and v[:2] == (32, 3) and self.fi is not None:
            pool = POOLS.get(kv.data_ptr())
            if pool is None:
                pool = POOLS[kv.data_ptr()] = HybPool(kv, kv.device, 32)
            self.hyb_pool = pool
            from ..common.host import to_cute

            self.query_stage.hyb_rep = (to_cute(pool.pool), pool.none, 32)
            self.hyb_wuv = self.query_stage.weights[4].contiguous()  # [H][512][128] row-major (outside capture)
            hyb32_kernel()
            _install_prefill_insert()
            logger.info_once(f"Kimi K3 TP32 hybrid DSA core: pool {tuple(pool.pool.shape)} per DSA layer")
        return base_prepare(self, kv)

    def variant(self):
        """(DCP, heads, pitch) of this layer's fused form, or None."""
        box = self.box
        if box is None:
            return None
        if (box.size, self.heads) == (DCP, H) and TP16_ON:
            return DCP, H, PITCH
        if (box.size, self.heads) == (32, 3) and TP32_ON:
            pitch = getattr(self, "pitches", {}).get(B)
            return (32, 3, pitch) if pitch else None
        return None

    def eligible(self, batch, q, projected):
        box, fi = self.box, self.fi
        if box is None or fi is None or getattr(fi, "fmt", None) != "native":
            return False
        v = variant(self)
        if v is None or (batch, q) != (B, B):
            return False
        dcp, heads, pitch = v
        if box.q_heads != QH:
            return False
        if library(box.cap, dcp, heads, pitch) is None:
            return False
        if not self.pushes(batch, q) or not self.indexer_stage.local_topk:
            return False
        return (
            projected.stride(0) == pitch and mod.gate_columns(self.heads)[0] == GATE_COL
        )

    def __init__(self, *args, **kwargs):
        base_init(self, *args, **kwargs)
        self.tp16_params = None
        self.tp16_pair = None
        v = variant(self)
        if v is not None and self.fi is not None:
            library(self.box.cap, *v)  # build and set up outside graph capture

    def run_dcp(self, projected, out, cache, slots, index_slots, metadata, q):
        batch = projected.shape[0]
        # Plain q1 graphs can also have 16 rows. They must keep the stock core.
        pair = self.tp16_pair.get((batch, q)) if self.tp16_pair else None
        if pair is None and not eligible(self, batch, q, projected):
            return base_run_dcp(
                self, projected, out, cache, slots, index_slots, metadata, q
            )
        logger.info_once(
            "Kimi K3 sparse DCP: fused kernel in use (DCP %d)", self.box.size
        )
        # As the default run_dcp (FlashInfer native sparse path, merged indexer
        # rows), with the sparse decode + DcpValue pair replaced by the fused kernel.
        reqs, box, p = batch // q, self.box, self.parity
        _, lengths, _ = mod.pad_requests(reqs, metadata.block_table, metadata.seq_lens)
        _, index, _ = self.kernels[batch, q]
        stage = self.query_stage
        publish = mod.publish_args(box, p)
        hp = getattr(self, "hyb_pool", None)
        if hp is not None:
            stage.hyb_rep = (stage.hyb_rep[0], hp.rep_slots(slots), 32)
        if (batch, q) in self.after_front:  # IndexFront, then the fork
            self.run_index(index, projected, index_slots, q)
            join = self.run_query(projected, cache, slots, q, publish)
        else:
            join = self.run_query(projected, cache, slots, q, publish)
            self.run_index(index, projected, index_slots, q)
        md = metadata
        kv, stride_rows = self.fi.rows(cache, md.block_size)
        merged = self.indexer_stage.merge_rows(
            stage.q_fp8, stage.head_w, md, stride_rows, batch, q
        )
        if merged is None:
            topk = self.indexer_core(projected, batch)
            interleave = self.indexer.cp_kv_cache_interleave_size
            merged = self.fi.convert(topk, md, batch, stride_rows, interleave)
        if join is not None:
            join()
        if pair is None and self.tp16_params is None:
            layer = self.layer
            softmax = self.impl.scale * layer._q_scale_float * layer._k_scale_float
            scale_log2 = softmax * math.log2(math.e)
            self.tp16_params = make_params(
                box,
                p,
                stage.weights[4],
                scale_log2,
                layer._k_scale_float,
                batch,
                projected.stride(0),
            )
        rows, valid = merged[0], merged[1]
        hyb_ok = getattr(self.indexer_stage, "hyb_ok", False)
        self.indexer_stage.hyb_ok = False
        if hp is not None and hyb_ok:
            logger.info_once("Kimi K3 TP32 hybrid DSA core (3 heads, replicated pool) in use")
            from cutlass import Float32, Int32, Int64
            import cuda.bindings.driver as cuda

            prm, pool = self.tp16_params, hp.pool
            q8 = box.q[p, 0, box.rank * 3]  # this rank's 3 heads, row stride QH * ROW (read after the PDL wait)
            stream = cuda.CUstream(torch.cuda.current_stream(out.device).cuda_stream)
            hyb32_kernel()(Int64(q8.data_ptr()), Int64(rows.data_ptr()), Int64(valid.data_ptr()),
                           Int64(pool.data_ptr()), Int32(pool.shape[0]), Int64(self.hyb_wuv.data_ptr()),
                           Int64(out.data_ptr()), Int32(0), Int64(0), Float32(prm.scale_log2),
                           Float32(prm.out_scale / 448.0), Int64(projected.data_ptr()), stream)
            return out
        if hp is not None:
            logger.warning_once("Kimi K3 TP32 hybrid DSA: rows not from an emit-all merge -> fused DCP32 core")
        return launch(
            pair if pair is not None else self.tp16_params,
            kv,
            rows[:batch],
            valid[:batch],
            projected,
            lengths[:reqs],
            out,
        )

    cls.__init__ = __init__
    cls.run_dcp = run_dcp
    cls.prepare_cache = prepare_cache
