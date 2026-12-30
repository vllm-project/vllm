# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA's sparse MLA decode kernels (CuTe DSL, `sm103/attention`) for
GLM-5.4's one-bank decode steps of up to `MAX_STREAM_ROWS` rows at TP8 (8 heads) on the
`fp8_e4m3` cache, in place of TRTLLM-Gen.

They read the same inputs as the stock call: the E4M3 MQA query [T, 8, 576],
the latent cache as flat 576-byte E4M3 rows and each row's top-2048 physical
row ids (ids < 0 skipped), and write the BF16 latent output [T, 8, 512].
Up to `CLUSTER_MAX_ROWS` rows `SparseMlaDecode` runs one 16-CTA cluster per row;
above, `SparseMlaDecodeStreamed` runs fewer CTAs per row, each streaming several
64-position tiles: the most CTAs per row (`STREAM_SPLITS`) whose clusters still
fit the GPU in one wave.

Decode option `glm_loop_sparse_mla` (on by default, `config.decode_opt`).

On the `nvfp4_ds_mla` cache (the FlashMLA sparse backend) the same kernels in their
NVFP4 form (`nvfp4=True`) replace FlashMLA's sparse decode: one bank by wrapping
`_fp8_flash_mla_kernel` (its BF16 query of 8 heads or padded to 64, the 352-byte rows
dequantized in registers, its page-relative ids), two banks in `decode_banks`.

`decode_banks` runs a later-cycle layer's two banks (the top-2048 prefix ids into
the cycle-0 source layer's cache and the window ids into the layer's own cache, both
logical positions mapped through their block tables in the kernel) as one softmax
over their union, in place of two bank calls and their LSE merge (decode
option `glm_loop_fused_banks`).
"""

import math
from contextlib import contextmanager
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

HEADS, QK_DIM, V_DIM, TOPK, MAX_ROWS = 8, 576, 512, 2048, 16
NVFP4_ROW_BYTES = 352
# Seeds of the DISPATCH_* caps below (`enabled` sets them from the config; the
# prologue runs at most MAX_ROWS rows a launch).
MAX_SPARSE_ROWS = 64
MAX_PROLOGUE_ROWS = 64
# The streamed sparse kernels' default caps: in the TP8 model they win through 64
# rows and lose at 96-128 (TP8 serving at 24 / 32 requests: +0.34 / +0.38 ms per
# step vs the stock kernels), though isolated they win there too.
MAX_STREAM_ROWS = 64
# Rows each kernel is dispatched at (`config.max_rows`: "sparse_mla", "prologue",
# "fused_banks"); set by `enabled`.
DISPATCH_SPARSE_ROWS: list[int] = [MAX_SPARSE_ROWS]
DISPATCH_PROLOGUE_ROWS: list[int] = [MAX_PROLOGUE_ROWS]
DISPATCH_BANK_ROWS: list[int] = [MAX_SPARSE_ROWS]
# 16 warps per CTA up to this many rows, 8 above
WIDE_MAX_ROWS = 6
# SparseMlaDecode[Banks] (one 16-CTA cluster per row; 14 rows a wave) up to this
# many rows (one bank, two banks); above, SparseMlaDecodeStreamed[Banks] with the
# first of these CTAs per row whose clusters all fit in one wave. Measured, us/layer
# at 8K: one bank 13-14 rows 8.5 (cluster 8.6-8.7), 16-32 rows 12.1-12.4 with 4,
# 48-64 rows 20.1 with 2, 96-128 rows 35.0 with 1; two banks 13-14 rows 10.9
# (cluster 10.2), 15 rows 10.9 (cluster 16.1, two waves).
CLUSTER_MAX_ROWS = (12, 14)
STREAM_SPLITS = (8, 4, 2, 1)
# The nvfp4_ds_mla cache: FlashMLA's query, the real heads first of either many (the
# head-padded query buffer, or the bare heads that FlashMLA pads itself).
NVFP4_Q_HEADS = (HEADS, 64)
# SparseMlaDecodeStreamed[Banks](nvfp4=True): the most CTAs a row (of these) whose
# clusters all fit in one wave, the fastest at each of 31 row counts measured from 1
# to 128; us/layer (TP8 rank, GB300, 64-head BF16 query, block stride 8849 rows; ctx
# 8K-128K within 0.4 us):
#   rows                1     4     8    12    16    24    32    48    64    96   128
#   one bank FlashMLA  14.5  16.8  16.9  20.2  21.8  25.9  30.2  36.4  46.3  61.9  62.7
#            NVFP4      6.5   6.7   9.0   9.0  13.1  13.2  13.3  22.1  22.1  38.3  38.4
#   two banks FlashMLA 32.1  34.2  34.7  38.7  40.2  42.0  46.2  52.9  62.8  79.0  80.8
#            NVFP4      8.2   8.5  10.9  10.9  15.0  15.2  15.2  24.0  24.2  42.2  42.4
NVFP4_SPLITS = (16, 8, 4, 2, 1)
# their pipeline stages (4 measured fastest of 3-5 for both forms)
NVFP4_STAGES = 4
# Rows the NVFP4 forms are dispatched at (one bank, two banks); set by `enabled`.
NVFP4_MAX_ROWS = (128, 128)
DISPATCH_NVFP4_ROWS: list[int] = list(NVFP4_MAX_ROWS)
# One bank from TC_MIN_ROWS rows, the first past the NVFP4 form's two-CTA wave (76
# rows on a 152-SM GB300): the tcgen05 form (`SparseMlaDecodeTc`, K and V^T
# dequantized into TMEM), one CTA a row, within the one-bank cap
# (DISPATCH_NVFP4_ROWS[0]). Below it the NVFP4 form, at two or more CTAs a row, is as
# fast or faster. us/layer (TP8 rank, GB300, 64-head BF16 query, L2 flushed, 8 layers in
# a graph, the first of each 4 over logical ids; the dumped Top-K of a TP8 serve at
# 8K / 32K / 128K context within 0.4 us):
#   rows        32    48    64    76    77    96   128
#   NVFP4      13.5  21.3  21.5  21.4  35.9  36.0  36.1
#   tcgen05    14.7  21.3  21.8  21.9  32.8  34.1  34.3
TC_MIN_ROWS = 77
TC_SPLITS = (1,)

_kernels: list[Any] = [None]
_active: list[bool] = [False]
# Set from the engine config when the model is built (`boundary.install_moe`).
ENABLED: list[bool] = [False]


def enabled(vllm_config) -> bool:
    from .config import decode_opt, max_rows

    # Default caps (`MAX_STREAM_ROWS`): isolated, every row count through 128 beats
    # the stock TRT-LLM-Gen sparse decode (TP8 rank, 8 heads, fp8 cache, block
    # stride 5408 rows, GB300, us/layer, ctx 2K-128K: one bank 64 rows 20.1 vs
    # 24.7 - 36.4; the fused two banks 64 rows 22.4 vs 43.7 - 55.4), but in the
    # model the step loses above 64 rows.
    DISPATCH_SPARSE_ROWS[0] = max_rows(vllm_config, "sparse_mla", MAX_STREAM_ROWS)
    # The prologue runs 16-row chunks (each re-reads q_b and W_UK): it beats the
    # stock front up to 16 rows (9.7 vs 10.1 us) and loses above (32: 18.3 vs 10.8).
    DISPATCH_PROLOGUE_ROWS[0] = max_rows(vllm_config, "prologue", 16)
    DISPATCH_BANK_ROWS[0] = max_rows(vllm_config, "fused_banks", MAX_STREAM_ROWS)
    # The NVFP4 forms win at every row count through 128 (see NVFP4_SPLITS).
    DISPATCH_NVFP4_ROWS[0] = max_rows(vllm_config, "sparse_mla", NVFP4_MAX_ROWS[0])
    DISPATCH_NVFP4_ROWS[1] = max_rows(vllm_config, "fused_banks", NVFP4_MAX_ROWS[1])
    return bool(decode_opt(vllm_config, "glm_loop_sparse_mla"))


def _allow_cluster16(compiled):
    import cuda.bindings.driver as cuda

    lib = getattr(compiled, "library", None)
    if lib is None and hasattr(compiled, "to"):
        compiled.to(torch.accelerator.current_device_index())
        lib = getattr(compiled, "library", None)
    if lib is None:
        raise RuntimeError("GLM Loop sparse MLA: no module handle")
    _, n = cuda.cuLibraryGetKernelCount(lib)
    _, kernels = cuda.cuLibraryEnumerateKernels(n, lib)
    attr = cuda.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED
    for k in kernels:
        cuda.cuKernelSetAttribute(attr, 1, k, torch.accelerator.current_device_index())
    return compiled


def _rows_per_wave(compiled, kernel, splits: int) -> int:
    """Rows whose `splits`-CTA clusters of `kernel` are all resident at once."""
    import cuda.bindings.driver as cuda

    def ok(res):
        if res[0] != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"GLM Loop sparse MLA: occupancy query failed: {res[0]}")
        return res[1]

    dev = torch.accelerator.current_device_index()
    torch.accelerator.synchronize(dev)  # the device's primary context is current
    lib = compiled.library
    n = ok(cuda.cuLibraryGetKernelCount(lib))
    func = ok(cuda.cuKernelGetFunction(ok(cuda.cuLibraryEnumerateKernels(n, lib))[0]))
    if splits == 1:
        per_sm = ok(
            cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                func, kernel.threads, kernel.smem_bytes
            )
        )
        return per_sm * torch.cuda.get_device_properties(dev).multi_processor_count
    cfg = cuda.CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = splits, 1, 1
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = kernel.threads, 1, 1
    cfg.sharedMemBytes = kernel.smem_bytes
    attr = cuda.CUlaunchAttribute()
    attr.id = cuda.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    attr.value.clusterDim.x, attr.value.clusterDim.y, attr.value.clusterDim.z = (
        splits,
        1,
        1,
    )
    cfg.attrs = [attr]
    cfg.numAttrs = 1
    return ok(cuda.cuOccupancyMaxActiveClusters(func, cfg))


def _compile_set(cluster_kernel, streamed_kernel, args, cluster_max: int) -> dict:
    """{8, 16: SparseMlaDecode[Banks] by warps, "cluster": the rows it takes,
    ("s", splits): the streamed form, ("fit", splits): its rows per wave}."""
    import cutlass.cute as cute

    out: dict = {
        w: _allow_cluster16(cute.compile(cluster_kernel(w), *args)) for w in (8, 16)
    }
    out["cluster"] = cluster_max
    for s in STREAM_SPLITS:
        kernel = streamed_kernel(s)
        out["s", s] = _allow_cluster16(cute.compile(kernel, *args))
        out["fit", s] = _rows_per_wave(out["s", s], kernel, s)
    return out


def _pick(kernels: dict, rows: int):
    """The kernel of a `rows`-row step (None: no form fits it in one wave)."""
    if rows <= kernels["cluster"]:
        return kernels[16 if rows <= WIDE_MAX_ROWS else 8]
    for s in STREAM_SPLITS:
        if rows <= kernels["fit", s]:
            return kernels["s", s]
    return None


def _get_kernels():
    if _kernels[0] is None:
        from .sm103 import cutlass_supported
        from .sm103.attention.api import example_args
        from .sm103.attention.sparse_mla_decode import (
            SparseMlaDecode,
            SparseMlaDecodeStreamed,
        )

        ok, why = cutlass_supported()
        if not ok:
            raise RuntimeError(f"GLM Loop sparse MLA: {why}")
        kernels = _compile_set(
            lambda w: SparseMlaDecode(w, False, True, lse_base2=True),
            lambda s: SparseMlaDecodeStreamed(s, False, True, lse_base2=True),
            example_args()["sparse"],
            CLUSTER_MAX_ROWS[0],
        )
        _kernels[0] = kernels
        logger.info(
            "GLM Loop sparse MLA: sparse MLA decode compiled (rows a wave by CTAs a "
            "row: %s)",
            {s: kernels["fit", s] for s in STREAM_SPLITS},
        )
    return _kernels[0]


def _nvfp4_kernels(window: int = 0, logical: bool = False) -> dict:
    """{splits: SparseMlaDecodeStreamed (`window` 0; with `logical`, mapping
    logical ids through the block table) / ...Banks, NVFP4 form}."""
    key = ("nvfp4", window, logical)
    if key not in _bank_kernels:
        import cutlass.cute as cute

        from .sm103 import cutlass_supported
        from .sm103.attention.api import example_args
        from .sm103.attention.sparse_mla_decode import (
            SparseMlaDecodeStreamed,
            SparseMlaDecodeStreamedBanks,
        )

        ok, why = cutlass_supported()
        if not ok:
            raise RuntimeError(f"GLM Loop sparse MLA: {why}")
        kernels: dict = {}
        for s in NVFP4_SPLITS:
            for qh in NVFP4_Q_HEADS:
                k: Any
                if window:
                    k = SparseMlaDecodeStreamedBanks(
                        s,
                        True,
                        True,
                        window=window,
                        stages=NVFP4_STAGES,
                        nvfp4=True,
                        q_heads=qh,
                    )
                    args = _bank_example_args()
                else:
                    k = SparseMlaDecodeStreamed(
                        s, logical, True, stages=NVFP4_STAGES, nvfp4=True, q_heads=qh
                    )
                    args = example_args()["sparse"]
                kernels["s", s, qh] = _allow_cluster16(cute.compile(k, *args))
            kernels["fit", s] = _rows_per_wave(kernels["s", s, qh], k, s)
        _bank_kernels[key] = kernels
        form = "one bank, logical ids" if logical else "one bank"
        logger.info(
            "GLM Loop sparse MLA: NVFP4 sparse MLA decode compiled (%s; rows a wave "
            "by CTAs a row: %s)",
            "two banks" if window else form,
            {s: kernels["fit", s] for s in NVFP4_SPLITS},
        )
    return _bank_kernels[key]


def _pick_nvfp4(kernels: dict, rows: int, q_heads: int):
    """The kernel of a `rows`-row step on a query of `q_heads` heads (None: none
    fits it in one wave)."""
    if q_heads not in NVFP4_Q_HEADS:
        return None
    for s in NVFP4_SPLITS:
        if rows <= kernels["fit", s]:
            return kernels["s", s, q_heads]
    return None


def _tc_kernels(logical: bool = False) -> dict:
    """{("s", splits, q_heads): SparseMlaDecodeTc (`logical`: mapping logical ids
    through the block table), ("fit", splits): its rows a wave}."""
    key = ("tc", logical)
    if key not in _bank_kernels:
        import cutlass.cute as cute

        from .sm103 import cutlass_supported
        from .sm103.attention.api import example_args
        from .sm103.attention.sparse_mla_tc import SparseMlaDecodeTc

        ok, why = cutlass_supported()
        if not ok:
            raise RuntimeError(f"GLM Loop sparse MLA: {why}")
        kernels: dict = {}
        for s in TC_SPLITS:
            for qh in NVFP4_Q_HEADS:
                # 4 stages without a cluster; 3 beside the cluster's receive region
                k = SparseMlaDecodeTc(
                    s, logical, True, stages=4 if s == 1 else 3, q_heads=qh
                )
                kernels["s", s, qh] = _allow_cluster16(
                    cute.compile(k, *example_args()["sparse"])
                )
            kernels["fit", s] = _rows_per_wave(kernels["s", s, qh], k, s)
        _bank_kernels[key] = kernels
        logger.info(
            "GLM Loop sparse MLA: tcgen05 NVFP4 sparse MLA decode compiled (%s; rows "
            "a wave by CTAs a row: %s)",
            "logical ids" if logical else "page ids",
            {s: kernels["fit", s] for s in TC_SPLITS},
        )
    return _bank_kernels[key]


def _pick_tc(kernels: dict | None, rows: int, q_heads: int):
    """The tcgen05 kernel of a `rows`-row one-bank step (None: the NVFP4 form)."""
    if (
        kernels is None
        or q_heads not in NVFP4_Q_HEADS
        or not TC_MIN_ROWS <= rows <= DISPATCH_NVFP4_ROWS[0]
    ):
        return None
    for s in TC_SPLITS:
        if rows <= kernels["fit", s]:
            return kernels["s", s, q_heads]
    return None


def _is_mixed_batch_chunk(kernel_metadata: Any) -> bool:
    """Whether the call is one chunk of a long mixed-batch step: the backend
    copies each chunk's output into the query's padded heads, so it needs
    FlashMLA's head-padded output (the NVFP4 kernel returns the real heads)."""
    sched = getattr(kernel_metadata, "scheduler_metadata", None)
    chunks = getattr(kernel_metadata, "chunk_scheduler_metadata", None) or {}
    return any(sched is meta for meta in chunks.values())


def _install_nvfp4(impl: Any) -> None:
    """Wrap `impl._fp8_flash_mla_kernel` (FlashMLA's sparse decode on the
    nvfp4_ds_mla cache) with the NVFP4 kernel where it covers the call."""
    import cuda.bindings.driver as cuda
    from cutlass import Float32, Int32, Int64

    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    kernels = _nvfp4_kernels()
    _nvfp4_kernels(logical=True)
    tc = None
    if DISPATCH_NVFP4_ROWS[0] >= TC_MIN_ROWS:
        tc = _tc_kernels()
        _tc_kernels(logical=True)
    inner = impl._fp8_flash_mla_kernel
    inner_mqa = impl.forward_mqa

    def forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer):
        out = _leader_logical_nvfp4(impl, q, kv_c_and_k_pe_cache, attn_metadata)
        if out is None:
            return inner_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)
        return out, None

    def forward(
        q, kv_c_and_k_pe_cache, topk_indices, kernel_metadata, topk_length=None
    ):
        kv = kv_c_and_k_pe_cache
        rows = q.shape[0] * q.shape[1] if q.dim() == 4 else 0
        # Under context parallelism the query gathers every rank's heads (64 real
        # heads at DCP 8), not one TP rank's 8 heads padded to 64.
        if not (
            topk_length is None
            and getattr(impl, "dcp_world_size", 1) == 1
            and q.dtype == torch.bfloat16
            and q.dim() == 4
            and q.shape[3] == QK_DIM
            and q.is_contiguous()
            and 1 <= rows <= DISPATCH_NVFP4_ROWS[0]
            and _pick_nvfp4(kernels, rows, q.shape[2]) is not None
            and topk_indices.dtype == torch.int32
            and tuple(topk_indices.shape) == (q.shape[0], q.shape[1], TOPK)
            and topk_indices.is_contiguous()
            and kv.dim() == 3
            and kv.element_size() == 1
            and kv.shape[2] == NVFP4_ROW_BYTES
            and kv.stride(2) == 1
            and kv.stride(1) == NVFP4_ROW_BYTES
            and kv.stride(0) % NVFP4_ROW_BYTES == 0
            and (kv.shape[1] & (kv.shape[1] - 1)) == 0
            and not getattr(impl, "fp32_kv_scales", False)
            and not _is_mixed_batch_chunk(kernel_metadata)
        ):
            return inner(q, kv, topk_indices, kernel_metadata, topk_length)
        flat, block_rows = flat_kv_row_view(kv.view(torch.uint8), kv.shape[1])
        out = torch.empty(
            q.shape[0], q.shape[1], HEADS, V_DIM, dtype=torch.bfloat16, device=q.device
        )
        lse = torch.empty(rows, HEADS, dtype=torch.float32, device=q.device)
        z = Int64(0)
        kern = _pick_tc(tc, rows, q.shape[2]) or _pick_nvfp4(kernels, rows, q.shape[2])
        kern(
            Int64(q.data_ptr()),
            Int64(flat.data_ptr()),
            Int64(topk_indices.data_ptr()),
            Int64(out.data_ptr()),
            Int64(flat.shape[0]),
            Int32(rows),
            Float32(float(impl.softmax_scale) * math.log2(math.e)),
            Float32(1.0),
            z,
            z,
            z,
            Int32(0),
            Int32(kv.shape[1].bit_length() - 1),
            Int64(block_rows if block_rows is not None else kv.shape[1]),
            z,
            Int64(lse.data_ptr()),
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
        # FlashMLA's (out [B, S, heads, 512], lse [B, heads, S]); natural-log LSE
        return out, lse.view(q.shape[0], q.shape[1], HEADS).permute(0, 2, 1)

    impl._fp8_flash_mla_kernel = forward
    impl.forward_mqa = forward_mqa


# The index group's first layer of a decode step attends its own Top-K from the
# logical positions (the block table mapped in the kernel's id load: the same rows,
# so the same bits, as the page ids), so its Top-K is not remapped
# (`sparse_mla_index_remap_kernel`) between the indexer and the sparse kernel; the
# group's shared layers' page ids are remapped after it, beside the rest of the
# layer. Faster than remapping first at every row count (us a group beyond 25 us of
# other work a layer, GB300, TP8 rank):
#   rows                              4     8    16    32    64    96   128
#   leader + 3 shared, remap first  29.8  36.1  52.7  53.7  91.0 154.5 156.2
#                      leader       28.1  34.1  50.6  51.8  88.7 153.0 154.2
#   lone leader,       remap first   7.6   9.6  13.3  14.0  23.7  39.5  40.1
#                      leader        6.6   7.9  12.0  12.9  22.0  38.6  39.2
def _leader_logical_nvfp4(
    impl: Any, q: Any, kv_cache: torch.Tensor, md: Any
) -> torch.Tensor | None:
    """`forward_mqa`'s latent [rows, 8, 512] of a decode-only step on the index
    group's first layer, over its logical Top-K; None where the stock
    `forward_mqa` runs (it remaps the Top-K for the whole group)."""
    import cuda.bindings.driver as cuda
    from cutlass import Float32, Int32, Int64

    from vllm.v1.attention.backends.mla.flashmla_sparse import _fp8_kv_pages

    if (
        md is None
        or not isinstance(q, torch.Tensor)
        or q.dtype != torch.bfloat16
        or q.dim() != 3
        or q.shape[2] != QK_DIM
        or not q.is_contiguous()
        or getattr(impl, "need_to_return_lse_for_decode", False)
        or getattr(impl, "topk_indices_buffer", None) is None
        or getattr(impl, "fp32_kv_scales", False)
    ):
        return None
    rows = q.shape[0]
    kernels = _bank_kernels.get(("nvfp4", 0, True))
    if (
        kernels is None
        or not 1 <= rows <= DISPATCH_NVFP4_ROWS[0]
        or _pick_nvfp4(kernels, rows, q.shape[1]) is None
        or not md.num_decode_tokens == md.num_actual_tokens == rows
        or kv_cache.dim() != 3
        or kv_cache.element_size() != 1
        or kv_cache.shape[2] != NVFP4_ROW_BYTES
        or kv_cache.stride(2) != 1
        or kv_cache.stride(1) != NVFP4_ROW_BYTES
    ):
        return None
    group = group_conversion(impl, md, rows)
    bank = _bank(kv_cache, md, rows)
    if group is None or bank is None:
        return None
    ids = impl.topk_indices_buffer[:rows]
    if (
        ids.dtype != torch.int32
        or ids.shape[0] != rows
        or ids.shape[1] != TOPK
        or ids.stride(1) != 1
        or ids.stride(0) != TOPK
    ):
        return None
    flat, table, shift, block_rows, req = bank
    out = torch.empty(rows, HEADS, V_DIM, dtype=torch.bfloat16, device=q.device)
    z = Int64(0)
    main = torch.cuda.current_stream()
    kern = _pick_tc(_bank_kernels.get(("tc", True)), rows, q.shape[1])
    (kern or _pick_nvfp4(kernels, rows, q.shape[1]))(
        Int64(q.data_ptr()),
        Int64(flat.data_ptr()),
        Int64(ids.data_ptr()),
        Int64(out.data_ptr()),
        Int64(flat.shape[0]),
        Int32(rows),
        Float32(float(impl.softmax_scale) * math.log2(math.e)),
        Float32(1.0),
        Int64(req.data_ptr()),
        Int64(table.data_ptr()),
        Int64(table.stride(0)),
        Int32(table.shape[1]),
        Int32(shift),
        Int64(block_rows),
        z,  # phys_out: none
        z,  # lse: none
        cuda.CUstream(main.cuda_stream),
    )
    if group.num_layers > 1:
        # The shared layers' page ids (as `forward_mqa` converts them), after this
        # kernel on the group's stream; those layers wait on them as before.
        attended = torch.Event()
        attended.record(main)
        _, block_stride_rows = _fp8_kv_pages(kv_cache, md.block_size)
        convert_group_topk(group, ids, md, block_stride_rows, attended)
    return out


@contextmanager
def single_bank():
    """Around a one-bank `forward_mqa` whose LSE the caller drops."""
    _active[0] = True
    try:
        yield
    finally:
        _active[0] = False


def install(impl: Any) -> None:
    """Wrap `impl._forward_mqa_kernel` (once) with the sparse MLA kernel for covered
    decode calls (one bank, or one bank of a two-bank step with its LSE and
    `kv_layer`'s K scale)."""
    if getattr(impl, "_glm_loop_sparse_mla", False):
        return
    impl._glm_loop_sparse_mla = True
    if getattr(impl, "kv_cache_dtype", None) == "nvfp4_ds_mla":
        # FlashMLA's impl only; FlashInfer's (prims_ts) keeps its own kernel.
        if hasattr(impl, "_fp8_flash_mla_kernel"):
            _install_nvfp4(impl)
        return
    inner = impl._forward_mqa_kernel
    _get_kernels()

    def forward(
        q,
        kv_cache,
        topk_indices,
        seq_lens,
        *,
        layer,
        block_size,
        is_decode,
        return_lse=None,
        kv_layer=None,
    ):
        qq = q
        if isinstance(qq, tuple):
            ql_nope, q_pe = qq
            qq = ql_nope if q_pe.shape[-1] == 0 and ql_nope.is_contiguous() else None
        rows = qq.shape[0] if qq is not None else 0
        if (
            is_decode
            and qq is not None
            and qq.dtype == torch.float8_e4m3fn
            and qq.dim() == 3
            and qq.shape[1] == HEADS
            and qq.shape[2] == QK_DIM
            and qq.is_contiguous()
            and 1 <= rows <= DISPATCH_SPARSE_ROWS[0]
            and _pick(_get_kernels(), rows) is not None
            and topk_indices.dtype == torch.int32
            and topk_indices.shape[1] == TOPK
            and topk_indices.is_contiguous()
            and kv_cache.dtype in (torch.float8_e4m3fn, torch.uint8)
            and not getattr(impl, "use_prims_ts", False)
        ):
            out, lse = _decode(
                impl,
                qq,
                kv_cache,
                topk_indices,
                layer,
                block_size,
                kv_layer,
                bool(return_lse),
            )
            return out, lse
        return inner(
            q,
            kv_cache,
            topk_indices,
            seq_lens,
            layer=layer,
            block_size=block_size,
            is_decode=is_decode,
            return_lse=return_lse,
            kv_layer=kv_layer,
        )

    impl._forward_mqa_kernel = forward


def _decode(
    impl, q, kv_cache, topk_indices, layer, block_size, kv_layer=None, want_lse=False
):
    """(out, lse): lse as TRTLLM-Gen returns it (base 2 unless the impl takes it
    on base e), or None."""
    import cuda.bindings.driver as cuda
    from cutlass import Float32, Int32, Int64

    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    impl._prepare_mqa_kernel(layer, q.device)
    bmm1, bmm2 = float(impl.bmm1_scale), float(impl.bmm2_scale)
    if kv_layer is not None and kv_layer is not layer:
        k_scale = float(kv_layer._k_scale_float)
        bmm1 = impl.scale * float(layer._q_scale_float) * k_scale
        bmm2 = k_scale
    kv_rows, _ = flat_kv_row_view(kv_cache.view(torch.float8_e4m3fn), block_size)
    rows = q.shape[0]
    out = torch.empty(rows, HEADS, V_DIM, dtype=torch.bfloat16, device=q.device)
    lse = (
        torch.empty(rows, HEADS, dtype=torch.float32, device=q.device)
        if want_lse
        else None
    )
    z = Int64(0)
    kernel = _pick(_get_kernels(), rows)
    kernel(
        Int64(q.data_ptr()),
        Int64(kv_rows.data_ptr()),
        Int64(topk_indices.data_ptr()),
        Int64(out.data_ptr()),
        Int64(kv_rows.shape[0]),
        Int32(rows),
        Float32(bmm1 * math.log2(math.e)),
        Float32(bmm2),
        z,
        z,
        z,
        Int32(0),
        Int32(0),
        z,
        z,
        Int64(lse.data_ptr() if lse is not None else 0),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    if lse is not None and getattr(impl, "lse_base_on_e", False):
        lse = lse * math.log(2.0)  # the kernel writes base 2, as TRTLLM-Gen does
    return out, lse


# ---------------------------------------------------------------- MLA prologue
# q_a / kv_a RMSNorms, q_b, W_UK absorption, RoPE + FP8 query and the MLA cache
# rows in one kernel, on the layers without their own indexer (one bank).
Q_LORA, KV_LORA, ROPE, NOPE, V_HEAD = 2048, 512, 64, 192, 256
_prologues: dict = {}
_packs: dict = {}
# Later-cycle (two-bank) layers too (`glm_loop_prologue_later_cycle`).
_later: list[bool] = [False]
# q_b read as its FP8 codes and per-32 UE8M0 scales instead of a BF16 copy
# (`glm_loop_prologue_fp8w`): half the q_b bytes, bit-identical outputs.
_fp8w: list[bool] = [False]


def _get_prologue(cap: int, rope_fp32: bool, fp8w: bool = False):
    key = (cap, rope_fp32, fp8w)
    if key not in _prologues:
        import cutlass.cute as cute

        from .sm103.attention.api import example_args
        from .sm103.attention.mla_prologue import MlaPrologue, PrologueNumerics

        numerics = PrologueNumerics(
            norm_order="strided_8x256",
            norm_weight_plus_zero=True,
            kv_norm_bf16=False,  # MLA rows byte-identical to norm_rope_quant
            skip_slot0=False,  # vLLM pads with slot -1, which is never written
            index_mean_sum="sequential",
            index_rope_odd="round_x1_cos",
            index_k_bf16=True,
            index_scale="fp32_amax",
            q_rope="one_product_rounded",
        )
        kernel = MlaPrologue(
            cap, numerics, rope_fp32, rope_fp32, False, fp8_weights=fp8w
        )
        _prologues[key] = cute.compile(kernel, *example_args()["prologue"])
        logger.info(
            "GLM Loop sparse MLA: MLA prologue compiled (%d rows%s)",
            cap,
            ", FP8 q_b" if fp8w else "",
        )
    return _prologues[key]


def _dequant(linear: torch.nn.Module, k: int, device) -> torch.Tensor:
    """The linear's weight [n, k] in BF16, exactly (MXFP8 x an identity input)."""
    eye = torch.eye(k, dtype=torch.bfloat16, device=device)
    out = linear.quant_method.apply(linear, eye)
    out = out[0] if isinstance(out, tuple) else out
    return out.t().contiguous()


def _scale_ptr(t, ones: torch.Tensor) -> int:
    if (
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.dtype == torch.float32
        and t.numel() == 1
    ):
        return t.data_ptr()
    return ones.data_ptr()


def _derive_packs(q_b_proj, kv_b_proj, dev, fp8w: bool):
    """(q_b pack, W_UK pack) of the linears' current weights, or why there are
    none. The q_b pack is `pack_q_b_fp8`'s uint8 one with `fp8w` where q_b has
    that exact form, else `pack_q_b`'s BF16 one."""
    from .sm103.packing import pack_q_b, pack_q_b_fp8, pack_w_uk_t

    with torch.inference_mode():
        q_b = _dequant(q_b_proj, Q_LORA, dev)
        kv_b = _dequant(kv_b_proj, KV_LORA, dev)
    if tuple(q_b.shape) != (HEADS * (NOPE + ROPE), Q_LORA) or tuple(kv_b.shape) != (
        HEADS * (NOPE + V_HEAD),
        KV_LORA,
    ):
        return f"q_b {tuple(q_b.shape)} / kv_b {tuple(kv_b.shape)}"
    w_qb = pack_q_b_fp8(q_b) if fp8w else None
    return (w_qb if w_qb is not None else pack_q_b(q_b), pack_w_uk_t(kv_b))


class Prologue:
    def __init__(self, attn, w_qb: torch.Tensor, w_uk: torch.Tensor):
        # `w_qb`: `pack_q_b_fp8`'s uint8 pack or `pack_q_b`'s BF16 one
        self.w_qb, self.w_uk = w_qb, w_uk
        self.fp8w = w_qb.dtype == torch.uint8
        dev = w_qb.device
        self.ones = torch.ones(1, dtype=torch.float32, device=dev)
        self.q_norm = attn.q_a_layernorm.weight
        self.kv_norm = attn.kv_a_layernorm.weight
        # what a weight update rederives the packs from, and checks
        self.sources = (
            attn.q_b_proj,
            attn.kv_b_proj,
            attn.q_a_layernorm,
            attn.kv_a_layernorm,
        )
        self.norm_addresses = (self.q_norm.data_ptr(), self.kv_norm.data_ptr())
        self.q_eps = float(attn.q_a_layernorm.variance_epsilon)
        self.kv_eps = float(attn.kv_a_layernorm.variance_epsilon)
        for cap in (8, 16):
            for fp32 in (True, False):
                _get_prologue(cap, fp32, self.fp8w)

    @staticmethod
    def build(attn) -> "Prologue | None":
        def no(why):
            logger.info_once("GLM Loop MLA prologue: not used: %s", why)
            return None

        if type(attn).__name__ == "GlmLoopLaterCycleAttention" and not _later[0]:
            return None
        if (
            attn.num_local_heads != HEADS
            or attn.q_lora_rank != Q_LORA
            or attn.kv_lora_rank != KV_LORA
            or attn.qk_rope_head_dim != ROPE
            or attn.qk_nope_head_dim != NOPE
            or attn.v_head_dim != V_HEAD
        ):
            return no("needs TP8 GLM MLA shapes")
        if attn.kv_cache_dtype not in ("fp8", "fp8_e4m3"):
            return no(f"KV cache {attn.kv_cache_dtype} is not fp8_e4m3")
        if getattr(attn.rotary_emb, "is_neox_style", False):
            return no("RoPE is NeoX style")
        if attn.q_a_layernorm.weight.dtype != torch.bfloat16:
            return no("q_a norm weight is not bf16")
        dev = attn.q_a_layernorm.weight.device
        # Later-cycle layers share q_b / kv_b with their cycle-0 source.
        key = (
            attn.q_b_proj.weight.data_ptr(),
            attn.kv_b_proj.weight.data_ptr(),
            _fp8w[0],
        )
        packs = _packs.get(key)
        if packs is None:
            packs = _derive_packs(attn.q_b_proj, attn.kv_b_proj, dev, _fp8w[0])
            if isinstance(packs, str):
                return no(packs)
            if _fp8w[0] and packs[0].dtype != torch.uint8:
                logger.info_once(
                    "GLM Loop MLA prologue: q_b has no exact E4M3 x per-32 "
                    "power-of-two form; BF16 q_b"
                )
            _packs[key] = packs
        return Prologue(attn, *packs)

    def process_weights_after_loading(self) -> None:
        """After a weight update: the packs rederived from the updated q_b / kv_b
        into their storage (captured graphs read it; later-cycle layers sharing
        a pack refill it with the same values)."""
        q_b_proj, kv_b_proj, q_norm, kv_norm = self.sources
        packs = _derive_packs(q_b_proj, kv_b_proj, self.w_qb.device, self.fp8w)
        if (
            isinstance(packs, str)
            or (packs[0].shape, packs[0].dtype) != (self.w_qb.shape, self.w_qb.dtype)
            or (packs[1].shape, packs[1].dtype) != (self.w_uk.shape, self.w_uk.dtype)
        ):
            raise RuntimeError(
                "GLM Loop MLA prologue: the updated q_b / kv_b have no packs of "
                "the built form (an FP8 q_b pack needs an exact E4M3 x per-32 "
                "power-of-two q_b); captured graphs would read the old ones"
            )
        if (
            q_norm.weight.data_ptr(),
            kv_norm.weight.data_ptr(),
        ) != self.norm_addresses:
            raise RuntimeError(
                "GLM Loop MLA prologue: the q_a / kv_a norm weights moved; "
                "captured graphs would read the old storage"
            )
        self.w_qb.copy_(packs[0])
        self.w_uk.copy_(packs[1])

    @staticmethod
    def kv_rows_ok(kv_cache: torch.Tensor) -> bool:
        return (
            kv_cache.dim() == 3
            and kv_cache.shape[2] == HEADS * 0 + QK_DIM
            and kv_cache.element_size() == 1
            and kv_cache.stride(2) == 1
            and kv_cache.stride(1) == QK_DIM
            and kv_cache.stride(0) % QK_DIM == 0
        )

    def run(self, attn, qkv, positions, rope_cache, kv_cache, slot) -> torch.Tensor:
        """The FP8 MQA query [rows, 8, 576]; writes this step's MLA cache rows.
        Rows are independent, so steps above 16 rows run 16-row launches."""
        rows = qkv.shape[0]
        if rows <= MAX_ROWS:
            return self._run(attn, qkv, positions, rope_cache, kv_cache, slot)
        mqa = torch.empty(
            rows, HEADS, QK_DIM, dtype=torch.float8_e4m3fn, device=qkv.device
        )
        for i in range(0, rows, MAX_ROWS):
            self._run(
                attn,
                qkv[i : i + MAX_ROWS],
                positions[i : i + MAX_ROWS],
                rope_cache,
                kv_cache,
                slot[i : i + MAX_ROWS],
                out=mqa[i : i + MAX_ROWS],
            )
        return mqa

    def _run(
        self, attn, qkv, positions, rope_cache, kv_cache, slot, out=None
    ) -> torch.Tensor:
        import cuda.bindings.driver as cuda
        from cutlass import Float32, Int32, Int64

        rows = qkv.shape[0]
        cap = 8 if rows <= 8 else 16
        fn = _get_prologue(cap, rope_cache.dtype == torch.float32, self.fp8w)
        mqa = (
            out
            if out is not None
            else torch.empty(
                rows, HEADS, QK_DIM, dtype=torch.float8_e4m3fn, device=qkv.device
            )
        )
        pos = positions[:rows]
        if pos.dtype != torch.int64 or not pos.is_contiguous():
            pos = pos.to(torch.int64).contiguous()
        loc = slot[:rows]
        if loc.dtype != torch.int64 or not loc.is_contiguous():
            loc = loc.to(torch.int64).contiguous()
        b, st = qkv.data_ptr(), qkv.stride(0)
        ones = self.ones.data_ptr()
        q_scale = _scale_ptr(getattr(attn, "_q_scale", None), self.ones)
        k_scale = _scale_ptr(getattr(attn, "_k_scale", None), self.ones)
        I = Int64  # noqa: E741
        fn(
            I(b),
            I(st),
            I(b + Q_LORA * 2),
            I(st),
            I(b + (Q_LORA + KV_LORA) * 2),
            I(st),
            I(0),
            I(0),  # no indexer key
            I(pos.data_ptr()),
            I(loc.data_ptr()),
            I(0),
            Int32(rows),
            Int32(0),
            I(self.w_qb.data_ptr()),
            I(self.w_uk.data_ptr()),
            I(self.q_norm.data_ptr()),
            I(self.kv_norm.data_ptr()),
            Float32(self.q_eps),
            Float32(self.kv_eps),
            I(rope_cache.data_ptr()),
            I(rope_cache.stride(0)),
            I(q_scale),
            I(k_scale),
            I(0),
            I(0),
            Float32(0.0),  # index-K norm
            I(0),
            I(0),  # index rope
            I(mqa.data_ptr()),
            I(mqa.stride(0)),
            # paged rows: (slot // block) * block stride + (slot % block) * 576
            I(kv_cache.data_ptr()),
            I(kv_cache.stride(0)),
            I(QK_DIM),
            I(kv_cache.shape[1]),
            I(0),
            I(0),
            I(64),  # index-K cache: none
            I(0),
            I(0),
            Int32(0),
            I(0),
            I(0),  # qc_out: none
            cuda.CUstream(torch.cuda.current_stream().cuda_stream),
        )
        del ones
        return mqa


# ---------------------------------------------------------------- two banks
_bank_kernels: dict[Any, Any] = {}
# Whether the NVFP4 two-bank kernels of a window compiled (`prepare_banks`).
_nvfp4_banks_ok: dict[int, bool] = {}


def fused_banks_enabled(vllm_config) -> bool:
    from .config import decode_opt

    return bool(decode_opt(vllm_config, "glm_loop_fused_banks"))


def _bank_example_args() -> tuple:
    import cuda.bindings.driver as cuda
    from cutlass import Float32, Int32, Int64

    from .sm103.attention.api import example_args

    one = example_args()["sparse"]
    # bank A without phys_out (its lse kept), then bank B, then the stream
    a = one[:14] + one[15:16]
    z, f = Int64(0), Float32(1e-5)
    b = (z, z, z, f, f, z, z, z, Int32(0), Int32(6), z)
    return a + b + (cuda.CUstream(0),)


def prepare_banks(window: int, nvfp4: bool = False) -> bool:
    """Compile the two-bank kernels for `window` ids (False: not available); with
    `nvfp4`, their NVFP4 form."""
    if nvfp4:
        if window not in _nvfp4_banks_ok:  # a failure too: compiled once
            try:
                _nvfp4_banks_ok[window] = bool(_nvfp4_kernels(window))
            except Exception as e:  # noqa: BLE001
                logger.warning("GLM Loop fused banks (NVFP4): not used: %s", e)
                _nvfp4_banks_ok[window] = False
        return _nvfp4_banks_ok[window]
    if window in _bank_kernels:
        return _bank_kernels[window] is not None
    try:
        from .sm103 import cutlass_supported
        from .sm103.attention.sparse_mla_decode import (
            SparseMlaDecodeBanks,
            SparseMlaDecodeStreamedBanks,
        )

        ok, why = cutlass_supported()
        if not ok:
            raise RuntimeError(why)
        _bank_kernels[window] = _compile_set(
            lambda w: SparseMlaDecodeBanks(w, True, True, window=window),
            lambda s: SparseMlaDecodeStreamedBanks(s, True, True, window=window),
            _bank_example_args(),
            CLUSTER_MAX_ROWS[1],
        )
        logger.info("GLM Loop fused banks: two-bank sparse MLA decode compiled")
    except Exception as e:  # noqa: BLE001
        logger.warning("GLM Loop fused banks: not used: %s", e)
        _bank_kernels[window] = None
    return _bank_kernels[window] is not None


def _bank(kv_cache: torch.Tensor, md: Any, rows: int):
    """(flat cache rows, block table, block shift, rows per block, request of
    row) of one bank, or None where the kernel does not cover it."""
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    block_size = int(md.block_size)
    table, req = md.block_table, md.req_id_per_token
    if (
        block_size <= 0
        or block_size & (block_size - 1)
        or kv_cache.dtype not in (torch.float8_e4m3fn, torch.uint8)
        or kv_cache.dim() != 3
        or table is None
        or table.dtype != torch.int32
        or table.dim() != 2
        or table.stride(1) != 1
        or req is None
        or req.dtype != torch.int32
        or req.shape[0] < rows
        or not req.is_contiguous()
    ):
        return None
    flat, block_rows = flat_kv_row_view(kv_cache.view(torch.float8_e4m3fn), block_size)
    return flat, table, block_size.bit_length() - 1, block_rows, req


def decode_banks(
    impl: Any,
    layer: Any,
    q: torch.Tensor,
    prefix_cache: torch.Tensor,
    prefix_md: Any,
    prefix_ids: torch.Tensor,
    prefix_kv_layer: Any,
    window_cache: torch.Tensor,
    window_md: Any,
    window_ids: torch.Tensor,
) -> torch.Tensor | None:
    """The BF16 latent [rows, 8, 512] of one softmax over both banks (the
    LSE merge of the two `forward_sparse_bank` calls), or None if not covered.

    `prefix_ids` [rows, 2048] / `window_ids` [rows, window]: logical positions
    (-1 masked) mapped through `prefix_md` / `window_md`; the prefix bank takes
    `prefix_kv_layer`'s K scale, the window bank this layer's.

    On the nvfp4_ds_mla cache (FlashMLA's impl) `q` is its BF16 query (8 heads, or
    padded to 64) and the banks take its softmax scale."""
    import cuda.bindings.driver as cuda
    from cutlass import Float32, Int32, Int64

    rows = q.shape[0]
    window = window_ids.shape[-1]
    nvfp4 = getattr(impl, "kv_cache_dtype", None) == "nvfp4_ds_mla"
    kernels = _bank_kernels.get(("nvfp4", window, False) if nvfp4 else window)
    cap = DISPATCH_NVFP4_ROWS[1] if nvfp4 else DISPATCH_BANK_ROWS[0]

    def pick(kernels, rows):
        if nvfp4:
            return _pick_nvfp4(kernels, rows, q.shape[1])
        return _pick(kernels, rows) if q.shape[1] == HEADS else None

    if (
        kernels is None
        or getattr(impl, "use_prims_ts", False)
        or q.dim() != 3
        or not 1 <= rows <= cap
        or pick(kernels, rows) is None
        or q.dtype != (torch.bfloat16 if nvfp4 else torch.float8_e4m3fn)
        or q.shape[2] != QK_DIM
        or not q.is_contiguous()
        or prefix_ids.dtype != torch.int32
        or tuple(prefix_ids.shape) != (rows, TOPK)
        or not prefix_ids.is_contiguous()
        or window_ids.dtype != torch.int32
        or tuple(window_ids.shape) != (rows, window)
        or not window_ids.is_contiguous()
    ):
        return None
    a = _bank(prefix_cache, prefix_md, rows)
    b = _bank(window_cache, window_md, rows)
    if a is None or b is None:
        return None
    if nvfp4:
        # the NVFP4 rows carry their own scales
        bmm1_a = bmm1_b = float(impl.softmax_scale)
        bmm2_a = bmm2_b = 1.0
    else:
        impl._prepare_mqa_kernel(layer, q.device)
        bmm1_b, bmm2_b = float(impl.bmm1_scale), float(impl.bmm2_scale)
        bmm1_a, bmm2_a = bmm1_b, bmm2_b
    if not nvfp4 and prefix_kv_layer is not None and prefix_kv_layer is not layer:
        k_scale = float(prefix_kv_layer._k_scale_float)
        bmm1_a = impl.scale * float(layer._q_scale_float) * k_scale
        bmm2_a = k_scale
    out = torch.empty(rows, HEADS, V_DIM, dtype=torch.bfloat16, device=q.device)
    log2e = math.log2(math.e)

    def bank_args(bank):
        flat, table, shift, block_rows, req = bank
        return (
            Int64(req.data_ptr()),
            Int64(table.data_ptr()),
            Int64(table.stride(0)),
            Int32(table.shape[1]),
            Int32(shift),
            Int64(block_rows),
        )

    pick(kernels, rows)(
        Int64(q.data_ptr()),
        Int64(a[0].data_ptr()),
        Int64(prefix_ids.data_ptr()),
        Int64(out.data_ptr()),
        Int64(a[0].shape[0]),
        Int32(rows),
        Float32(bmm1_a * log2e),
        Float32(bmm2_a),
        *bank_args(a),
        Int64(0),  # no LSE
        Int64(b[0].data_ptr()),
        Int64(window_ids.data_ptr()),
        Int64(b[0].shape[0]),
        Float32(bmm1_b * log2e),
        Float32(bmm2_b / bmm2_a),
        *bank_args(b),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    return out


# ---------------------------------------------------------------- indexer layers
# Decode option `glm_loop_indexer_chain`: a decode step of a layer with
# its own indexer attends its Top-K straight from the logical token positions
# (the block-table lookup in the sparse kernel's index load), while the index
# group's physical ids for its shared layers are converted beside it.
_logical_kernels: list[Any] = [None]


def indexer_chain_enabled(vllm_config) -> bool:
    from .config import decode_opt

    return bool(decode_opt(vllm_config, "glm_loop_indexer_chain"))


def prepare_logical() -> None:
    """Compile the logical-id sparse kernels (the forms `_get_kernels` compiles,
    mapping the ids through the block table)."""
    if _logical_kernels[0] is not None:
        return
    from .sm103 import cutlass_supported
    from .sm103.attention.api import example_args
    from .sm103.attention.sparse_mla_decode import (
        SparseMlaDecode,
        SparseMlaDecodeStreamed,
    )

    ok, why = cutlass_supported()
    if not ok:
        raise RuntimeError(f"GLM Loop sparse MLA (logical ids): {why}")
    _logical_kernels[0] = _compile_set(
        lambda w: SparseMlaDecode(w, True, True, lse_base2=True),
        lambda s: SparseMlaDecodeStreamed(s, True, True, lse_base2=True),
        example_args()["sparse"],
        CLUSTER_MAX_ROWS[0],
    )
    logger.info("GLM Loop sparse MLA: logical-id sparse MLA decode compiled")


def logical_covered(
    impl: Any, kv_cache: torch.Tensor, ids: torch.Tensor, md: Any, rows: int
) -> bool:
    """Whether `decode_logical` covers `rows` rows of the Top-K buffer `ids`
    over `kv_cache` (where the stock step's sparse kernel is this module's)."""
    return (
        _logical_kernels[0] is not None
        and getattr(impl, "_glm_loop_sparse_mla", False)
        and not getattr(impl, "use_prims_ts", False)
        and 1 <= rows <= DISPATCH_SPARSE_ROWS[0]
        and _pick(_logical_kernels[0], rows) is not None
        and ids.dtype == torch.int32
        and ids.dim() == 2
        and ids.shape[0] >= rows
        and ids.shape[1] == TOPK
        and ids.stride(1) == 1
        and ids.stride(0) == TOPK
        and kv_cache.dim() == 3
        and kv_cache.shape[2] == QK_DIM
        and kv_cache.stride(2) == 1
        and kv_cache.stride(1) == QK_DIM
        and kv_cache.stride(0) % QK_DIM == 0
        and _bank(kv_cache, md, rows) is not None
    )


def decode_logical(
    impl: Any, layer: Any, q: torch.Tensor, kv_cache: torch.Tensor, ids, md: Any
) -> torch.Tensor | None:
    """`_decode` over logical Top-K positions `ids` [rows, 2048] (the indexer's
    buffer rows), mapped to cache rows through `md`'s block table in the
    kernel; the same cache rows, so the same output, as the physical ids
    `triton_convert_req_index_to_global_index` makes. None if not covered."""
    import cuda.bindings.driver as cuda
    from cutlass import Float32, Int32, Int64

    rows = q.shape[0]
    kernels = _logical_kernels[0]
    if (
        kernels is None
        or getattr(impl, "use_prims_ts", False)
        or not 1 <= rows <= DISPATCH_SPARSE_ROWS[0]
        or _pick(kernels, rows) is None
        or q.dtype != torch.float8_e4m3fn
        or tuple(q.shape[1:]) != (HEADS, QK_DIM)
        or not q.is_contiguous()
        or ids.dtype != torch.int32
        or ids.dim() != 2
        or ids.shape[0] < rows
        or ids.shape[1] != TOPK
        or ids.stride(1) != 1
        or ids.stride(0) != TOPK
    ):
        return None
    bank = _bank(kv_cache, md, rows)
    if bank is None:
        return None
    flat, table, shift, block_rows, req = bank
    impl._prepare_mqa_kernel(layer, q.device)
    out = torch.empty(rows, HEADS, V_DIM, dtype=torch.bfloat16, device=q.device)
    z = Int64(0)
    _pick(kernels, rows)(
        Int64(q.data_ptr()),
        Int64(flat.data_ptr()),
        Int64(ids.data_ptr()),
        Int64(out.data_ptr()),
        Int64(flat.shape[0]),
        Int32(rows),
        Float32(float(impl.bmm1_scale) * math.log2(math.e)),
        Float32(float(impl.bmm2_scale)),
        Int64(req.data_ptr()),
        Int64(table.data_ptr()),
        Int64(table.stride(0)),
        Int32(table.shape[1]),
        Int32(shift),
        Int64(block_rows),
        z,  # phys_out: none
        z,  # lse: none
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    return out


def group_conversion(impl: Any, md: Any, rows: int):
    """The index group whose layer-0 conversion `convert_group_topk` can run
    for this step (the one `SparseMLACommonImpl.forward_mqa` would run), or
    None."""
    from vllm.forward_context import in_piecewise_cudagraph
    from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroup

    group = getattr(impl, "index_group", None)
    if (
        type(group) is not SparseMLAIndexGroup
        or not group.has_indexer
        or getattr(impl, "index_group_index", None) != 0
        or getattr(impl, "dcp_world_size", 1) != 1
        or md.topk_start
        or getattr(md, "kv_gathered", False)
        or rows > group.physical_topk_indices.shape[0]
        or in_piecewise_cudagraph()
    ):
        return None
    # `forward_mqa`'s choice of the group conversion over its own.
    if getattr(impl, "group_conversion_decode_only", False) and not (
        group.num_layers > 1 and md.num_decode_tokens >= rows
    ):
        return None
    return group


def convert_group_topk(
    group: Any, topk: torch.Tensor, md: Any, block_stride_rows: int | None, after
) -> None:
    """`SparseMLAIndexGroup._convert_once` of layer 0 on the group's stream,
    once `after` (a `torch.Event` past the layer's own Top-K reader) completes, and
    without the compute stream's wait: the shared layers wait on
    `physical_topk_ready` as before (a group without them: the caller
    joins it)."""
    from vllm.v1.attention.backends.mla.sparse_utils import (
        triton_convert_req_index_to_global_index,
    )

    rows = topk.shape[0]
    side = group.side_stream
    side.wait_event(group.logical_topk_ready)
    side.wait_event(after)
    with side:
        triton_convert_req_index_to_global_index(
            md.req_id_per_token[:rows],
            md.block_table,
            topk,
            BLOCK_SIZE=md.block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=topk.shape[1],
            return_valid_counts=True,
            out=group.physical_topk_indices[:rows],
            valid_counts_out=group.valid_topk_counts[:rows],
        )
        group.physical_topk_ready.record(side)
