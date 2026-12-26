# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 MegaMoE-path MXFP8 shared expert with the gate_up GEMM, SiTU-and-mul
and the down projection's MXFP8 activation quantization in one kernel
(VLLM_KIMI_K3_PREFILL_SHARED_GU; k31_gu_situ_kernel: FlashInfer's CuTe DSL
block-scaled persistent GEMM, mainloop unchanged, BF16 C store replaced). Removes
the BF16 intermediate round trip and the separate SiTU and quantization kernels.

Bitwise equal to the stock module (gate_up -> situ_and_mul ->
mxfp8_e4m3_quantize -> down): the GEMM accumulates as the MXFP8 backends do, the
epilogue rounds to BF16 as the C store, then applies the stock SiTU expression
and FlashInfer's quantizer arithmetic. The gate_up weight rows are interleaved
gate / up in 32-row blocks in place at enable time; `enable` compares the fused
shared expert against the stock module on probe batches first and undoes the
interleave (keeping the stock path) on any difference.
"""

import functools

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# rows -> tactic (mma_tiler_mn, cluster_shape_mn, use_prefetch), from a 1-GPU
# sweep of the prefill row counts on the shared expert's shape.
_TACTICS = [(0, ((256, 192), (2, 1), False)), (8192, ((256, 192), (2, 2), False))]


def _tactic(m: int):
    tactic = _TACTICS[0][1]
    for lo, tac in _TACTICS:
        if m >= lo:
            tactic = tac
    return tactic


def interleave_index(n: int, device) -> torch.Tensor:
    """Row order of the interleaved weight: new row 64b + i = gate row 32b + i and
    new row 64b + 32 + i = up row 32b + i (gate rows 0..n/2, up rows after)."""
    d = n // 2
    blk = torch.arange(d // 32, device=device).view(-1, 1, 1) * 32
    half = torch.arange(2, device=device).view(1, 2, 1) * d
    i = torch.arange(32, device=device).view(1, 1, 32)
    return (blk + half + i).reshape(-1)


def _permute_swizzled_rows(
    sf_flat: torch.Tensor, n: int, kb: int, idx: torch.Tensor
) -> torch.Tensor:
    """Rows of the 128x4-swizzled scales of an [n, kb * 32] operand permuted by
    idx (new row r = old row idx[r])."""
    mt, kt = (n + 127) // 128, (kb + 3) // 4
    s = sf_flat.view(mt, kt, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(mt * 128, kt * 4)
    s2 = s.clone()
    s2[:n] = s[idx]
    return s2.view(mt, 4, 32, kt, 4).permute(0, 3, 2, 1, 4).contiguous().view(-1)


@functools.cache
def _compiled(tactic, enable_pdl: bool = True):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr
    from flashinfer.cute_dsl.utils import get_max_active_clusters

    from vllm.model_executor.layers.fused_moe import k31_gu_situ_kernel as K

    mma_tiler_mn, cluster_shape_mn, use_prefetch = tactic
    kern = K.K31GateUpSituKernel(
        32, mma_tiler_mn, cluster_shape_mn, use_prefetch, enable_pdl
    )
    mac = get_max_active_clusters(cluster_shape_mn[0] * cluster_shape_mn[1])
    sym_m, sym_k, sym_n = cute.sym_int(), cute.sym_int(), cute.sym_int()
    f8 = cutlass.Float8E4M3FN
    a_fake = cute.runtime.make_fake_compact_tensor(
        f8, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16
    )
    b_fake = cute.runtime.make_fake_compact_tensor(
        f8, (sym_n, sym_k), stride_order=(1, 0), assumed_align=16
    )
    gm = cute.AddressSpace.gmem
    q_ptr = make_ptr(cutlass.Uint8, 16, gm, 16)
    sf_ptr = make_ptr(cutlass.Uint8, 16, gm, 16)
    a_sf = make_ptr(cutlass.Float8E8M0FNU, 16, gm, 16)
    b_sf = make_ptr(cutlass.Float8E8M0FNU, 16, gm, 16)
    alpha_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float32, (1,), assumed_align=4
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        kern.k31_wrapper,
        a_fake,
        b_fake,
        q_ptr,
        sf_ptr,
        1,
        1,
        1,
        1,
        a_sf,
        b_sf,
        alpha_fake,
        mac,
        stream_fake,
        options="--opt-level 2 --enable-tvm-ffi",
    )


@functools.cache
def _alpha(device) -> torch.Tensor:
    return torch.ones(1, dtype=torch.float32, device=device)


def gate_up_situ_mxfp8(aq, asf, w_nk, w_sf):
    """Map aq [M, K] E4M3 + swizzled scales and w_nk [N, K] (gate / up interleaved
    E4M3 weight) + its swizzled scales to (E4M3 [M, N / 2], swizzled UE8M0 scales):
    mxfp8_e4m3_quantize(situ_and_mul(aq @ W^T), is_sf_swizzled_layout=True) with
    the un-interleaved weight."""
    import tvm_ffi

    m, k = aq.shape
    n = w_nk.shape[0]
    d = n // 2
    pc = (d // 32 + 3) // 4 * 4
    padded_m = (m + 127) // 128 * 128
    q = torch.empty((m, d), dtype=torch.uint8, device=aq.device)
    sf = torch.empty((padded_m * pc,), dtype=torch.uint8, device=aq.device)
    if m == 0:
        return q.view(torch.float8_e4m3fn), sf
    fn = _compiled(_tactic(m))
    with tvm_ffi.use_torch_stream():
        fn(
            aq.view(torch.float8_e4m3fn),
            w_nk.view(torch.float8_e4m3fn),
            q.data_ptr(),
            sf.data_ptr(),
            (m + 127) // 128,
            (n + 127) // 128,
            (k // 32 + 3) // 4,
            asf.data_ptr(),
            w_sf.data_ptr(),
            _alpha(aq.device),
        )
    return q.view(torch.float8_e4m3fn), sf


def _gu_weights(se):
    """(weight [N, K], swizzled scales) of the shared gate_up (the weight
    parameter may be the [K, N] column-major view of a contiguous [N, K])."""
    lin = se.gate_up_proj
    w = lin.weight
    w_nk = w.t() if w.shape[0] != lin.output_size_per_partition else w
    return w_nk, lin.weight_scale


def shared_forward(se, x: torch.Tensor, qa=None) -> torch.Tensor:
    """KimiMLP.forward of an interleaved shared expert: MXFP8 activation
    quantization -> fused gate_up + SiTU + MXFP8 -> down projection on the
    pre-quantized activation. `qa`: x's MXFP8 copy from the producer
    (K31_PF_ATTNRES: the AttnRes epilogue, bitwise the quantizer's
    output), used instead of quantizing x."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
        get_input_quant_key,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    w_nk, w_sf = _gu_weights(se)
    x2 = x.reshape(-1, x.shape[-1])
    if qa is not None:
        aq, asf = qa.data, qa.scale
    else:
        aq, asf = mxfp8_e4m3_quantize(x2, is_sf_swizzled_layout=True)
    q, sf = gate_up_situ_mxfp8(aq, asf, w_nk, w_sf)
    qa = QuantizedActivation(
        data=q,
        scale=sf,
        orig_dtype=x.dtype,
        orig_shape=torch.Size((x2.shape[0], w_nk.shape[0] // 2)),
        quant_key=get_input_quant_key(se.down_proj),
    )
    return se.down_proj.quant_method.apply(se.down_proj, qa)


def enable(se) -> bool:
    """Switch this shared expert to the fused path: an unsharded MXFP8 KimiMLP
    with SiTU (beta 4, linear beta 25 as compiled). Interleaves the gate_up weight
    rows in place, then compares the fused shared expert with the stock module's
    output (computed before interleaving) on probe batches; on any difference the
    interleave is undone and False is returned. Call outside graph capture."""
    from vllm.model_executor.layers.activation import SituAndMul
    from vllm.model_executor.layers.fusion.quant_activation import get_input_quant_key

    act = getattr(se, "act_fn", None)
    if not (
        isinstance(act, SituAndMul)
        and float(act.beta) == 4.0
        and act.linear_beta is not None
        and float(act.linear_beta) == 25.0
        and not getattr(se, "shard_sequence_parallel", False)
        and getattr(se, "gemm_rs_ar", None) is None
        and getattr(se.down_proj, "tp_size", 1) == 1
        and getattr(se.gate_up_proj, "tp_size", 1) == 1
        and get_input_quant_key(se.down_proj) is not None
        and hasattr(se.gate_up_proj, "weight_scale")
        and not hasattr(se.gate_up_proj, "_mxfp8_trtllm_output_size")
    ):
        logger.info("Kimi K3 fused shared gate_up: not eligible, stock path kept")
        return False
    w_nk, w_sf = _gu_weights(se)
    n, k = w_nk.shape
    if not (
        w_nk.is_contiguous()
        and n % 64 == 0
        and k % 128 == 0
        and w_nk.element_size() == 1
    ):
        logger.info("Kimi K3 fused shared gate_up: weight layout not supported")
        return False
    w_old = w_nk.clone()
    sf_old = w_sf.data.clone()
    try:
        g = torch.Generator(device=w_nk.device).manual_seed(31)
        xs = [
            (torch.randn(m, k, device=w_nk.device, generator=g) * s).to(torch.bfloat16)
            for m, s in ((300, 0.5), (1111, 1.0), (2048, 2.0), (8192, 1.0))
        ]
        refs = [se(x).view(torch.int16).clone() for x in xs]
        idx = interleave_index(n, w_nk.device)
        w_nk.copy_(w_old[idx])
        w_sf.data.copy_(
            _permute_swizzled_rows(sf_old.view(-1), n, k // 32, idx).view_as(w_sf.data)
        )
        ok = all(
            torch.equal(shared_forward(se, x).view(torch.int16), r)
            for x, r in zip(xs, refs)
        )
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "Kimi K3 fused shared gate_up off: probe failed (%s: %s)",
            type(e).__name__,
            str(e)[:300],
        )
        ok = False
    if not ok:
        w_nk.copy_(w_old)
        w_sf.data.copy_(sf_old)
        logger.warning(
            "Kimi K3 fused shared gate_up off: output differs from the stock module"
        )
        return False
    for m in (512, 2048, 8192, 16384):
        _compiled(_tactic(m))
    logger.info_once(
        "Kimi K3 MegaMoE layers: fused shared gate_up + SiTU + MXFP8 in use "
        "(probe bitwise equal to the stock shared expert)"
    )
    return True
