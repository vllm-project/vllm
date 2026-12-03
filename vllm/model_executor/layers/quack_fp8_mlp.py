# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-FP8 MLP on QuACK's MXFP8 kernels (`torch.ops.vllm.quack_fp8_mlp`).

For a block-FP8 checkpoint (128x128 weight scales, dynamic 1x128 activation
scales) running on DeepGEMM with UE8M0 scales, the MLP is five kernels:

    quant(x) -> gate_up GEMM -> SiLU-and-mul -> quant -> down_proj GEMM

`quack_fp8_mlp(x, w_gate_up, ws_gate_up, w_down, ws_down, min_tokens,
silu_custom_op)` runs it as three:

    mxfp8_quantize(x) -> gated GEMM with MXFP8-quantized output -> MXFP8 GEMM

Contract:
- Weights are not re-quantized. With UE8M0 on, vLLM has already rounded the
  128x128 weight scales to powers of two at load time, so replicating each
  block scale into MXFP8 1x32 scales gives the same dequantized weight bit
  for bit. The FP8 weight bytes are shared with the DeepGEMM path; only an
  MXFP8 scale tensor (1/32 of the weight bytes) is added per weight.
  Exception: QuACK releases without
  `quack.blockscaled.interleave_gated_scale` (quack-kernels 0.6.5) read a
  gated weight only with gate and up rows interleaved, so one interleaved
  copy of every gate_up weight is kept as well (the size of the FP8 gate_up
  weights again: 3.4 GiB for Qwen3-8B-FP8, 15.6 GiB for Qwen3-32B-FP8).
  That memory comes out of the KV cache budget.
  If a model's fused op has not run in the worker's profile run (no graph
  of the model has the MLP pattern), its derived tensors are released again
  before the KV cache is sized (`release_unused_fp8_mlp_weights`).
  The derived tensors belong to layers named `gate_up_proj` / `down_proj`
  with weights on the GPU: built by the post-load hook
  (`refresh_fp8_mlp_weights`), refreshed in place on a reload into the same
  storage, released with the layer. The op never builds them; for any other
  weight (other names, offloaded weights, fusion off at load time) it runs
  the DeepGEMM path.
- Activations use 1x32 scales instead of 1x128, and SiLU-and-mul and the
  second quantization run on the FP32 accumulator instead of a BF16-rounded
  GEMM output. Results are not bit-identical to the DeepGEMM path; the error
  against an FP32 reference is not larger.
- Small M: below `min_tokens` the op runs the five original kernels and is
  bit-identical to the unfused graph. The GEMMs and quantizations are the
  same calls. SiLU-and-mul runs in the form the pass matched: vLLM's
  `silu_and_mul` kernel if that custom op is enabled (it rounds SiLU to BF16
  before the multiply), else a Triton kernel with the same operations as the
  one Inductor generates for the native form (product in FP32, one rounding).
  The dispatch is inside the op rather than by compile range, so no compile
  range is added.
- No runtime autotuning: configs are pinned per M bucket (three gate_up and
  three down_proj kernels, M is symbolic). With the default CUDA graph
  capture sizes every bucket is reached during capture, so the kernels are
  compiled at startup; QuACK caches them on disk.
- CUDA-graph capturable: no host sync, no allocation besides temporaries.
"""

import functools
import weakref

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_GROUP = 128  # block-FP8 scale group along K
_SF_VEC = 32  # MXFP8 scale group along K

# (weight.data_ptr, weight_scale.data_ptr) ->
#     (weight, weight_scale, operand, gated)
_WEIGHTS: dict = {}


@functools.cache
def quack_fp8_mlp_available() -> bool:
    from vllm.model_executor.layers.quack_swiglu import quack_swiglu_available

    if not quack_swiglu_available():
        return False
    # The MXFP8 gated GEMM with quantized output is an SM100 / SM103 kernel,
    # whatever architectures the BF16 fusion supports.
    if not current_platform.is_device_capability_family(100):
        return False
    import importlib.util

    return importlib.util.find_spec("flashinfer") is not None


@functools.cache
def _quack_has_concat_quant_postact() -> bool:
    import quack.blockscaled as qbs

    return hasattr(qbs, "interleave_gated_scale")


@functools.cache
def _config(tile_m: int, tile_n: int, cluster_m: int, dynamic: bool):
    # Cached on purpose: QuACK keys its per-call launch cache on the identity
    # of a pinned config, so a config rebuilt per call would miss that cache
    # (a slow host path on every uncaptured call) and, once its id is reused,
    # could hit the entry of a different config.
    from quack.gemm_config import GemmConfig

    capability = current_platform.get_device_capability()
    assert capability is not None
    return GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster_m,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=dynamic,
        device_capacity=capability.major,
    )


def _bucket_configs(M: int):
    """(gate_up config, down_proj config) for M rows.

    Pinned from warm CUDA-graph sweeps on B200 with the Qwen3-8B and
    Qwen3-32B MLP shapes. tile_n=192 is avoided: it writes wrong
    quantized-output scales in quack-kernels <= 0.6.5.
    """
    if M > 512:
        return _config(256, 256, 2, True), _config(256, 256, 2, True)
    # One 256-row tile when the last 256 rows are more than half used,
    # otherwise 128-row tiles.
    if ((M + 127) // 128) % 2 == 0:
        gate_up = _config(256, 128, 2, True)
    else:
        gate_up = _config(128, 256, 1, True)
    down = _config(128, 64, 1, False) if M <= 128 else _config(256, 128, 2, True)
    return gate_up, down


def _swizzle(s: torch.Tensor) -> torch.Tensor:
    """Row-major (rows, cols) scale bytes -> QuACK blocked (rm, rk, 32, 4, 4)."""
    rows, cols = s.shape
    rm, rk = (rows + 127) // 128, (cols + 3) // 4
    pad = torch.zeros(rm * 128, rk * 4, dtype=torch.uint8, device=s.device)
    pad[:rows, :cols] = s
    return pad.reshape(rm, 4, 32, rk, 4).permute(0, 3, 2, 1, 4).contiguous()


def expand_deepgemm_weight_scale(ws: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """DeepGEMM packed UE8M0 weight scales -> row-major MXFP8 scales (n, k / 32).

    `ws` is what `deepgemm_post_process_fp8_weight_block` stores with UE8M0
    on: int32 (n, ceil(k / 128 / 4)), column-major, where byte j of element
    (r, c) is the UE8M0 exponent of row r, columns [128 * (4c + j), +128).
    Each exponent is replicated to the four 32-column groups it covers.
    """
    groups = k // _GROUP
    per_row = (
        ws.t()
        .contiguous()
        .view(torch.uint8)
        .view(-1, n, 4)
        .permute(1, 0, 2)
        .reshape(n, -1)[:, :groups]
    )
    return per_row.repeat_interleave(_GROUP // _SF_VEC, dim=1)


def _weight_ok(w: torch.Tensor, ws: torch.Tensor) -> bool:
    n, k = w.shape
    return (
        w.dtype == torch.float8_e4m3fn
        and w.is_contiguous()
        # QuACK's TMA loads need a 16-byte aligned base address.
        and w.data_ptr() % 16 == 0
        and ws.dtype == torch.int32
        and ws.dim() == 2
        and ws.shape == (n, (k // _GROUP + 3) // 4)
        and k % _GROUP == 0
        and n % _GROUP == 0
    )


def _mx_scale(w: torch.Tensor, ws: torch.Tensor, gated: bool) -> torch.Tensor:
    """Blocked MXFP8 scales of a block-FP8 weight, in the row order QuACK
    reads it (gate and up rows interleaved for a gated weight)."""
    n, k = w.shape
    scale = expand_deepgemm_weight_scale(ws, n, k)
    if gated and _quack_has_concat_quant_postact():
        from quack.blockscaled import interleave_gated_scale

        sf = interleave_gated_scale(_swizzle(scale), n, k // _SF_VEC)
        return sf.view(torch.uint8)
    if gated:
        half = n // 2
        scale = torch.stack([scale[:half], scale[half:]], 1).reshape(n, -1)
    return _swizzle(scale)


def _registered_operand(w: torch.Tensor, ws: torch.Tensor, gated: bool):
    """The QuACK operand the load hook built for this weight, or None.

    Operands are never built here: a weight the hook did not register (other
    layer names, offloaded or temporary tensors, fusion disabled at load
    time) makes the op use the DeepGEMM path."""
    hit = _WEIGHTS.get((w.data_ptr(), ws.data_ptr()))
    return hit[2] if hit is not None and hit[3] == gated else None


def _build_operand(w: torch.Tensor, ws: torch.Tensor, gated: bool):
    """Build the QuACK MXFP8 operand of a block-FP8 weight (N, K), or refresh
    the existing one in place (weights reloaded into the same storage;
    captured CUDA graphs keep reading the same buffers)."""
    # Plain views of the storage: a Parameter can reference its layer (bound
    # weight loader), and the registry must not keep layers alive.
    w, ws = w.detach(), ws.detach()
    key = (w.data_ptr(), ws.data_ptr())
    hit = _WEIGHTS.get(key)
    from quack.blockscaled import MXFP8_E4M3, BlockScaledOperand

    n, k = w.shape
    sf = _mx_scale(w, ws, gated)
    # Older QuACK reads a gated weight only with gate and up rows interleaved:
    # a full copy of the gate_up weight, kept for the life of the layer.
    copy_values = gated and not _quack_has_concat_quant_postact()
    if copy_values:
        half = n // 2
        values = torch.stack([w[:half], w[half:]], 1).reshape(n, k)
    else:
        values = w
    if hit is not None:
        op = hit[2]
        op.scale.view(torch.uint8).copy_(sf)
        if copy_values:
            op.qdata.copy_(values)
        return op
    op = BlockScaledOperand.from_parts(
        values, sf.view(torch.float8_e8m0fnu), MXFP8_E4M3
    )
    # Keep the source tensors alive so their addresses (the key) cannot be
    # reused by another weight while this entry exists.
    _WEIGHTS[key] = (w, ws, op, gated)
    return op


# Registry keys of the gate_up weights the fused op was called with: the
# graph of the model that owns them has the op.
_USED: set[tuple[int, int]] = set()
# Marks a model whose operands were released because its graph never ran the
# op; later weight reloads then do not build them again.
_UNUSED_ATTR = "_quack_fp8_mlp_unused"


def _operand_nbytes(entries) -> int:
    """Bytes the derived operands add: MXFP8 scales, and on QuACK releases
    without `interleave_gated_scale` the interleaved gate_up copies."""
    return sum(
        op.scale.nbytes
        + (op.qdata.nbytes if op.qdata.data_ptr() != w.data_ptr() else 0)
        for w, _, op, _ in entries
    )


def _drop_weight(holder: list) -> None:
    if holder[0] is not None:
        _USED.discard(holder[0])
        _WEIGHTS.pop(holder[0], None)


def _fusion_enabled() -> bool:
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    return (
        config is not None
        and config.compilation_config.pass_config.fuse_gemm_swiglu_quack
        and not envs.VLLM_BATCH_INVARIANT
        and quack_fp8_mlp_available()
    )


def prepare_fp8_mlp_weight(
    layer: torch.nn.Module, w: torch.Tensor, ws: torch.Tensor
) -> None:
    """Build, refresh or drop the derived MXFP8 scales of one block-FP8
    DeepGEMM linear; `w` and `ws` are its weight and packed UE8M0 scales in
    their final storage.

    Only layers named `gate_up_proj` / `down_proj` whose weights live on the
    GPU get an operand; the op uses the DeepGEMM path for everything else.
    The operand is built here so that its memory is counted before the
    KV-cache budget is set, refreshed in place when the same storage is
    loaded again, dropped when the layer gets new weight tensors, and
    released with the layer.
    """
    prefix = getattr(layer, "prefix", "")
    gated = prefix.endswith("gate_up_proj")
    ok = (
        (gated or prefix.endswith("down_proj"))
        and w.dim() == 2
        and w.is_cuda
        and ws.is_cuda
        # UVA-offloaded weights are CUDA views of CPU memory.
        and not getattr(w, "_vllm_is_uva_offloaded", False)
        and not getattr(ws, "_vllm_is_uva_offloaded", False)
        and _weight_ok(w, ws)
    )
    if ok and gated:
        sizes = getattr(layer, "output_partition_sizes", None)
        ok = sizes is not None and len(sizes) == 2 and sizes[0] == sizes[1]
    key = (w.data_ptr(), ws.data_ptr()) if ok else None
    holder = layer.__dict__.get("_quack_fp8_mlp_key")
    if holder is None:
        if key is None:
            return
        holder = layer.__dict__["_quack_fp8_mlp_key"] = [key]
        weakref.finalize(layer, _drop_weight, holder)
    elif holder[0] != key:
        # New weight tensors (or no longer eligible): the old operand goes.
        _drop_weight(holder)
        holder[0] = key
    if key is not None:
        _build_operand(w, ws, gated)


def _deepgemm_ue8m0_kernel(layer: torch.nn.Module):
    """The layer's DeepGEMM block-FP8 kernel if it runs with UE8M0 scales.

    The kernel hangs off the quant method (`fp8`), the scheme
    (compressed-tensors), or the layer itself once its weights were processed
    (`deep_gemm_warmup_provider`)."""
    if getattr(layer, "is_bmm", False):
        return None
    for kernel in (
        getattr(layer, "deep_gemm_warmup_provider", None),
        getattr(getattr(layer, "quant_method", None), "fp8_linear", None),
        getattr(getattr(layer, "scheme", None), "fp8_linear", None),
    ):
        if (
            getattr(kernel, "use_deep_gemm_e8m0", False)
            and getattr(kernel, "is_deep_gemm_supported", False)
            and hasattr(kernel, "get_deep_gemm_warmup_weights")
        ):
            return kernel
    return None


def refresh_fp8_mlp_weights(model: torch.nn.Module) -> None:
    """Post-load hook, called by `finalize_model_weights` after every load
    and reload path (checkpoint, layerwise, kernel-format in place,
    preprocessed weights), when each layer's weights are in their final
    storage."""
    if not _fusion_enabled() or model.__dict__.get(_UNUSED_ATTR):
        return
    before = set(_WEIGHTS)
    for layer in model.modules():
        kernel = _deepgemm_ue8m0_kernel(layer)
        if kernel is not None:
            w, ws = kernel.get_deep_gemm_warmup_weights(layer)
            prepare_fp8_mlp_weight(layer, w, ws)
    new = [v for k, v in _WEIGHTS.items() if k not in before]
    if new:
        nbytes = _operand_nbytes(new)
        logger.info(
            "QuACK FP8 MLP: built MXFP8 weight operands for %d block-FP8 linear "
            "layers (%.2f GiB%s).",
            len(new),
            nbytes / (1 << 30),
            ""
            if _quack_has_concat_quant_postact()
            else ", incl. gate_up weight copies",
        )


def release_unused_fp8_mlp_weights(model: torch.nn.Module) -> int:
    """Release the derived operands of `model` if its fused op never ran;
    returns the bytes freed.

    Called by the worker after the profile run, which compiles the model and
    runs it once, and before the KV cache is sized; the worker takes the
    freed bytes off the profiled transient peak, so the KV cache gets them
    (with a fixed `kv_cache_memory_bytes`, the size stays as given).

    The pass applies on every compile range, so if the op did not run then,
    no graph of this model has the block-FP8 MLP pattern (the pass rewrote
    nothing, or the model is not compiled) and the operands built at load
    would only take memory from the KV cache.
    """
    holders = [
        holder
        for layer in model.modules()
        if (holder := layer.__dict__.get("_quack_fp8_mlp_key")) is not None
        and holder[0] in _WEIGHTS
    ]
    if not holders or any(holder[0] in _USED for holder in holders):
        return 0
    nbytes = _operand_nbytes(_WEIGHTS[holder[0]] for holder in holders)
    for holder in holders:
        _drop_weight(holder)
        holder[0] = None
    model.__dict__[_UNUSED_ATTR] = True
    torch.accelerator.empty_cache()
    logger.warning(
        "QuACK FP8 MLP: fuse_gemm_swiglu_quack is on, but no MLP of this model "
        "was rewritten (its compiled graph does not have the block-FP8 MLP "
        "pattern). Released the MXFP8 weight operands of %d linear layers "
        "(%.2f GiB) built at load; the model runs the DeepGEMM path.",
        len(holders),
        nbytes / (1 << 30),
    )
    return nbytes


def release_freed_fp8_mlp_weights(model: torch.nn.Module) -> None:
    """Drop the derived scales of layers whose weights were released after
    load (a draft model's unused weights): the registry references the weight
    storage and would otherwise keep it allocated."""
    for layer in model.modules():
        holder = layer.__dict__.get("_quack_fp8_mlp_key")
        if holder is None or holder[0] is None:
            continue
        kernel = _deepgemm_ue8m0_kernel(layer)
        if kernel is not None:
            w = kernel.get_deep_gemm_warmup_weights(layer)[0]
        else:
            w = getattr(layer, "weight", None)
        if w is None or w.numel() == 0 or w.data_ptr() != holder[0][0]:
            _drop_weight(holder)
            holder[0] = None


@functools.cache
def _silu_and_mul_kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def silu_and_mul(x_ptr, out_ptr, d, n, BLOCK: tl.constexpr):
        # 64-bit: the gate/up source offset passes 2**31 for large M.
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        src = (offs // d) * (2 * d) + offs % d
        gate = tl.load(x_ptr + src, mask=mask).to(tl.float32)
        up = tl.load(x_ptr + src + d, mask=mask).to(tl.float32)
        # Same operations, in the same order, as the kernel Inductor
        # generates for SiluAndMul.forward_native.
        y = gate / (libdevice.exp(-gate) + 1.0) * up
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    return silu_and_mul


def _silu_and_mul_native(x: torch.Tensor) -> torch.Tensor:
    """`silu(x[:, :d]) * x[:, d:]` with the rounding of the native form as
    Inductor compiles it: the product is formed in FP32 and rounded once.
    (`_C.silu_and_mul` rounds SiLU to the output dtype before the multiply
    and differs by one ulp in about a quarter of the elements.)"""
    import triton

    M, d = x.shape[0], x.shape[1] // 2
    out = torch.empty((M, d), dtype=x.dtype, device=x.device)
    n, block = M * d, 1024
    _silu_and_mul_kernel()[(triton.cdiv(n, block),)](x, out, d, n, BLOCK=block)
    return out


def _deepgemm_mlp(
    x: torch.Tensor,
    w_gate_up: torch.Tensor,
    ws_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    ws_down: torch.Tensor,
    silu_custom_op: bool = False,
) -> torch.Tensor:
    """The five kernels the pass replaced, in the same order, with
    SiLU-and-mul in the form the pass matched (`silu_custom_op`: vLLM's
    `silu_and_mul` kernel, else the native form as Inductor compiles it)."""
    # Registers torch.ops.vllm.fp8_gemm_nt_op.
    from vllm.model_executor.kernels.linear.scaled_mm import deep_gemm  # noqa: F401
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
    )

    M = x.shape[0]
    q, s = per_token_group_quant_fp8_packed_for_deepgemm(x, _GROUP, use_ue8m0=True)
    gate_up = torch.empty((M, w_gate_up.shape[0]), dtype=x.dtype, device=x.device)
    torch.ops.vllm.fp8_gemm_nt_op(q, s, w_gate_up, ws_gate_up, gate_up, True)
    if silu_custom_op:
        act = torch.empty((M, gate_up.shape[1] // 2), dtype=x.dtype, device=x.device)
        torch.ops._C.silu_and_mul(act, gate_up)
    else:
        act = _silu_and_mul_native(gate_up)
    q, s = per_token_group_quant_fp8_packed_for_deepgemm(act, _GROUP, use_ue8m0=True)
    out = torch.empty((M, w_down.shape[0]), dtype=x.dtype, device=x.device)
    torch.ops.vllm.fp8_gemm_nt_op(q, s, w_down, ws_down, out, True)
    return out


def _quack_fp8_mlp_impl(
    x: torch.Tensor,
    w_gate_up: torch.Tensor,
    ws_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    ws_down: torch.Tensor,
    min_tokens: int = 0,
    silu_custom_op: bool = False,
) -> torch.Tensor:
    key = (w_gate_up.data_ptr(), ws_gate_up.data_ptr())
    if key in _WEIGHTS:
        _USED.add(key)
    M = x.shape[0]
    W_gate_up = W_down = None
    if (
        max(min_tokens, 1) <= M
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        # FlashInfer's MXFP8 quantizer loads 32-byte vectors.
        and x.data_ptr() % 32 == 0
        # A graph loaded from the compile cache can outlive the dependency.
        and quack_fp8_mlp_available()
    ):
        W_gate_up = _registered_operand(w_gate_up, ws_gate_up, gated=True)
        W_down = _registered_operand(w_down, ws_down, gated=False)
    if W_gate_up is None or W_down is None:
        # M is static per CUDA graph, so this branch is resolved at capture.
        return _deepgemm_mlp(x, w_gate_up, ws_gate_up, w_down, ws_down, silu_custom_op)

    from flashinfer.quantization.fp8_quantization import mxfp8_quantize
    from quack.epilogue.library import identity_epi

    e4, e8 = torch.float8_e4m3fn, torch.float8_e8m0fnu
    n2, k = w_gate_up.shape
    inter, hidden = n2 // 2, w_down.shape[0]
    rm = (M + 127) // 128
    cfg_gate_up, cfg_down = _bucket_configs(M)

    # FlashInfer's swizzled scale layout is byte-identical to QuACK's blocked
    # scale atoms, so the scales are passed as views.
    q, sf = mxfp8_quantize(x, True)
    x_sf = sf.view(e8).view(rm, k // _GROUP, 32, 4, 4)
    act = torch.empty((M, inter), dtype=e4, device=x.device)
    act_sf = torch.empty((rm, inter // _GROUP, 32, 4, 4), dtype=e8, device=x.device)
    fmt = {"bs_format_a": "mxfp8_e4m3", "bs_format_b": "mxfp8_e4m3"}

    if _quack_has_concat_quant_postact():
        from quack.blockscaled import MXFP8_E4M3, BlockScaledOperand
        from quack.gemm_interface import gemm_act

        gemm_act(
            BlockScaledOperand.from_parts(q, x_sf, MXFP8_E4M3),
            W_gate_up.mT,
            activation="swiglu",
            postact_dtype="mxfp8_e4m3",
            postact_out=BlockScaledOperand.from_parts(act, act_sf, MXFP8_E4M3),
            concat_layout=("B",),
            tuned=False,
            config=cfg_gate_up,
        )
    else:
        from quack.epilogue.library import swiglu_quant_mod

        swiglu_quant_mod(
            q,
            W_gate_up.qdata.mT,
            out={"postact": act},
            store_d=False,
            tuned=False,
            config=cfg_gate_up,
            postact_sf=act_sf.unsqueeze(0),
            SFA=x_sf.unsqueeze(0),
            SFB=W_gate_up.scale.unsqueeze(0),
            **fmt,
        )
    out = torch.empty((M, hidden), dtype=x.dtype, device=x.device)
    identity_epi(
        act,
        W_down.qdata.mT,
        out={"D": out},
        tuned=False,
        config=cfg_down,
        SFA=act_sf.unsqueeze(0),
        SFB=W_down.scale.unsqueeze(0),
        **fmt,
    )
    return out


def _quack_fp8_mlp_fake(
    x: torch.Tensor,
    w_gate_up: torch.Tensor,
    ws_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    ws_down: torch.Tensor,
    min_tokens: int = 0,
    silu_custom_op: bool = False,
) -> torch.Tensor:
    return torch.empty((x.shape[0], w_down.shape[0]), dtype=x.dtype, device=x.device)


direct_register_custom_op(
    op_name="quack_fp8_mlp",
    op_func=_quack_fp8_mlp_impl,
    fake_impl=_quack_fp8_mlp_fake,
)
