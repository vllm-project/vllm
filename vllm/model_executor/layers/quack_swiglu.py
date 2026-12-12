# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused gate_up GEMM + SiLU-and-mul on QuACK's gated GEMM.

`quack_gemm_swiglu(x, w)` computes `silu(x @ w[:I].T) * (x @ w[I:].T)` for
an unquantized gate_up weight `w` of shape `(2 * I, K)` laid out as
`[gate; up]`, which is what `MergedColumnParallelLinear` stores.

Contract:
- Numerics: QuACK applies SiLU to the FP32 accumulator and rounds once to the
  output dtype. The unfused path rounds the GEMM output to BF16 before SiLU, so
  the two are not bit-identical. The fused result is closer to an FP32
  reference.
- Small M: QuACK's gated GEMM has no split-K, so it cannot match vLLM's
  decode GEMMs. The compile pass only uses this op on compile ranges whose
  smallest batch is `PassConfig.quack_swiglu_min_tokens` or more.
- No runtime autotuning: configs come from a fixed M-bucket table, so a new
  row count never triggers benchmarking. QuACK compiles one kernel per config
  (M is symbolic), so at most four compiles happen, all before CUDA graph
  capture.
- CUDA-graph capturable: no host sync. Besides the output, the dynamic
  scheduler allocates a one-element semaphore, which is capture-safe.
"""

import functools
import weakref

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_MIN_QUACK_VERSION = "0.6.5"


@functools.cache
def quack_swiglu_available() -> bool:
    if not current_platform.is_cuda():
        return False
    # Measured on SM100 (B200) and SM103 (B300) only.
    if not current_platform.is_device_capability_family(100):
        return False
    import importlib.metadata

    from packaging.version import InvalidVersion, Version

    # Do not import quack here: importing it initializes CUDA.
    try:
        version = importlib.metadata.version("quack-kernels")
    except importlib.metadata.PackageNotFoundError:
        return False
    # gemm_act(config=...) and concat_layout are needed.
    try:
        return Version(version) >= Version(_MIN_QUACK_VERSION)
    except InvalidVersion:
        return False


def _bucket(M: int) -> tuple[int, int, bool]:
    if M <= 128:
        return 128, 192, False
    if M <= 256:
        return 256, 192, False
    if M <= 384:
        return 128, 256, True
    return 256, 256, True


@functools.cache
def _config(tile_m: int, tile_n: int, dynamic: bool):
    # Cached so every call in a bucket passes the same GemmConfig object:
    # QuACK keys its launch cache for a pinned config on id(config), so a
    # rebuilt config could reuse a freed config's id and its plan.
    from quack.gemm_config import GemmConfig

    capability = current_platform.get_device_capability()
    assert capability is not None
    return GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        pingpong=False,
        is_dynamic_persistent=dynamic,
        cluster_m=2,
        cluster_n=1,
        device_capacity=capability.major,
    )


def _bucket_config(M: int):
    return _config(*_bucket(M))


def _shape_ok(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        x.dtype in (torch.bfloat16, torch.float16)
        and w.dtype == x.dtype
        and x.dim() == 2
        and x.is_contiguous()
        and w.is_contiguous()
        # TMA needs 16-byte aligned base addresses.
        and x.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and x.shape[1] % 16 == 0
        and w.shape[0] % 32 == 0
    )


def _quack_gemm_swiglu_impl(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    M = x.shape[0]
    out = torch.empty((M, w.shape[0] // 2), dtype=x.dtype, device=x.device)
    if M == 0:
        return out
    # Also checked here, not only when the pass is built: a graph loaded from
    # the compile cache can reach this op after QuACK has been removed.
    if not (quack_swiglu_available() and _shape_ok(x, w)):
        torch.ops._C.silu_and_mul(out, torch.nn.functional.linear(x, w))
        return out
    from quack.gemm_interface import gemm_act

    cfg = _bucket_config(M)
    # Explicit config: no autotuning. gemm_act only accepts an explicit config
    # in eager mode, which is how this custom op's body runs.
    gemm_act(
        x,
        w.t(),
        activation="swiglu",
        postact_out=out,
        store_preact=False,
        concat_layout=("B",),
        dynamic_scheduler=cfg.is_dynamic_persistent,
        tuned=False,
        config=cfg,
    )
    return out


def _quack_gemm_swiglu_fake(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], w.shape[0] // 2), dtype=x.dtype, device=x.device)


direct_register_custom_op(
    op_name="quack_gemm_swiglu",
    op_func=_quack_gemm_swiglu_impl,
    fake_impl=_quack_gemm_swiglu_fake,
)


# --------------------------------------------------------------------------
# NVFP4: gate_up GEMM + SiLU-and-mul + NVFP4 quantization of the output in one
# QuACK kernel (`torch.ops.vllm.quack_nvfp4_gemm_swiglu`).
#
# Replaces vLLM's `flashinfer_mm_fp4` (gate_up, BF16 out) followed by
# `silu_and_mul_nvfp4_quant`, and writes into the same two output buffers
# (packed FP4 values + swizzled E4M3 block scales), so down_proj consumes them
# unchanged. vLLM's swizzled block-scale layout is byte-identical to QuACK's
# blocked scale atom, so activations and outputs are passed without copies.
#
# Contract:
# - Numerics: on older QuACK (the interleaved-copy path) gate/up and the
#   SiLU-and-mul result are rounded to BF16 where the unfused path rounds, so
#   the output is byte-identical to it. QuACK's concat path (gemm_act) has no
#   such rounding: SiLU-and-mul reads the FP32 accumulator, ~1% of FP4 codes
#   differ, with the same error vs FP32. Some checkpoints are sensitive to
#   that difference (Llama-3.1-8B-Instruct-FP4: GSM8K -6 pt).
# - Weights: QuACK >= the release with `quack.blockscaled.interleave_gated_scale`
#   reads the [gate; up] weight values in place (concat_layout) and needs a
#   one-time interleaved copy of the block scales only (1/8 of the weight
#   bytes). Older QuACK falls back to a fully interleaved copy of the weight.
#   Operands are built only by the post-load hook (`finalize_model_weights`
#   -> `refresh_nvfp4_gate_up_weights`); any weight without one (offloaded,
#   temporary, QuACK unavailable at load) runs the original two ops.
# - Small M: below `PassConfig.quack_swiglu_nvfp4_min_tokens` (default 128)
#   the op runs the original flashinfer GEMM + silu_and_mul_nvfp4_quant
#   (bit-identical). The dispatch is inside the op rather than by compile
#   range: both replaced ops are opaque to Inductor, so the in-op branch
#   loses no fusion and adds no compile range (and no second Inductor
#   compile of the whole graph).
# - No runtime autotuning; at most two kernels are compiled (M < 512, M >= 512).
# --------------------------------------------------------------------------

_NVFP4_WEIGHTS: dict = {}


def quack_nvfp4_swiglu_available() -> bool:
    """QuACK path plus the FlashInfer NVFP4 GEMM op that the pass matches."""
    # NVFP4 block-scaled GEMMs are SM100/SM103 only, even where the BF16 path
    # is available on other architectures.
    if not (
        quack_swiglu_available() and current_platform.is_device_capability_family(100)
    ):
        return False
    from vllm.utils.flashinfer import has_flashinfer

    return has_flashinfer() and hasattr(torch.ops.vllm, "flashinfer_mm_fp4")


@functools.cache
def _quack_has_concat_quant_postact() -> bool:
    import quack.blockscaled as qbs

    return hasattr(qbs, "interleave_gated_scale")


@functools.cache
def _gemm_act_takes_norm_const() -> bool:
    """QuACK's gemm_act takes the nvfp4 postact's quantization constant as is
    (`postact_sfd_norm_const`); older builds take only its reciprocal."""
    import inspect

    from quack.gemm_interface import gemm_act

    return "postact_sfd_norm_const" in inspect.signature(gemm_act).parameters


def _nvfp4_config(M: int):
    return _nvfp4_bucket_config(M >= 512)


@functools.cache
def _nvfp4_bucket_config(big: bool):
    # Cached for the same reason as _config: QuACK keys a pinned config's
    # launch cache on id(config).
    from quack.gemm_config import GemmConfig

    # Pinned per M range from B300/B200 sweeps; tile_n=192 is avoided (wrong
    # quantized outputs in quack-kernels <= 0.6.5).
    capability = current_platform.get_device_capability()
    assert capability is not None
    return GemmConfig(
        tile_m=256 if big else 128,
        tile_n=256 if big else 128,
        cluster_m=2 if big else 1,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=big,
        device_capacity=capability.major,
    )


def _blocked(sf: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """VLLM swizzled block scales (Rpad, Cpad) -> QuACK (rm, rk, 32, 4, 4) view."""
    rm, rk = (rows + 127) // 128, (cols + 3) // 4
    return (
        sf.view(torch.uint8)
        # view, not reshape: QuACK writes output scales through this tensor,
        # so it must alias the buffer (fails loudly if it is not contiguous).
        .view(-1)[: rm * rk * 512]
        .view(torch.float8_e4m3fn)
        .reshape(rm, rk, 32, 4, 4)
    )


def _unswizzle(sf: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    b = _blocked(sf, rows, cols).view(torch.uint8)
    rm, rk = b.shape[:2]
    return b.permute(0, 3, 2, 1, 4).reshape(rm * 128, rk * 4)[:rows, :cols]


def _swizzle(s: torch.Tensor) -> torch.Tensor:
    rows, cols = s.shape
    rm, rk = (rows + 127) // 128, (cols + 3) // 4
    pad = torch.zeros(rm * 128, rk * 4, dtype=torch.uint8, device=s.device)
    pad[:rows, :cols] = s
    return pad.reshape(rm, 4, 32, rk, 4).permute(0, 3, 2, 1, 4).contiguous()


def _nvfp4_weight_parts(w: torch.Tensor, wsf: torch.Tensor):
    n2, kh = w.shape
    inter, sf_k = n2 // 2, kh * 2 // 16
    if _quack_has_concat_quant_postact():
        from quack.blockscaled import interleave_gated_scale

        sf = interleave_gated_scale(_blocked(wsf, n2, sf_k), n2, sf_k)
        values = w
    else:
        s = _unswizzle(wsf, n2, sf_k)
        s = torch.stack([s[:inter], s[inter:]], 1).reshape(n2, sf_k)
        sf = _swizzle(s).view(torch.float8_e4m3fn)
        values = torch.stack([w[:inter], w[inter:]], 1).reshape(n2, kh)
    return values, sf


def _registered_nvfp4_weight(w: torch.Tensor, wsf: torch.Tensor):
    """The QuACK B operand the load hook built for this weight, or None.

    Operands are never built here: a weight the hook did not register (other
    layers, offloaded or temporary tensors, fusion off or QuACK missing at
    load time) makes the op run the original two ops."""
    hit = _NVFP4_WEIGHTS.get((w.data_ptr(), wsf.data_ptr()))
    return hit[2] if hit is not None else None


def _build_nvfp4_weight(w: torch.Tensor, wsf: torch.Tensor):
    """Build the QuACK B operand (K, N) of a [gate; up] NVFP4 weight, or
    refresh the existing one in place (weights reloaded into the same storage;
    captured CUDA graphs keep reading the same buffers)."""
    # Plain views of the storage: a Parameter can reference its layer (bound
    # weight loader), and the registry must not keep layers alive.
    w, wsf = w.detach(), wsf.detach()
    key = (w.data_ptr(), wsf.data_ptr())
    hit = _NVFP4_WEIGHTS.get(key)
    values, sf = _nvfp4_weight_parts(w, wsf)
    if hit is not None:
        op = hit[2]
        op.scale.copy_(sf)
        if op.qdata.data_ptr() != w.data_ptr():
            op.qdata.copy_(values.view(torch.float4_e2m1fn_x2))
        return op
    from quack.blockscaled import NVFP4, BlockScaledOperand

    op = BlockScaledOperand.from_parts(values.view(torch.float4_e2m1fn_x2), sf, NVFP4)
    # Keep the source tensors alive so their addresses (the key) cannot be
    # reused by another weight while this entry exists.
    _NVFP4_WEIGHTS[key] = (w, wsf, op)
    return op


def _drop_nvfp4_weight(holder: list) -> None:
    if holder[0] is not None:
        _NVFP4_WEIGHTS.pop(holder[0], None)


def _nvfp4_fusion_enabled() -> bool:
    from vllm.config import get_current_vllm_config_or_none
    from vllm.config.compilation import CompilationMode

    config = get_current_vllm_config_or_none()
    if config is None:
        return False
    compilation_config = config.compilation_config
    pass_config = compilation_config.pass_config
    return (
        pass_config.fuse_gemm_swiglu_quack
        and pass_config.fuse_act_quant
        # vLLM's fusion passes only run under VLLM_COMPILE, and LoRA layers
        # never match the pattern: no operand (and no memory) otherwise.
        and compilation_config.mode == CompilationMode.VLLM_COMPILE
        and config.lora_config is None
        and not envs.VLLM_BATCH_INVARIANT
        and quack_nvfp4_swiglu_available()
    )


def prepare_nvfp4_gate_up(layer: torch.nn.Module, fusable: bool = True) -> None:
    """Build, refresh or drop the QuACK weight operand of one NVFP4 linear
    whose weights are in their final storage.

    Only `gate_up_proj` layers with equal halves and GPU-resident weights get
    an operand, and only when `fusable` (the pass can rewrite their MLP); the
    op runs the original two ops for everything else. The
    operand (the interleaved block scales, or a full interleaved copy on older
    QuACK) is built here so that its memory is counted before the KV-cache
    budget is set, refreshed in place when the same storage is loaded again,
    dropped when the layer gets new weight tensors, and released with the
    layer."""
    w, wsf = layer.weight, layer.weight_scale
    sizes = getattr(layer, "output_partition_sizes", None)
    ok = (
        fusable
        and getattr(layer, "prefix", "").endswith("gate_up_proj")
        and sizes is not None
        and len(sizes) == 2
        and sizes[0] == sizes[1]
        and sizes[0] % 32 == 0
        and w.dim() == 2
        and w.shape[0] == sum(sizes)
        and w.is_cuda
        and wsf.is_cuda
        # UVA-offloaded weights are CUDA views of CPU memory.
        and not getattr(w, "_vllm_is_uva_offloaded", False)
        and not getattr(wsf, "_vllm_is_uva_offloaded", False)
    )
    # Keyed by storage, one owner per key: no vLLM path today shares one
    # gate_up storage between two layers (that would need an owner set). The
    # prefetch offloader's static buffers are shared across layers, but they
    # are assigned after load, so this hook only sees CPU tensors for them.
    key = (w.data_ptr(), wsf.data_ptr()) if ok else None
    holder = layer.__dict__.get("_quack_nvfp4_key")
    if holder is None:
        if key is None:
            return
        holder = layer.__dict__["_quack_nvfp4_key"] = [key]
        weakref.finalize(layer, _drop_nvfp4_weight, holder)
    elif holder[0] != key:
        # New weight tensors (or no longer eligible): the old operand goes.
        _drop_nvfp4_weight(holder)
        holder[0] = key
    if key is not None:
        _build_nvfp4_weight(w, wsf)


def _cute_dsl_nvfp4_kernel(layer: torch.nn.Module):
    """The layer's FlashInfer cute-dsl NVFP4 linear kernel (the GEMM the pass
    matches), on the quant method (modelopt) or the scheme (compressed-tensors)."""
    from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
        FlashInferCuteDslNvFp4LinearKernel,
    )

    for owner in (getattr(layer, "quant_method", None), getattr(layer, "scheme", None)):
        kernel = getattr(owner, "kernel", None)
        if isinstance(kernel, FlashInferCuteDslNvFp4LinearKernel):
            return kernel
    return None


def _gated_activation(hf_text_config) -> str | None:
    """The MLP activation a model config names (Gemma: `hidden_activation`)."""
    return getattr(hf_text_config, "hidden_activation", None) or getattr(
        hf_text_config, "hidden_act", None
    )


def _model_activation() -> str | None:
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if config is None or config.model_config is None:
        return None
    return _gated_activation(config.model_config.hf_text_config)


def _unfusable_reason(
    act: str | None, gate_up: torch.nn.Module, parent: torch.nn.Module | None
) -> str | None:
    """Why the pass cannot rewrite this gate_up layer's MLP, or None.

    The pattern needs `silu_and_mul_nvfp4_quant`, which exists only for a SiLU
    MLP whose down projection takes NVFP4 input. The down projection is found
    by shape (it consumes one half of gate_up), not by name: the Transformers
    backend keeps the model's own names."""
    if act not in ("silu", "swish"):
        return f"activation {act}, not SiLU"
    half = (getattr(gate_up, "output_partition_sizes", None) or [None])[0]
    if parent is None or not any(
        m is not gate_up
        and getattr(m, "input_size_per_partition", None) == half
        and _cute_dsl_nvfp4_kernel(m) is not None
        for m in parent.children()
    ):
        return "down projection is not a cute-dsl NVFP4 linear"
    return None


def refresh_nvfp4_gate_up_weights(model: torch.nn.Module) -> None:
    """Post-load hook, called by `finalize_model_weights` after every load
    and reload path (checkpoint, layerwise, in place), when each layer's
    weights are in their final storage."""
    if not _nvfp4_fusion_enabled():
        return
    act = _model_activation()
    modules = dict(model.named_modules())
    skipped: dict[str, int] = {}
    before = set(_NVFP4_WEIGHTS)
    for name, layer in modules.items():
        if _cute_dsl_nvfp4_kernel(layer) is None:
            continue
        reason = None
        if getattr(layer, "prefix", "").endswith("gate_up_proj"):
            parent = modules.get(name.rpartition(".")[0])
            reason = _unfusable_reason(act, layer, parent)
            if reason is not None:
                skipped[reason] = skipped.get(reason, 0) + 1
        prepare_nvfp4_gate_up(layer, fusable=reason is None)
    if skipped:
        logger.info(
            "QuACK NVFP4 SwiGLU: no weight operands for %d gate_up layers "
            "(%s); the fusion pass cannot rewrite them.",
            sum(skipped.values()),
            "; ".join(skipped),
        )
    new = [v for k, v in _NVFP4_WEIGHTS.items() if k not in before]
    if new:
        # Interleaved block scales; on QuACK releases without
        # `interleave_gated_scale` also a full interleaved copy of the weight
        # (about the gate_up weight size again).
        nbytes = sum(
            op.scale.nbytes
            + (op.qdata.nbytes if op.qdata.data_ptr() != w.data_ptr() else 0)
            for w, _, op in new
        )
        logger.info(
            "QuACK NVFP4 SwiGLU: built weight operands for %d gate_up layers "
            "(%.2f GiB%s).",
            len(new),
            nbytes / (1 << 30),
            "" if _quack_has_concat_quant_postact() else ", incl. weight copies",
        )


def release_freed_nvfp4_weights(model: torch.nn.Module) -> None:
    """Drop the operands of layers whose weights were released after load (a
    draft model's unused weights): the registry references the weight storage
    and would otherwise keep it, and the derived scales, allocated."""
    for layer in model.modules():
        holder = layer.__dict__.get("_quack_nvfp4_key")
        if holder is None or holder[0] is None:
            continue
        w = getattr(layer, "weight", None)
        wsf = getattr(layer, "weight_scale", None)
        if (
            w is None
            or wsf is None
            or w.numel() == 0
            or (w.data_ptr(), wsf.data_ptr()) != holder[0]
        ):
            _drop_nvfp4_weight(holder)
            holder[0] = None


@functools.cache
def _legacy_nvfp4_mod():
    """SwiGLU + alpha + NVFP4 postact for QuACK releases without the
    gemm_act quantized-postact path (interleaved weight only).

    Rounds where the unfused path does: gate and up to BF16 (the GEMM output
    dtype) before SiLU, and the product to BF16 before it is quantized. The
    output is then byte-identical to the two replaced ops."""
    from cutlass import BFloat16, Float32
    from quack.activation import gate_fn_map
    from quack.epilogue.frontend import gemm_epilogue
    from quack.epilogue.math import F2, unpack
    from quack.epilogue.ops import Scalar, TileStore
    from quack.epilogue.quantize_out import BlockScaleFactorStore

    swiglu = gate_fn_map["swiglu"]

    def bf16(v):
        if isinstance(v, tuple):
            return F2(bf16(v[0]), bf16(v[1]))
        return v.to(BFloat16).to(Float32)

    @gemm_epilogue(
        outputs=(
            TileStore(
                "postact",
                gated=True,
                quant=BlockScaleFactorStore("postact_sf", output="postact"),
            ),
        ),
        ops={"alpha": Scalar("alpha")},
        extra_ops=(Scalar("sfd_norm_const"),),
        mode="acc_pair",
    )
    def swiglu_alpha_nvfp4(acc, alpha):
        gate, up = unpack(acc * alpha)
        return {"postact": bf16(swiglu(bf16(gate), bf16(up)))}

    return swiglu_alpha_nvfp4


def _nvfp4_two_ops(
    result: torch.Tensor,
    result_block_scale: torch.Tensor,
    x_fp4: torch.Tensor,
    x_block_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_block_scale: torch.Tensor,
    alpha: torch.Tensor,
    output_global_scale: torch.Tensor,
) -> None:
    """The two ops the pass replaced, bit-identical to the unfused graph."""
    from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

    gate_up = flashinfer_scaled_fp4_mm(
        x_fp4,
        weight,
        x_block_scale,
        weight_block_scale,
        alpha,
        torch.bfloat16,
        backend="cute-dsl",
    )
    torch.ops._C.silu_and_mul_nvfp4_quant(
        result, result_block_scale, gate_up, output_global_scale
    )


def _quack_nvfp4_gemm_swiglu_impl(
    result: torch.Tensor,
    result_block_scale: torch.Tensor,
    x_fp4: torch.Tensor,
    x_block_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_block_scale: torch.Tensor,
    alpha: torch.Tensor,
    output_global_scale: torch.Tensor,
    min_tokens: int = 0,
) -> None:
    M = x_fp4.shape[0]
    if M == 0:
        return
    inter = weight.shape[0] // 2
    # The fused kernel writes exactly `inter` columns and needs 16-byte rows;
    # the replaced quantizer also accepts a wider, zero-padded output.
    exact = inter % 32 == 0 and result.shape[-1] * 2 == inter
    W = None
    if min_tokens <= M and exact:
        W = _registered_nvfp4_weight(weight, weight_block_scale)
    if W is None:
        # Run exactly the two ops the pass replaced (bit-identical to the
        # unfused graph). Below the threshold: M is static per CUDA graph, so
        # this branch is resolved at capture; no extra compile range needed.
        # Weights without an operand (not registered at load, e.g. offloaded,
        # or QuACK unavailable when a cached graph is loaded) also land here.
        _nvfp4_two_ops(
            result,
            result_block_scale,
            x_fp4,
            x_block_scale,
            weight,
            weight_block_scale,
            alpha,
            output_global_scale,
        )
        return
    from quack.blockscaled import NVFP4, BlockScaledOperand

    k = weight.shape[1] * 2
    x_sf = _blocked(x_block_scale, M, k // 16)
    out_sf = _blocked(result_block_scale, M, inter // 16)
    cfg = _nvfp4_config(M)
    if _quack_has_concat_quant_postact():
        from quack.gemm_interface import gemm_act

        A = BlockScaledOperand.from_parts(
            x_fp4.view(torch.float4_e2m1fn_x2), x_sf, NVFP4
        )
        if _gemm_act_takes_norm_const():
            # output_global_scale is the quantization constant the kernel
            # uses: passed as is, no launch.
            scales = {"postact_sfd_norm_const": output_global_scale}
            out = BlockScaledOperand.from_parts(
                result.view(torch.float4_e2m1fn_x2), out_sf, NVFP4
            )
        else:
            # The API takes the dequant factor and gemm_act takes its
            # reciprocal again: two small launches per call.
            scales = {}
            out = BlockScaledOperand.from_parts(
                result.view(torch.float4_e2m1fn_x2),
                out_sf,
                NVFP4,
                per_tensor_scale=output_global_scale.float().reciprocal(),
            )
        gemm_act(
            A,
            W.mT,
            activation="swiglu",
            alpha=alpha,
            postact_dtype="nvfp4",
            postact_out=out,
            concat_layout=("B",),
            tuned=False,
            config=cfg,
            **scales,
        )
        return
    _legacy_nvfp4_mod()(
        x_fp4.view(torch.float4_e2m1fn_x2),
        W.qdata.mT,
        out={"postact": result.view(torch.float4_e2m1fn_x2)},
        store_d=False,
        tuned=False,
        config=cfg,
        postact_sf=out_sf.unsqueeze(0),
        sfd_norm_const=output_global_scale,
        SFA=x_sf.unsqueeze(0),
        SFB=W.scale.unsqueeze(0),
        bs_format_a="nvfp4",
        bs_format_b="nvfp4",
        alpha=alpha,
    )


def _quack_nvfp4_gemm_swiglu_fake(
    result: torch.Tensor,
    result_block_scale: torch.Tensor,
    x_fp4: torch.Tensor,
    x_block_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_block_scale: torch.Tensor,
    alpha: torch.Tensor,
    output_global_scale: torch.Tensor,
    min_tokens: int = 0,
) -> None:
    return None


direct_register_custom_op(
    op_name="quack_nvfp4_gemm_swiglu",
    op_func=_quack_nvfp4_gemm_swiglu_impl,
    mutates_args=["result", "result_block_scale"],
    fake_impl=_quack_nvfp4_gemm_swiglu_fake,
)
