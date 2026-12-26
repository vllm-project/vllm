# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from collections.abc import Callable
from typing import Literal

import torch
from einops import rearrange
from torch import nn
from torch.nn.parameter import Parameter

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.distributed import divide, get_tensor_model_parallel_rank
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.gdn.base import GatedDeltaNetAttention
from vllm.model_executor.layers.mamba.kda_checkpoint import (
    FLASHINFER_KDA_PREFILL_KERNEL,
    FlashKDAPrefillCheckpointExporter,
    TritonKDACheckpointSpec,
    get_triton_kda_checkpoint_buffer,
    kda_prefill_checkpoint_alignment,
    reserve_triton_kda_checkpoint_buffer,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.mamba.ops.gather_initial_states import (
    gather_initial_states,
)
from vllm.model_executor.layers.mamba.ops.scatter_states import scatter_states
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMixedPrecisionConfig,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from vllm.model_executor.parameter import BasevLLMParameter, BlockQuantScaleParameter
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.kimi_k3.nvidia.kda_metadata import (
    KimiK3KDAAttentionBackend,
    KimiK3KDAMetadata,
)
from vllm.models.kimi_k3.nvidia.ops.kda_conv import (
    packed_causal_conv1d_fn,
    packed_causal_conv1d_supported,
)
from vllm.models.kimi_k3.nvidia.ops.recoverssm import (
    KDARecoverSSMRecords,
    kda_recoverssm_verify,
)
from vllm.models.kimi_k3.nvidia.recoverssm.kernels import (
    CuteRecoverSSMVerify,
    can_use_cute_recoverssm,
    compile_state_commit,
)
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.utils.flashinfer import (
    flashinfer_fused_kda_decode,
    flashinfer_packed_fused_kda_decode,
    flashinfer_recurrent_kda,
    has_flashinfer_fused_kda_decode,
    has_flashinfer_packed_fused_kda_decode,
    has_flashinfer_recurrent_kda,
)
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

logger = init_logger(__name__)

_KDA_GATE_LOGBOUND_MIN = -5.0
# Rows per rank from which a sequence-parallel KDA layer quantizes its input to
# MXFP8 before the all-gather (sp_all_gather_quantized). B300 TP8 microbench,
# gather + quantize per layer: 2048 rows 449 -> 299 us, 1024 rows 250 -> 188 us,
# 512 rows 150 -> 142 us, 384 rows 127 -> 136 us.
_SP_QUANT_GATHER_MIN_ROWS = 512


def a_log_weight_loader(
    shard_axis: int,
) -> Callable[[torch.Tensor, torch.Tensor], None]:
    """Load KDA A_log stored as either old 4D or current 1D weights."""

    def loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        tp_rank = get_tensor_model_parallel_rank()
        shard_size = param.data.shape[shard_axis]
        start_idx = tp_rank * shard_size

        if loaded_weight.dim() == 4:
            assert loaded_weight.shape[:2] == (1, 1), (
                f"Expected old A_log shape (1, 1, H, 1), got {loaded_weight.shape}"
            )
            assert loaded_weight.shape[-1] == 1, (
                f"Expected old A_log last dim to be 1, got {loaded_weight.shape}"
            )
            loaded_weight = loaded_weight.view(loaded_weight.shape[2])

        loaded_weight = loaded_weight.narrow(shard_axis, start_idx, shard_size)
        return default_weight_loader(param, loaded_weight)

    return loader


class _KimiGDNMergedColumnParallelLinear(MergedColumnParallelLinear):
    """Merged projection with one output replicated across TP ranks."""

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        replicated_shard_id: int,
        tp_size: int,
        **kwargs,
    ) -> None:
        self.replicated_shard_id = replicated_shard_id
        output_sizes = output_sizes.copy()
        output_sizes[replicated_shard_id] *= tp_size
        super().__init__(input_size, output_sizes, **kwargs)

    def _zero_output_padding(self, param: torch.Tensor) -> None:
        super()._zero_output_padding(param)
        scale = getattr(self, "weight_scale", None)
        if not self.padding_size or scale is None or param is not scale:
            return

        from vllm.model_executor.kernels.linear.mxfp8.emulation import (
            EmulationMxfp8LinearKernel,
        )

        if isinstance(
            getattr(self.quant_method, "kernel", None), EmulationMxfp8LinearKernel
        ):
            # KDA's TP alignment rows have no checkpoint scales. A stale E8M0
            # NaN (255) would turn their zero weights into NaNs during expansion.
            param.data[-self.padding_size :].fill_(127)  # E8M0 1.0

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        replicate_block_scale = (
            isinstance(param, BlockQuantScaleParameter)
            and loaded_weight.shape[param.output_dim] < self.tp_size
        )
        if loaded_shard_id == self.replicated_shard_id or replicate_block_scale:
            self.tp_rank = 0
            if param_tp_rank is not None:
                param.tp_rank = 0
        try:
            super().weight_loader(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank

    def weight_loader_v2(
        self,
        param: BasevLLMParameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: tuple[int, ...] | int | None = None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        replicate_block_scale = (
            isinstance(param, BlockQuantScaleParameter)
            and loaded_weight.shape[param.output_dim] < self.tp_size
        )
        if loaded_shard_id == self.replicated_shard_id or replicate_block_scale:
            self.tp_rank = 0
            if param_tp_rank is not None:
                param.tp_rank = 0
        try:
            super().weight_loader_v2(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank


def is_fused_kda_decode_supported(
    num_heads: int,
    head_dim: int,
    conv_width: int,
    num_spec: int,
    input_dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
) -> bool:
    # The fused kernel handles both conv-state cache layouts (SD and DS); the
    # inner strides are selected from the tensor at launch time.
    if (
        num_heads not in (12, 24, 48, 96)
        or head_dim != 128
        or conv_width != 4
        or num_spec != 0
        or input_dtype != torch.bfloat16
        or conv_state_dtype != torch.bfloat16
        or recurrent_state_dtype != torch.float32
        or not hasattr(torch.ops._C, "fused_kda_decode")
    ):
        return False
    # SM90 is architecture-specific; SM10x and SM12x use family binaries.
    return (
        current_platform.is_device_capability(90)
        or current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability_family(120)
    )


def is_flashinfer_fused_kda_decode_supported(
    num_heads: int,
    head_dim: int,
    conv_width: int,
    num_spec: int,
    input_dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
) -> bool:
    if not has_flashinfer_fused_kda_decode():
        return False
    capability = current_platform.get_device_capability()
    if capability is None:
        return False
    return (
        current_platform.is_device_capability_family(100)
        and num_heads in (12, 24, 32, 48, 96)
        and head_dim == 128
        and conv_width == 4
        and num_spec == 0
        and input_dtype == torch.bfloat16
        and conv_state_dtype == torch.bfloat16
        and recurrent_state_dtype in (torch.float32, torch.bfloat16)
        and not is_conv_state_dim_first()
    )


def is_flashinfer_fused_kda_spec_decode_supported(
    num_heads: int,
    head_dim: int,
    conv_width: int,
    num_spec: int,
    input_dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
    lower_bound: float | None,
    use_recoverssm: bool,
) -> bool:
    return (
        has_flashinfer_packed_fused_kda_decode()
        and current_platform.is_device_capability_family(100)
        and num_heads in (12, 24, 32, 48, 96)
        and head_dim == 128
        and conv_width == 4
        and 1 <= num_spec <= 7
        and input_dtype == torch.bfloat16
        and conv_state_dtype == torch.bfloat16
        and recurrent_state_dtype in (torch.float32, torch.bfloat16)
        and lower_bound is not None
        and lower_bound < 0
        and not use_recoverssm
        and not is_conv_state_dim_first()
    )


def resolve_kda_spec_decode_backend(
    backend: str,
    num_heads: int,
    head_dim: int,
    conv_width: int,
    num_spec: int,
    input_dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
    lower_bound: float | None,
    use_recoverssm: bool,
) -> str:
    if backend not in ("auto", "native", "flashinfer"):
        raise ValueError(f"Unsupported KDA speculative decode backend: {backend}")
    supported = is_flashinfer_fused_kda_spec_decode_supported(
        num_heads,
        head_dim,
        conv_width,
        num_spec,
        input_dtype,
        conv_state_dtype,
        recurrent_state_dtype,
        lower_bound,
        use_recoverssm,
    )
    if backend == "flashinfer" and not supported:
        raise RuntimeError(
            "FlashInfer packed fused KDA decode requires its "
            "packed_fused_kda_decode API, CUDA SM10x, bfloat16 inputs and "
            "convolution state, float32 or bfloat16 recurrent state, D=128, "
            "W=4, a bounded gate, 1-7 speculative tokens, a supported head "
            "count, the SD convolution-state layout, and RecoverSSM disabled."
        )
    if supported and backend != "native":
        logger.info_once("Using FlashInfer packed fused KDA speculative decode.")
        return "flashinfer"
    return "native"


def resolve_kda_decode_backend(
    backend: str,
    num_heads: int,
    head_dim: int,
    conv_width: int,
    num_spec: int,
    input_dtype: torch.dtype,
    conv_state_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
) -> str:
    if backend not in ("auto", "native", "flashinfer", "triton"):
        raise ValueError(f"Unsupported KDA decode backend: {backend}")
    if backend == "triton":
        return "triton"

    native_supported = is_fused_kda_decode_supported(
        num_heads,
        head_dim,
        conv_width,
        num_spec,
        input_dtype,
        conv_state_dtype,
        recurrent_state_dtype,
    )
    if native_supported and backend in ("auto", "native"):
        logger.info_once("Using native fused KDA decode backend.")
        return "native"
    if backend == "native":
        raise RuntimeError(
            "Native fused KDA decode requires a supported CUDA architecture, "
            "bfloat16 activations and convolution state, float32 recurrent "
            "state, head_dim=128, convolution width 4, and no speculation."
        )

    flashinfer_supported = is_flashinfer_fused_kda_decode_supported(
        num_heads,
        head_dim,
        conv_width,
        num_spec,
        input_dtype,
        conv_state_dtype,
        recurrent_state_dtype,
    )
    if flashinfer_supported and backend == "flashinfer":
        logger.info_once("Using FlashInfer fused KDA decode backend.")
        return "flashinfer"
    if backend == "flashinfer":
        raise RuntimeError(
            "FlashInfer fused KDA decode requires CUDA SM100 family, "
            "bfloat16 activations and convolution state, bfloat16 or float32 "
            "recurrent state, head_dim=128, convolution width 4, no speculation."
        )
    return "triton"


def is_flashkda_supported(
    head_dim: int,
    input_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
    lower_bound: float | None,
) -> bool:
    if not current_platform.is_cuda():
        return False
    capability = current_platform.get_device_capability()
    return (
        capability is not None
        and capability.major in (9, 10, 12)
        and head_dim == 128
        and input_dtype == torch.bfloat16
        and recurrent_state_dtype in (torch.bfloat16, torch.float32)
        and lower_bound is not None
    )


def is_flashinfer_recurrent_kda_prefill_supported(
    head_dim: int,
    input_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
    lower_bound: float | None,
) -> bool:
    if not current_platform.is_cuda() or not has_flashinfer_recurrent_kda():
        return False
    capability = current_platform.get_device_capability()
    if capability is None:
        return False
    compute_capability = (capability.major, capability.minor)
    return (
        compute_capability in ((10, 0), (10, 3))
        and head_dim == 128
        and input_dtype == torch.bfloat16
        and recurrent_state_dtype == torch.bfloat16
        and lower_bound is not None
    )


def _flashkda_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    final_state: torch.Tensor,
    workspace: torch.Tensor,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    import vllm._flashkda_C  # noqa: F401

    # FlashKDA hardcodes dense Q/K/V/G strides. Beta may be row-strided because
    # FlashKDA materializes its transposed [H, T] layout internally.
    # TODO: Teach FlashKDA to consume beta in [T, H] layout directly instead
    # of transposing it to contiguous [H, T] storage internally.
    torch.ops._flashkda_C.fwd(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta,
        q.shape[-1] ** -0.5,
        out,
        workspace,
        A_log.contiguous(),
        dt_bias.view(-1, q.shape[-1]).contiguous(),
        lower_bound,
        cu_seqlens=cu_seqlens.contiguous(),
        initial_state=initial_state.contiguous(),
        final_state=final_state,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=(
            checkpoint_offsets.contiguous() if checkpoint_offsets is not None else None
        ),
    )
    return out, final_state


def is_flashinfer_fp32_kda_prefill_supported(
    head_dim: int,
    input_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
    lower_bound: float | None,
) -> bool:
    """Whether FlashInfer's CuTe DSL KDA prefill can replace FlashKDA here.

    Unlike the "flashinfer" prefill backend, this keeps the FP32 recurrent state
    and FlashKDA's checkpoint layout, so it only swaps the prefill kernel.
    """
    if not current_platform.is_cuda() or not has_flashinfer_recurrent_kda():
        return False
    if not current_platform.is_device_capability_family(100):
        return False
    try:
        from flashinfer.kda_prefill_cute import _is_cute_dsl_kda_runtime_available
    except ImportError:
        return False
    return (
        _is_cute_dsl_kda_runtime_available()
        and head_dim == 128
        and input_dtype == torch.bfloat16
        and recurrent_state_dtype == torch.float32
        and lower_bound is not None
        and -5.0 <= lower_bound < 0.0
    )


# FlashInfer writes checkpoints every N tokens of a sequence, N a multiple of 32.
_FLASHINFER_KDA_CHECKPOINT_INTERVALS = (128, 64, 32)


def _flashinfer_kda_checkpoint_args(
    checkpoint: MambaPrefillCheckpointMetadata, device: torch.device
) -> tuple[int, torch.Tensor, torch.Tensor] | None:
    """Express FlashKDA's one checkpoint per row as FlashInfer's periodic ones.

    Row ``i`` wants the state after ``offsets[i]`` tokens (0: none). With a
    period that divides every offset, each row's completed period boundaries
    map to destination row ``i`` at its offset and to -1, which FlashInfer
    skips, elsewhere. Returns None when no supported period divides the
    offsets, so the caller keeps FlashKDA for that batch.
    """
    offsets, query_lens = checkpoint.offsets, checkpoint.query_lens
    if offsets is None or query_lens is None:
        return None
    positive = [offset for offset in offsets if offset > 0]
    interval = next(
        (
            n
            for n in _FLASHINFER_KDA_CHECKPOINT_INTERVALS
            if all(offset % n == 0 for offset in positive)
        ),
        None,
    )
    if interval is None:
        return None
    starts = [0]
    rows: list[int] = []
    for row, (query_len, offset) in enumerate(zip(query_lens, offsets)):
        count = query_len // interval
        starts.append(starts[-1] + count)
        rows.extend(
            row if offset == (boundary + 1) * interval else -1
            for boundary in range(count)
        )
    return (
        interval,
        async_tensor_h2d(starts, device=device, dtype=torch.int64),
        async_tensor_h2d(rows or [-1], device=device, dtype=torch.int32),
    )


def _flashinfer_fp32_kda_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_args: tuple[int, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """FlashKDA's prefill contract on FlashInfer's CuTe DSL BT16 kernel.

    Runs the vendored copy in ops/third_party/flashinfer_kda, which takes
    exp2(-g) as ex2.approx(-g) like FlashKDA (FlashInfer 0.7.4 takes the
    approximate reciprocal of exp2(g)). The launch is the one recurrent_kda
    (backend="cute-dsl") makes for these arguments. ``state`` holds the
    gathered initial states and is advanced in place to the final states.
    Checkpoint row ``i`` receives row ``i``'s state at its offset.
    """
    import cutlass

    from vllm.models.kimi_k3.nvidia.ops.third_party.flashinfer_kda.kda_chunked_bt16 import (  # noqa: E501
        compile as compile_kda_bt16,
    )

    with_checkpoints = checkpoint_args is not None
    kernel = compile_kda_bt16(
        dtype=cutlass.BFloat16,
        state_dtype=cutlass.Float32,
        gate_dtype=cutlass.BFloat16,
        safe_gate=True,
        gate_lower_bound=float(lower_bound),
        has_state_in=True,
        has_state_out=True,
        has_state_ckpt=with_checkpoints,
        has_state_indices=False,
        has_checkpoint_state_indices=with_checkpoints,
        mode=None,
    )
    num_heads = q.shape[2]
    workspace_bytes = kernel.workspace_size(cu_seqlens, num_heads)
    workspace = (
        torch.empty(workspace_bytes, dtype=torch.uint8, device=q.device)
        if workspace_bytes
        else None
    )
    kwargs = {}
    if checkpoint_args is not None:
        assert checkpoint_state is not None
        interval, starts, rows = checkpoint_args
        kwargs = dict(
            state_ckpt=checkpoint_state,
            checkpoint_cu_starts=starts,
            checkpoint_state_indices=rows,
            ckpt_interval=interval,
        )
    kernel(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        A_log.contiguous(),
        dt_bias.contiguous().reshape(num_heads, q.shape[-1]),
        beta.contiguous(),
        cu_seqlens,
        state,
        out,
        state,
        workspace,
        torch.cuda.current_stream(q.device).cuda_stream,
        q.shape[-1] ** -0.5,
        state_indices=None,
        seq_order=None,
        planned_cu_chunks=None,
        planned_total_chunks=None,
        generate_planned_metadata=False,
        **kwargs,
    )


def _flashinfer_fp32_kda_prefill_persistent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    state: torch.Tensor,
    out: torch.Tensor,
    plan: tuple,
) -> None:
    """FlashKDA's prefill contract on FlashInfer's persistent KDA kernel.

    Launched with the step's schedule from build_flashinfer_kda_persistent_plan
    rather than through recurrent_kda, which reads the offsets on the host.
    The launch arguments are those of FlashInfer's ``fwd()`` except
    ``rcp_decor=False``: the kernel then takes its inverse decay with ex2, as
    FlashKDA takes exp2(-g), instead of an approximate reciprocal of the
    forward decay. ``state`` is advanced in place. No checkpoints.
    """
    from flashinfer.kda_kernels.persistent.forward import _launch_forward

    (cu32, soff, schain, spt0, sptn, ssrc, sdst, G, mid, flags, has_split, full) = plan
    if has_split:
        flags.zero_()
    one_sequence = cu32.numel() == 2
    _launch_forward(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta.contiguous(),
        q.shape[-1] ** -0.5,
        out,
        A_log.contiguous(),
        dt_bias.contiguous(),
        lower_bound,
        initial_state=state,
        final_state=state,
        cu_seqlens=cu32,
        sched=(soff, schain, spt0, sptn, ssrc, sdst, G, mid, flags, 1),
        gate2=1 if one_sequence else 0,
        has_split=has_split,
        beta_tma=True,
        qk_rowpair=4 if one_sequence else 8,
        rcp_decor=False,
        restore_tail=False,
        reg_mode=2,
        full_chunks=full,
        lower_bound_m5=lower_bound == -5.0,
        approximate_split=False,
        gate_roll=not one_sequence,
        partial_tma=not one_sequence,
    )


def _flashinfer_kda_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    seq_order: torch.Tensor | None = None,
    prefill_workspace: object | None = None,
    state_checkpoints: torch.Tensor | None = None,
    checkpoint_cu_starts: torch.Tensor | None = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_state_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    result = flashinfer_recurrent_kda(
        q=q.contiguous(),
        k=k.contiguous(),
        v=v.contiguous(),
        g=raw_g.contiguous(),
        beta=raw_beta.contiguous(),
        A_log=A_log.contiguous(),
        dt_bias=dt_bias.contiguous(),
        scale=q.shape[-1] ** -0.5,
        initial_state=initial_state.contiguous(),
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=lower_bound,
        cu_seqlens=cu_seqlens.contiguous(),
        output=out,
        beta_is_logit=True,
        seq_order=seq_order,
        prefill_workspace=prefill_workspace,
        state_checkpoints=state_checkpoints,
        checkpoint_cu_starts=checkpoint_cu_starts,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        checkpoint_state_indices=checkpoint_state_indices,
        backend="auto",
    )
    return result[0], initial_state


def resolve_kda_prefill_backend(
    backend: str,
    head_dim: int,
    input_dtype: torch.dtype,
    recurrent_state_dtype: torch.dtype,
    lower_bound: float | None,
) -> str:
    if backend not in ("auto", "triton", "flashkda", "flashinfer"):
        raise ValueError(f"Unsupported KDA prefill backend: {backend}")
    flashinfer_supported = is_flashinfer_recurrent_kda_prefill_supported(
        head_dim,
        input_dtype,
        recurrent_state_dtype,
        lower_bound,
    )
    flashkda_supported = is_flashkda_supported(
        head_dim,
        input_dtype,
        recurrent_state_dtype,
        lower_bound,
    )
    if backend == "flashinfer" and not flashinfer_supported:
        raise RuntimeError(
            "FlashInfer KDA prefill requires CUDA SM100 or SM103, bfloat16 "
            "activations and recurrent state, head_dim=128, a bounded KDA "
            "gate, and flashinfer-python 0.6.18 or newer."
        )
    if backend == "flashkda" and not flashkda_supported:
        raise RuntimeError(
            "FlashKDA requires CUDA SM90/SM10x/SM12x, bfloat16 input, "
            "bfloat16 or float32 recurrent state, head_dim=128, and a bounded "
            "KDA gate."
        )
    if flashinfer_supported and backend == "flashinfer":
        logger.info_once("Using FlashInfer KDA prefill backend.")
        return "flashinfer"
    if flashkda_supported and backend in ("auto", "flashkda"):
        logger.info_once("Using FlashKDA KDA prefill backend.")
        return "flashkda"
    return "triton"


def _make_decode_conv1d_weight_loader(
    dims: list[int],
    tp_size: int,
    tp_rank: int,
    decode_conv1d_weight: torch.Tensor | None,
) -> Callable[..., None]:
    sharded_dims = [dim // tp_size for dim in dims]

    def weight_loader(
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int,
    ) -> None:
        if loaded_weight.dim() == 2:
            loaded_weight = loaded_weight.unsqueeze(1)
        shard_size = sharded_dims[loaded_shard_id]
        source_start = tp_rank * shard_size
        target_start = sum(sharded_dims[:loaded_shard_id])
        loaded_shard = loaded_weight[source_start : source_start + shard_size]
        param.data[target_start : target_start + shard_size].copy_(loaded_shard)
        if decode_conv1d_weight is not None and not param.is_meta:
            decode_conv1d_weight[loaded_shard_id].copy_(
                loaded_shard.squeeze(1).transpose(0, 1)
            )

    return weight_loader


def _make_decode_norm_weight_loader(
    decode_norm_weight: torch.Tensor,
) -> Callable[..., None]:
    def weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        default_weight_loader(param, loaded_weight)
        if not param.is_meta:
            decode_norm_weight.copy_(param.data)

    return weight_loader


class KimiK3DeltaAttention(GatedDeltaNetAttention):
    def get_attn_backend(self) -> type[AttentionBackend]:
        return KimiK3KDAAttentionBackend

    def get_state_dtype(
        self,
    ) -> tuple[torch.dtype, ...]:
        if self.model_config is None or self.cache_config is None:
            raise ValueError("model_config and cache_config must be set")
        return MambaStateDtypeCalculator.kda_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )

    def get_state_shape(
        self,
    ) -> tuple[tuple[int, ...], ...]:
        return MambaStateShapeCalculator.kda_state_shape(
            self.tp_size,
            self.num_heads,
            self.head_dim,
            conv_kernel_size=self.conv_size,
            num_spec=self.num_spec,
        )

    def __init__(
        self,
        config: KimiLinearConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
        aux_stream: torch.cuda.Stream | None = None,
        run_gemm_rs_ar: bool = False,
    ) -> None:
        super().__init__(config, vllm_config, prefix)
        self.use_recoverssm = self.cache_config.use_kda_recoverssm
        if self.cache_config.use_replayssm and not self.use_recoverssm:
            raise ValueError(
                "Kimi-K3 supports --use-replayssm only with speculative decoding"
            )
        self.spec_query_len = 1 + self.num_spec

        kda_config = config.linear_attn_config  # type: ignore[attr-defined]
        assert kda_config is not None, "linear_attn_config must be set"
        self.head_dim = kda_config["head_dim"]
        self.num_heads = kda_config["num_heads"]
        assert self.num_heads % self.tp_size == 0
        self.local_num_heads = divide(self.num_heads, self.tp_size)
        self.projection_size = self.head_dim * self.num_heads
        self.local_projection_size = divide(self.projection_size, self.tp_size)
        self.conv_size = kda_config["short_conv_kernel_size"]
        self.gate_lower_bound: float | None = kda_config.get("gate_lower_bound", None)
        if self.gate_lower_bound is not None:
            assert _KDA_GATE_LOGBOUND_MIN <= self.gate_lower_bound < 0, (
                "KDA gate lower bound must be in "
                f"[{_KDA_GATE_LOGBOUND_MIN}, 0). "
                f"Got {self.gate_lower_bound}."
            )
        assert kda_config.get("use_full_rank_gate", False), (
            "KimiK3DeltaAttention requires a full-rank gate"
        )
        self._projection_aux_stream = aux_stream
        self._projection_events = (
            (torch.cuda.Event(), torch.cuda.Event()) if aux_stream is not None else None
        )
        self._projection_overlap_max_tokens = 0

        # Keep f_a before the narrow beta shard, then align each TP-local row.
        qkvg_output_sizes = [self.projection_size] * 4
        in_proj_output_sizes = qkvg_output_sizes + [
            self.head_dim,
            self.num_heads,
        ]
        local_output_size = (
            4 * self.local_projection_size + self.head_dim + self.local_num_heads
        )
        in_proj_prefix = f"{prefix}.in_proj_qkvgfab"
        alignment = (
            128
            if isinstance(self.quant_config, ModelOptMixedPrecisionConfig)
            and self.quant_config._resolve_quant_algo(in_proj_prefix) == "FP8_PB_WO"
            else 16
        )
        self.in_proj_padding = -local_output_size % alignment
        self.in_proj_qkvgfab = _KimiGDNMergedColumnParallelLinear(
            self.hidden_size,
            in_proj_output_sizes,
            replicated_shard_id=4,
            tp_size=self.tp_size,
            padding_size=self.in_proj_padding,
            bias=False,
            quant_config=self.quant_config,
            prefix=in_proj_prefix,
        )

        self.f_b_proj = ColumnParallelLinear(
            self.head_dim,
            self.projection_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.f_b_proj",
        )
        self.dt_bias = nn.Parameter(
            torch.empty(self.local_projection_size, dtype=torch.float32)
        )
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        # One packed parameter and cache let decode run a single conv update.
        # Prefill slices them back into Q/K/V to obtain dense outputs cheaply.
        self.conv1d = ColumnParallelLinear(
            input_size=self.conv_size,
            output_size=3 * self.projection_size,
            bias=False,
            params_dtype=torch.float32,
            prefix=f"{prefix}.conv1d",
        )
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)
        # Keep a width-major copy for fused decode without changing the layout
        # consumed by the prefill and fallback decode kernels.
        conv_state_dtype, recurrent_state_dtype = self.get_state_dtype()[:2]
        additional_config = vllm_config.additional_config
        decode_backend = (
            additional_config.get("kda_decode_backend", "auto")
            if isinstance(additional_config, dict)
            else "auto"
        )
        self.kda_decode_backend = resolve_kda_decode_backend(
            decode_backend,
            self.local_num_heads,
            self.head_dim,
            self.conv_size,
            self.num_spec,
            vllm_config.model_config.dtype,
            conv_state_dtype,
            recurrent_state_dtype,
        )
        spec_decode_backend = (
            additional_config.get("kda_spec_decode_backend", "auto")
            if isinstance(additional_config, dict)
            else "auto"
        )
        self.kda_spec_decode_backend = resolve_kda_spec_decode_backend(
            spec_decode_backend,
            self.local_num_heads,
            self.head_dim,
            self.conv_size,
            self.num_spec,
            vllm_config.model_config.dtype,
            conv_state_dtype,
            recurrent_state_dtype,
            self.gate_lower_bound,
            self.use_recoverssm,
        )
        # RecoverSSM: this layer's verify records of a speculative step, and its
        # verify and commit kernels: "cute" (SM10x, the short convolution fused
        # into the verify) where they can run, else "triton".
        self.recoverssm_backend: Literal["cute", "triton"] | None = None
        self.recoverssm_records: KDARecoverSSMRecords | None = None
        self.recoverssm_verify: CuteRecoverSSMVerify | None = None
        if self.use_recoverssm:
            self.recoverssm_records = KDARecoverSSMRecords.allocate(
                vllm_config.scheduler_config.max_num_seqs,
                self.local_num_heads,
                self.spec_query_len,
                self.head_dim,
                vllm_config.model_config.dtype,
                self.conv1d.weight.device,
            )
            max_num_seqs = vllm_config.scheduler_config.max_num_seqs
            records_bytes = len(kda_config["kda_layers"]) * sum(
                t.numel() * t.element_size()
                for t in (
                    self.recoverssm_records.correction,
                    self.recoverssm_records.key_gate,
                )
            )
            logger.info_once(
                "Allocated the KDA RecoverSSM verify records: %.2f GiB in total "
                "for %d requests (%.2f MiB per request).",
                records_bytes / 2**30,
                max_num_seqs,
                records_bytes / max_num_seqs / 2**20,
            )
            supported, reason = can_use_cute_recoverssm(
                head_dim=self.head_dim,
                window=self.spec_query_len,
                conv_width=self.conv_size,
                has_conv_bias=self.conv1d.bias is not None,
                activation_dtype=vllm_config.model_config.dtype,
                conv_state_dtype=conv_state_dtype,
                state_dtype=recurrent_state_dtype,
                conv_weight_dtype=self.conv1d.weight.dtype,
                lower_bound=self.gate_lower_bound,
            )
            self.recoverssm_backend = "cute" if supported else "triton"
            if self.recoverssm_backend == "triton":
                logger.info_once(
                    "Using the Triton KDA RecoverSSM verify and commit: the CuTe "
                    "kernels cannot run (%s).",
                    reason,
                )
            else:
                logger.info_once("Using the CuTe KDA RecoverSSM verify and commit.")
                self.recoverssm_verify = CuteRecoverSSMVerify(
                    num_heads=self.local_num_heads,
                    window=self.spec_query_len,
                    conv_dim_first=is_conv_state_dim_first(),
                    conv_weight_dtype=self.conv1d.weight.dtype,
                    device=self.conv1d.weight.device,
                )
                self.recoverssm_verify.compile()
                compile_state_commit(
                    self.local_num_heads,
                    self.spec_query_len,
                    self.conv1d.weight.device,
                    align=self.cache_config.enable_prefix_caching,
                )
        decode_conv1d_weight = None
        if (
            self.kda_decode_backend != "triton"
            or self.kda_spec_decode_backend == "flashinfer"
        ):
            decode_conv1d_weight = torch.empty(
                3,
                self.conv_size,
                self.local_projection_size,
                dtype=self.conv1d.weight.dtype,
                device=self.conv1d.weight.device,
            )
        self.register_buffer(
            "decode_conv1d_weight", decode_conv1d_weight, persistent=False
        )
        delattr(self.conv1d.weight, "weight_loader")
        set_weight_attrs(
            self.conv1d.weight,
            {
                "weight_loader": _make_decode_conv1d_weight_loader(
                    [self.projection_size] * 3,
                    self.tp_size,
                    self.tp_rank,
                    decode_conv1d_weight,
                )
            },
        )

        self.A_log = nn.Parameter(
            torch.empty(self.local_num_heads, dtype=torch.float32)
        )
        set_weight_attrs(self.A_log, {"weight_loader": a_log_weight_loader(0)})

        backend = (
            additional_config.get("kda_prefill_backend", "auto")
            if isinstance(additional_config, dict)
            else "auto"
        )
        self.kda_prefill_backend = resolve_kda_prefill_backend(
            backend,
            self.head_dim,
            vllm_config.model_config.dtype,
            recurrent_state_dtype,
            self.gate_lower_bound,
        )
        self._flashkda_buffer_specs: (
            tuple[tuple[tuple[int, ...], torch.dtype], ...] | None
        ) = None
        self._flashinfer_buffer_specs: (
            tuple[tuple[tuple[int, ...], torch.dtype], ...] | None
        ) = None
        self._triton_checkpoint_spec: TritonKDACheckpointSpec | None = None
        self._checkpoint_exporter: FlashKDAPrefillCheckpointExporter | None = None
        if kda_prefill_checkpoint_alignment(self.kda_prefill_backend) is not None:
            self._checkpoint_exporter = FlashKDAPrefillCheckpointExporter(
                state_len=self.conv_size - 1
            )
        # FlashInfer's FP32-state kernel can stand in for FlashKDA's prefill
        # (VLLM_KIMI_K3_FLASHINFER_FP32_KDA_PREFILL, read per call).
        self._flashinfer_fp32_prefill_supported = (
            self.kda_prefill_backend == "flashkda"
            and is_flashinfer_fp32_kda_prefill_supported(
                self.head_dim,
                vllm_config.model_config.dtype,
                recurrent_state_dtype,
                self.gate_lower_bound,
            )
        )
        if (
            self._flashinfer_fp32_prefill_supported
            and envs.VLLM_KIMI_K3_FLASHINFER_FP32_KDA_PREFILL
        ):
            logger.info_once(
                "KDA prefill: FlashInfer CuTe DSL kernel with FP32 state in place "
                "of FlashKDA (eager calls)."
            )
        if self.kda_prefill_backend == "flashkda":
            T = vllm_config.scheduler_config.max_num_batched_tokens
            N = vllm_config.scheduler_config.max_num_seqs
            H, D = self.local_num_heads, self.head_dim
            import vllm._flashkda_C  # noqa: F401

            workspace_size = torch.ops._flashkda_C.get_workspace_size(T, H, N)
            self._flashkda_buffer_specs = (
                ((1, T, H, D), self.model_config.dtype),
                ((N, H, D, D), self.get_state_dtype()[1]),
                ((N, H, D, D), self.get_state_dtype()[1]),
                ((workspace_size,), torch.uint8),
            )
        elif self.kda_prefill_backend == "flashinfer":
            assert self.gate_lower_bound is not None
            T = vllm_config.scheduler_config.max_num_batched_tokens
            N = vllm_config.scheduler_config.max_num_seqs
            H, D = self.local_num_heads, self.head_dim
            state_dtype = self.get_state_dtype()[1]
            enable_prefix_caching = vllm_config.cache_config.enable_prefix_caching
            specs: list[tuple[tuple[int, ...], torch.dtype]] = [
                ((1, T, H, D), self.model_config.dtype)
            ]
            if enable_prefix_caching:
                specs.append(((N, H, D, D), state_dtype))
            self._flashinfer_buffer_specs = tuple(specs)
            FLASHINFER_KDA_PREFILL_KERNEL.register_warmup(
                lower_bound=self.gate_lower_bound,
                state_dtype=state_dtype,
                has_state_indices=False,
                enable_prefix_caching=enable_prefix_caching,
            )
        elif self.kda_prefill_backend == "triton":
            self._triton_checkpoint_spec = reserve_triton_kda_checkpoint_buffer(
                vllm_config,
                self.local_num_heads,
                self.head_dim,
                self.get_state_dtype()[1],
            )

        # Profiling skips attention, so reserve its runtime layout before the
        # KV cache is sized. Layers share the manager's grow-only allocation.
        if is_workspace_manager_initialized():
            if self._flashkda_buffer_specs is not None:
                current_workspace_manager().get_simultaneous(
                    *self._flashkda_buffer_specs
                )
            elif self._flashinfer_buffer_specs is not None:
                current_workspace_manager().get_simultaneous(
                    *self._flashinfer_buffer_specs
                )

        self.o_norm = FusedRMSNormGated(self.head_dim, activation="sigmoid")
        decode_norm_weight = None
        if decode_conv1d_weight is not None:
            decode_norm_weight = torch.empty(
                self.head_dim,
                dtype=torch.float32,
                device=self.o_norm.weight.device,
            )
        self.register_buffer("decode_norm_weight", decode_norm_weight, persistent=False)
        if decode_norm_weight is not None:
            # Upcast once while loading; direct BF16 norm weights slow the
            # fully fused decode kernel.
            if hasattr(self.o_norm.weight, "weight_loader"):
                delattr(self.o_norm.weight, "weight_loader")
            set_weight_attrs(
                self.o_norm.weight,
                {"weight_loader": _make_decode_norm_weight_loader(decode_norm_weight)},
            )
        self.o_proj = RowParallelLinear(
            self.projection_size,
            self.hidden_size,
            bias=False,
            quant_config=self.quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.gemm_rs_ar = None
        if run_gemm_rs_ar:
            from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
                get_gemm_rs_ar,
            )

            gemm_rs_ar = get_gemm_rs_ar()
            if gemm_rs_ar.can_run(self.o_proj):
                self.gemm_rs_ar = gemm_rs_ar
            else:
                gemm_rs_ar.warn_incompatible_projection()
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        _, recurrent_state_shape = self.get_state_shape()
        scatter_states.register_warmup(
            state_shape=recurrent_state_shape,
            state_dtype=recurrent_state_dtype,
            indices_dtype=torch.int32,
            max_num_tokens=vllm_config.scheduler_config.max_num_seqs,
        )

    def get_cache_checkpoint_alignment(self) -> int | None:
        return kda_prefill_checkpoint_alignment(self.kda_prefill_backend)

    def _use_flashinfer_fp32_prefill(self, num_tokens: int, num_sequences: int) -> bool:
        """Whether this FlashKDA prefill call runs on FlashInfer's kernel instead.

        Eager only: captured calls keep FlashKDA, whose launches read the
        sequence offsets on the device. FlashInfer serves batches with more
        tokens than sequences.
        """
        return (
            self._flashinfer_fp32_prefill_supported
            and envs.VLLM_KIMI_K3_FLASHINFER_FP32_KDA_PREFILL
            and num_tokens > num_sequences
            and not torch.cuda.is_current_stream_capturing()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        # K31_PF_ATTNRES (PF-K2): the pre-attention AttnRes
        # kernel may hand over the in_proj input as MXFP8 (QuantizedActivation,
        # bitwise the in_proj's own quantizer output).
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
        )

        x_q = hidden_states if isinstance(hidden_states, QuantizedActivation) else None
        if x_q is not None:
            num_tokens = x_q.orig_shape[0]
            act_dtype, act_device = x_q.orig_dtype, x_q.data.device
        else:
            num_tokens = hidden_states.size(0)
            act_dtype, act_device = hidden_states.dtype, hidden_states.device
        projection_events = self._projection_events
        projection_aux_stream = self._projection_aux_stream
        conv_planes = None
        if (
            x_q is None
            and 0 < num_tokens <= self._projection_overlap_max_tokens
            and hidden_states.stride() == (self.hidden_size, 1)
            and projection_events is not None
            and projection_aux_stream is not None
            and torch.cuda.is_current_stream_capturing()
        ):
            from vllm.models.kimi_k3.nvidia.low_latency_gemm import (
                run_kda_projection_overlap,
            )

            projected_qkvg, g1, beta = run_kda_projection_overlap(
                hidden_states,
                self.in_proj_qkvgfab.weight,
                self.f_b_proj.weight,
                projection_aux_stream,
                projection_events,
            )
            mixed_qkv, g_proj_states = projected_qkvg.split(
                [3 * self.local_projection_size, self.local_projection_size],
                dim=-1,
            )
        else:
            if x_q is None and self._conv_in_proj_on(num_tokens):
                projected_qkvgfab, conv_planes = self._conv_in_proj(hidden_states)
            else:
                projected_qkvgfab = self.in_proj_qkvgfab(hidden_states)[0]
            split_sizes = [
                3 * self.local_projection_size,
                self.local_projection_size,
                self.head_dim,
                self.local_num_heads,
            ]
            if self.in_proj_padding:
                split_sizes.append(self.in_proj_padding)
            projected = projected_qkvgfab.split(split_sizes, dim=-1)
            mixed_qkv, g_proj_states, f_a, beta = projected[:4]
            g1 = self.f_b_proj(f_a)[0]

        beta = beta.unsqueeze(0)
        g1 = rearrange(g1, "n (h d) -> 1 n h d", d=self.head_dim)
        g2 = rearrange(g_proj_states, "... (h d) -> ... h d", d=self.head_dim)
        core_attn_out = torch.empty(
            (1, num_tokens, self.local_num_heads, self.head_dim),
            dtype=act_dtype,
            device=act_device,
        )
        if self._norm_quant_on():
            return self._forward_norm_quant(
                mixed_qkv, g1, g2, beta, core_attn_out, conv_planes
            )
        self._forward(
            mixed_qkv=mixed_qkv,
            g1=g1,
            g2=g2,
            beta=beta,
            core_attn_out=core_attn_out,
            conv_planes=conv_planes,
        )
        core_attn_out = rearrange(core_attn_out, "1 n h d -> n (h d)")
        if self.gemm_rs_ar is not None and self.gemm_rs_ar.should_run(core_attn_out):
            return self.gemm_rs_ar.apply(core_attn_out, self.o_proj)
        return self.o_proj(core_attn_out)[0]

    def _forward_norm_quant(self, mixed_qkv, g1, g2, beta, core_attn_out, conv_planes):
        """Tail of forward with o_norm and the o_proj's MXFP8 activation
        quantization in one kernel; the o_proj takes the quantized activation."""
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
            get_input_quant_key,
        )

        n = core_attn_out.shape[1]
        k = self.local_num_heads * self.head_dim
        dev = core_attn_out.device
        q = torch.empty((n, k), dtype=torch.uint8, device=dev)
        pc = (k // 32 + 3) // 4 * 4
        sf = torch.empty(((n + 127) // 128 * 128 * pc,), dtype=torch.uint8, device=dev)
        self._forward(
            mixed_qkv=mixed_qkv,
            g1=g1,
            g2=g2,
            beta=beta,
            core_attn_out=core_attn_out,
            norm_quant_q=q,
            norm_quant_sf=sf,
            conv_planes=conv_planes,
        )
        qa = QuantizedActivation(
            data=q.view(torch.float8_e4m3fn),
            scale=sf,
            orig_dtype=core_attn_out.dtype,
            orig_shape=torch.Size((n, k)),
            quant_key=get_input_quant_key(self.o_proj),
        )
        return self.o_proj.quant_method.apply(self.o_proj, qa)

    def _norm_quant_on(self) -> bool:
        """VLLM_KIMI_K3_PREFILL_KDA_NORM_QUANT and a layer whose fused o_norm +
        MXFP8 quantization matches the stock pair bitwise on probe batches,
        decided on the first eager call (captures before that use the stock
        path)."""
        on = self.__dict__.get("_norm_quant", None)
        if on is not None:
            return on
        if not envs.VLLM_KIMI_K3_PREFILL_KDA_NORM_QUANT:
            on = False
        elif torch.cuda.is_current_stream_capturing():
            return False
        else:
            on = self._norm_quant_probe()
        self.__dict__["_norm_quant"] = on
        return on

    def _norm_quant_probe(self) -> bool:
        from vllm.model_executor.layers.fusion.quant_activation import (
            get_input_quant_key,
        )
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            mxfp8_e4m3_quantize,
        )

        if not (
            self.gemm_rs_ar is None
            and getattr(self.o_proj, "tp_size", 1) == 1
            and get_input_quant_key(self.o_proj) is not None
            and self.o_norm.activation == "sigmoid"
            and self.head_dim == 128
            and self.o_norm.weight is not None
        ):
            logger.info_once("Kimi K3 KDA fused o_norm + MXFP8: not eligible")
            return False
        try:
            from vllm.models.kimi_k3.nvidia.ops import k31_gnq

            w = self.o_norm.weight.detach().float().contiguous()
            h, d = self.local_num_heads, self.head_dim
            gen = torch.Generator(device=w.device).manual_seed(37)
            ok = True
            for n in (1, 77, 300, 2048):
                x = torch.randn(1, n, h, d, device=w.device, generator=gen)
                x = x.to(torch.bfloat16)
                x[0, ::3] *= 40.0
                # g2 as forward passes it: a column slice of the in_proj output
                big = torch.randn(n, 4 * h * d + d + h, device=w.device, generator=gen)
                big = (big * 2).to(torch.bfloat16)
                g2 = big[:, 3 * h * d : 4 * h * d].unflatten(-1, (h, d))
                y = self.o_norm(x.clone(), g2)
                qa, sa = mxfp8_e4m3_quantize(
                    y.reshape(n, h * d), is_sf_swizzled_layout=True
                )
                qb, sb = k31_gnq.gnorm_mxfp8(x, g2, w, self.o_norm.eps)
                sa = sa.view(torch.uint8).flatten()[: sb.numel()]
                ok = (
                    ok
                    and torch.equal(qa.view(torch.uint8), qb.view(torch.uint8))
                    and torch.equal(sa, sb)
                )
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Kimi K3 KDA fused o_norm + MXFP8 off: probe failed (%s: %s)",
                type(e).__name__,
                str(e)[:300],
            )
            return False
        if not ok:
            logger.warning(
                "Kimi K3 KDA fused o_norm + MXFP8 off: output differs from the "
                "stock norm + quantization"
            )
            return False
        self.__dict__["_norm_quant_weight"] = w
        logger.info_once(
            "Kimi K3 KDA layers: fused o_norm + MXFP8 quantization in use "
            "(probe bitwise equal to the stock pair)"
        )
        return True

    def sp_all_gather_quantized(self, x: torch.Tensor, num_tokens: int):
        """The sequence-parallel all-gather of this layer's input, delivered as
        the in_proj's MXFP8 activation, or None (gather BF16 as usual).

        Each rank quantizes its own `x` rows, then the FP8 values and the
        scales are gathered in one NCCL group. MXFP8 blocks are 32 values of
        one row, so the gathered values and scales are the bytes the in_proj
        kernel would compute from the gathered BF16 rows: same GEMM inputs,
        about half the bytes on the wire and 1/TP of the quantization work.
        The kernel takes the scales in the F8_128x4 swizzled layout, which
        stores whole 128-row tiles contiguously: with a multiple of 128 rows
        per rank each rank writes its swizzled scales directly, otherwise the
        row-major scales are gathered and swizzled once.
        """
        rows = x.shape[0]
        if rows < _SP_QUANT_GATHER_MIN_ROWS:
            return None
        quant_key = self._sp_quant_gather_key(num_tokens)
        if quant_key is None:
            return None
        from vllm.distributed import get_tp_group
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
        )
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            mxfp8_e4m3_quantize,
        )

        swizzled = rows % 128 == 0
        q, sf = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=swizzled)
        sf = sf.view(torch.uint8)
        sf = sf.reshape(-1) if swizzled else sf.reshape(rows, -1)
        q_all, sf_all = get_tp_group().all_gatherv([q.view(torch.uint8), sf], dim=0)
        if swizzled:
            # Scales of the tiles that hold the num_tokens rows (tile-major).
            sf_tiles = (num_tokens + 127) // 128
            tile = sf_all.numel() // (q_all.shape[0] // 128)
            scale = sf_all[: sf_tiles * tile]
        else:
            from flashinfer import block_scale_interleave

            scale = block_scale_interleave(sf_all[:num_tokens]).view(torch.uint8)
            scale = scale.reshape(-1)
        return QuantizedActivation(
            data=q_all[:num_tokens].view(torch.float8_e4m3fn),
            scale=scale,
            orig_dtype=x.dtype,
            orig_shape=torch.Size((num_tokens, x.shape[1])),
            quant_key=quant_key,
        )

    def _sp_quant_gather_key(self, num_tokens: int):
        """The in_proj's MXFP8 input key when this step's in_proj quantizes its
        input the way sp_all_gather_quantized does (FlashInfer CuTe-DSL MXFP8
        kernel, stock quantizer at these row counts), else None: other kernels,
        the fused in_proj + conv, the captured small-batch projection overlap."""
        if 0 < num_tokens <= self._projection_overlap_max_tokens:
            return None
        if self._conv_in_proj_on(num_tokens):
            return None
        key = self.__dict__.get("_sp_quant_gather_key_cache", False)
        if key is False:
            from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
                FlashInferCutedslMxfp8LinearKernel,
            )

            # compressed-tensors keeps the kernel on the layer's scheme, ModelOpt
            # on its quant method.
            layer = self.in_proj_qkvgfab
            method = getattr(layer, "scheme", None) or layer.quant_method
            kernel = getattr(method, "kernel", None)
            key = (
                kernel.input_quant_key()
                if type(kernel) is FlashInferCutedslMxfp8LinearKernel
                else None
            )
            self.__dict__["_sp_quant_gather_key_cache"] = key
        return key

    def _conv_in_proj_on(self, num_tokens: int) -> bool:
        """VLLM_KIMI_K3_PREFILL_KDA_CONV_IN_PROJ, a prefill-sized step and a
        layer whose fused in_proj + conv matches the stock pair bitwise on probe
        batches, decided on the first eager call (captures before that use the
        stock path). Whether a step runs the conv in the epilogue is the
        metadata builder's step gate."""
        on = self.__dict__.get("_conv_in_proj_ok", None)
        if on is None:
            if not envs.VLLM_KIMI_K3_PREFILL_KDA_CONV_IN_PROJ:
                on = False
            elif torch.cuda.is_current_stream_capturing():
                return False
            else:
                on = self._conv_in_proj_probe()
            self.__dict__["_conv_in_proj_ok"] = on
        if not on:
            return False
        from vllm.models.kimi_k3.nvidia.ops import k31_r2

        return num_tokens >= k31_r2.MIN_ROWS

    def _conv_in_proj(self, hidden_states) -> tuple[torch.Tensor, torch.Tensor]:
        """(in_proj output, conv planes [3, n, D * H]) of the fused kernel; with
        the step gate clear the output is the plain in_proj. `hidden_states`
        may be a QuantizedActivation (K31_PF_ATTNRES): its E4M3 data and
        swizzled scales are what the quantizer below would produce."""
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            mxfp8_e4m3_quantize,
        )
        from vllm.models.kimi_k3.nvidia.ops import k31_r2

        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
        )

        lin = self.in_proj_qkvgfab
        w = lin.weight
        w_nk = w.t() if w.shape[0] != k31_r2.N_INPROJ else w
        if isinstance(hidden_states, QuantizedActivation):
            # K31_PF_ATTNRES
            n = hidden_states.orig_shape[0]
            aq, asf = hidden_states.data, hidden_states.scale
            dt, dev = hidden_states.orig_dtype, hidden_states.data.device
        else:
            n = hidden_states.shape[0]
            aq, asf = mxfp8_e4m3_quantize(
                hidden_states.view(-1, k31_r2.K_INPROJ), is_sf_swizzled_layout=True
            )
            dt, dev = hidden_states.dtype, hidden_states.device
        out = torch.empty((n, k31_r2.N_INPROJ), dtype=dt, device=dev)
        planes = torch.empty((3, n, k31_r2.PLANE_W), dtype=dt, device=dev)
        k31_r2.in_proj(
            aq,
            asf,
            w_nk,
            lin.weight_scale,
            self.__dict__["_conv_in_proj_taps"],
            out,
            planes,
        )
        return out, planes

    def _conv_in_proj_probe(self) -> bool:
        from vllm.models.kimi_k3.nvidia.ops import k31_r2

        lin = self.in_proj_qkvgfab
        w = getattr(lin, "weight", None)
        w_nk = None
        if w is not None:
            w_nk = w.t() if w.shape[0] != k31_r2.N_INPROJ else w
        conv_w = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        if not (
            w_nk is not None
            and self.tp_size == 1
            and not self.in_proj_padding
            and w_nk.dtype == torch.float8_e4m3fn
            and tuple(w_nk.shape) == (k31_r2.N_INPROJ, k31_r2.K_INPROJ)
            and w_nk.is_contiguous()
            and hasattr(lin, "weight_scale")
            and 3 * self.local_projection_size == k31_r2.CONV_COLS
            and self.local_projection_size == k31_r2.PLANE_W
            and conv_w.dtype == torch.float32
            and conv_w.shape[1] == 4
        ):
            logger.info_once("Kimi K3 KDA fused in_proj + conv: not eligible")
            return False
        dev = w_nk.device
        cw = conv_w.float().contiguous()
        self.__dict__["_conv_in_proj_w"] = cw
        self.__dict__["_conv_in_proj_taps"] = k31_r2.interleave_taps(cw)
        flags = k31_r2.flags_buffer(dev)
        saved = flags.clone()
        dim = k31_r2.CONV_COLS
        ok = True
        try:
            gen = torch.Generator(device=dev).manual_seed(41)
            for qsl_list in ([0, 2, 131, 300], [0, 700, 701, 1500, 2048]):
                m, ns = qsl_list[-1], len(qsl_list) - 1
                qsl_cpu = torch.tensor(qsl_list, dtype=torch.int32)
                qsl = qsl_cpu.to(dev)
                # slot 0 is the null block, which the stock conv skips
                idx = torch.arange(1, ns + 1, dtype=torch.int32, device=dev)
                has_init = torch.arange(ns, device=dev) % 2 == 0
                x = torch.randn(m, k31_r2.K_INPROJ, device=dev, generator=gen)
                x = (x * 2).to(torch.bfloat16)
                if is_conv_state_dim_first():
                    state = torch.randn(ns + 1, dim, 3, device=dev, generator=gen)
                else:
                    state = torch.randn(ns + 1, 3, dim, device=dev, generator=gen)
                    state = state.transpose(-1, -2)
                ref = lin(x)[0]
                ref_state = state.clone()
                ref_planes = packed_causal_conv1d_fn(
                    ref[:, :dim],
                    conv_w,
                    None,
                    ref_state,
                    qsl,
                    idx,
                    has_init,
                    self.local_projection_size,
                )
                k31_r2.clear_step(dev)
                out, _ = self._conv_in_proj(x)
                ok = ok and torch.equal(out, ref)
                fix = k31_r2.set_step(qsl_cpu, dev)
                out, planes = self._conv_in_proj(x)
                k31_r2.fixup_planes(
                    planes, out[:, :dim], *fix, cw, state, qsl, idx, has_init
                )
                ok = (
                    ok
                    and torch.equal(planes, ref_planes)
                    and torch.equal(out[:, dim:], ref[:, dim:])
                    and torch.equal(state, ref_state)
                )
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Kimi K3 KDA fused in_proj + conv off: probe failed (%s: %s)",
                type(e).__name__,
                str(e)[:300],
            )
            ok = False
        finally:
            flags.copy_(saved)
        if not ok:
            logger.warning(
                "Kimi K3 KDA fused in_proj + conv off: output differs from the "
                "stock in_proj + conv"
            )
            return False
        logger.info_once(
            "Kimi K3 KDA layers: in_proj GEMM with the prefill conv in its "
            "epilogue in use (probe bitwise equal to the stock pair)"
        )
        return True

    def _recoverssm_verify(
        self,
        m: KimiK3KDAMetadata,
        mixed_qkv: torch.Tensor,
        raw_g: torch.Tensor,
        raw_beta: torch.Tensor,
        conv_weight: torch.Tensor,
        query_start_loc: torch.Tensor,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """RecoverSSM verify of the speculative requests: the short convolution
        and the KDA recurrence from each request's checkpoint, which is left
        unchanged. The verify records it writes let the commit after sampling
        fold the accepted tokens in (KimiK3KDAMetadata.commit_recoverssm_state).
        """
        num_tokens = mixed_qkv.shape[0]
        if out is None:
            out = mixed_qkv.new_empty(
                (1, num_tokens, self.local_num_heads, self.head_dim)
            )
        assert m.spec_state_indices_tensor is not None
        assert m.num_accepted_tokens is not None
        state_indices = m.spec_state_indices_tensor[: m.num_spec_decodes, 0]
        records = self.recoverssm_records
        assert records is not None
        conv_state, state = self.kv_cache[:2]
        if self.recoverssm_backend == "cute":
            assert self.recoverssm_verify is not None
            assert self.gate_lower_bound is not None
            if self.recoverssm_verify(
                mixed_qkv=mixed_qkv,
                raw_gate=raw_g[0].flatten(-2),
                raw_beta=raw_beta[0],
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                lower_bound=self.gate_lower_bound,
                state=state,
                records=records,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                num_accepted_tokens=m.num_accepted_tokens,
                conv_state=conv_state,
                conv_weight=conv_weight,
                out=out[0].flatten(-2),
            ):
                return out
            # The CuTe verify declined misaligned activations: a mixed batch's
            # speculative tokens can start at an odd row of a projection whose
            # rows are not 16-byte aligned (e.g. the beta of the projection
            # overlap path under graph capture). The Triton verify runs instead,
            # leaving the same conv state, records and SSM state.

        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_state,
            conv_weight,
            self.conv1d.bias,
            activation="silu",
            conv_state_indices=state_indices,
            num_accepted_tokens=m.num_accepted_tokens,
            query_start_loc=query_start_loc,
            max_query_len=self.spec_query_len,
            validate_data=False,
            out=torch.empty_like(mixed_qkv),
        )
        q, k, v = (
            rearrange(x, "n (h d) -> 1 n h d", d=self.head_dim)
            for x in mixed_qkv.split(self.local_projection_size, dim=-1)
        )
        return kda_recoverssm_verify(
            q=q,
            k=k,
            v=v,
            raw_g=raw_g,
            raw_beta=raw_beta,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=self.gate_lower_bound,
            checkpoint_state=state,
            records=records,
            query_start_loc=query_start_loc,
            state_indices=state_indices,
            spec_query_len=self.spec_query_len,
            out=out,
        )

    @eager_break_during_capture
    def _forward(
        self,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
        norm_quant_q: torch.Tensor | None = None,
        norm_quant_sf: torch.Tensor | None = None,
        conv_planes: torch.Tensor | None = None,
    ) -> None:
        """norm_quant_q / norm_quant_sf: E4M3 [n, H * D] uint8 and swizzled scale
        buffers that receive the MXFP8 quantization of the normalized output
        instead of core_attn_out (separate tensors: the capture break weak-refs
        only top-level tensor args). conv_planes: the [3, n, D * H] conv outputs
        of the fused in_proj (see _conv_in_proj)."""
        norm_quant_out = None
        if norm_quant_q is not None:
            norm_quant_out = (norm_quant_q, norm_quant_sf)
        fused = self._forward_impl(
            mixed_qkv, g1, g2, beta, core_attn_out, norm_quant_out, conv_planes
        )
        # K31_R2D_KFREE: this layer's scheduled kfree rows
        # back into the R2d regions after the stock forward.
        site = getattr(self, "_k31_mkdep_site", None)
        if site is not None:
            r2d = sys.modules.get("vllm.models.kimi_k3.nvidia.specialized_decode.runtime.r2d")
            if r2d is not None and r2d.KFREE and r2d.exact():
                md = get_forward_context().attn_metadata
                md = md.get(self.prefix) if isinstance(md, dict) else None
                if md is not None:
                    r2d.stock_layer_done(site, md)
        if norm_quant_out is not None and not fused:
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                mxfp8_e4m3_quantize,
            )

            q, sf = norm_quant_out
            qs, sfs = mxfp8_e4m3_quantize(
                core_attn_out.reshape(q.shape), is_sf_swizzled_layout=True
            )
            q.copy_(qs.view(torch.uint8))
            sfs = sfs.view(torch.uint8).flatten()
            sf[: sfs.numel()].copy_(sfs)

    def _forward_impl(
        self,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
        norm_quant_out: tuple[torch.Tensor, torch.Tensor] | None,
        conv_planes: torch.Tensor | None,
    ) -> bool:
        """Returns True when the fused o_norm + MXFP8 kernel wrote
        norm_quant_out; on every other path core_attn_out holds the normalized
        output."""
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        if attn_metadata_raw is None:
            return False

        from vllm.models.kimi_k3.nvidia.ops.third_party.kda import (
            chunk_kda_with_fused_gate,
            fused_recurrent_kda,
            fused_recurrent_kda_packed_decode,
        )

        assert isinstance(attn_metadata_raw, dict)
        attn_metadata_narrowed = attn_metadata_raw.get(self.prefix)
        if attn_metadata_narrowed is None:
            return False
        assert isinstance(attn_metadata_narrowed, KimiK3KDAMetadata)
        m = attn_metadata_narrowed
        # R2d (K31_MKDEP_R2D=1): this layer's resident node
        # shards back into the current owner pages before the stock forward.
        site = getattr(self, "_k31_mkdep_site", None)
        if site is not None:
            r2d = sys.modules.get("vllm.models.kimi_k3.nvidia.specialized_decode.runtime.r2d")
            if r2d is not None and r2d.exact():
                r2d.stock_layer(site, m)
        has_initial_state = m.has_initial_state
        non_spec_query_start_loc = m.non_spec_query_start_loc
        non_spec_state_indices_tensor = m.non_spec_state_indices_tensor
        spec_token_indx = m.spec_token_indx
        non_spec_token_indx = m.non_spec_token_indx
        spec_token_start = m.spec_token_start
        non_spec_token_start = m.non_spec_token_start
        spec_state_indices_tensor = m.spec_state_indices_tensor
        spec_query_start_loc = m.spec_query_start_loc
        num_accepted_tokens = m.num_accepted_tokens
        num_actual_tokens = m.num_actual_tokens
        checkpoint = m.checkpoint
        has_spec_decode = m.num_spec_decodes > 0
        mixed_qkv = mixed_qkv[:num_actual_tokens]
        g1 = g1[:, :num_actual_tokens]
        beta = beta[:, :num_actual_tokens]

        conv_state, recurrent_state = self.kv_cache[:2]
        # The convolution kernels consume (..., dim, width - 1).
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)

        if (
            self.kda_spec_decode_backend == "flashinfer"
            and has_spec_decode
            and m.num_prefills == 0
            and m.num_decodes == 0
        ):
            assert self.decode_conv1d_weight is not None
            assert self.decode_norm_weight is not None
            assert spec_state_indices_tensor is not None
            assert spec_query_start_loc is not None
            assert num_accepted_tokens is not None
            assert self.gate_lower_bound is not None
            # "Packed" is FlashInfer's name for the varlen T>1 speculative path.
            flashinfer_packed_fused_kda_decode(
                x=mixed_qkv,
                weight=self.decode_conv1d_weight,
                conv_state=conv_state,
                raw_gate=g1,
                raw_beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                state_indices=spec_state_indices_tensor,
                query_start_loc=spec_query_start_loc,
                num_accepted_tokens=num_accepted_tokens,
                state=recurrent_state,
                output_gate=g2[:num_actual_tokens],
                norm_weight=self.decode_norm_weight,
                lower_bound=self.gate_lower_bound,
                norm_eps=self.o_norm.eps,
                output=core_attn_out[:, :num_actual_tokens],
            )
            return False

        if (
            self.kda_decode_backend != "triton"
            and self.decode_conv1d_weight is not None
            and self.decode_norm_weight is not None
            and not has_spec_decode
            and m.num_prefills == 0
            and m.num_decodes > 0
        ):
            assert non_spec_state_indices_tensor is not None
            state_indices = non_spec_state_indices_tensor[:num_actual_tokens]
            if self.kda_decode_backend == "flashinfer":
                flashinfer_fused_kda_decode(
                    x=mixed_qkv,
                    weight=self.decode_conv1d_weight,
                    conv_state=conv_state,
                    raw_gate=g1,
                    raw_beta=beta,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    state_indices=state_indices,
                    state=recurrent_state,
                    output_gate=g2[:num_actual_tokens],
                    norm_weight=self.decode_norm_weight,
                    lower_bound=self.gate_lower_bound,
                    norm_eps=self.o_norm.eps,
                    output=core_attn_out[:, :num_actual_tokens],
                )
            else:
                ops.fused_kda_decode(
                    x=mixed_qkv,
                    weight=self.decode_conv1d_weight,
                    bias=self.conv1d.bias,
                    conv_state=conv_state,
                    raw_g=g1,
                    raw_beta=beta,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    state_indices=state_indices,
                    state=recurrent_state,
                    out=core_attn_out[:, :num_actual_tokens],
                    lower_bound=self.gate_lower_bound,
                    output_gate=g2[:num_actual_tokens],
                    norm_weight=self.decode_norm_weight,
                    norm_eps=self.o_norm.eps,
                )
            return False

        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        q_conv_weight, k_conv_weight, v_conv_weight = conv_weights.split(
            self.local_projection_size, dim=0
        )
        q_conv_state, k_conv_state, v_conv_state = conv_state.split(
            self.local_projection_size, dim=-2
        )

        # Separate multi-query speculative tokens from prefill/plain decode.
        if has_spec_decode:
            if m.num_prefills == 0 and m.num_decodes == 0:
                mixed_qkv_spec = mixed_qkv
                g1_spec, beta_spec = g1, beta
                mixed_qkv_ns = g1_ns = beta_ns = None
            elif spec_token_start is not None:
                assert non_spec_token_start is not None
                spec_end = spec_token_start + m.num_spec_decode_tokens
                non_spec_end = (
                    non_spec_token_start + m.num_prefill_tokens + m.num_decode_tokens
                )
                spec_slice = slice(spec_token_start, spec_end)
                non_spec_slice = slice(non_spec_token_start, non_spec_end)
                mixed_qkv_spec = mixed_qkv[spec_slice]
                g1_spec, beta_spec = g1[:, spec_slice], beta[:, spec_slice]
                mixed_qkv_ns = mixed_qkv[non_spec_slice]
                g1_ns, beta_ns = g1[:, non_spec_slice], beta[:, non_spec_slice]
            else:
                assert spec_token_indx is not None
                assert non_spec_token_indx is not None
                mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
                g1_spec = g1.index_select(1, spec_token_indx)
                beta_spec = beta.index_select(1, spec_token_indx)
                mixed_qkv_ns = mixed_qkv.index_select(0, non_spec_token_indx)
                g1_ns = g1.index_select(1, non_spec_token_indx)
                beta_ns = beta.index_select(1, non_spec_token_indx)
        else:
            mixed_qkv_spec = g1_spec = beta_spec = None
            mixed_qkv_ns, g1_ns, beta_ns = mixed_qkv, g1, beta

        # Spec-decode multi-query path.
        core_attn_out_spec = None
        if has_spec_decode:
            assert spec_state_indices_tensor is not None
            assert spec_query_start_loc is not None
            spec_cu_seqlens = spec_query_start_loc[: m.num_spec_decodes + 1]
            spec_out = (
                core_attn_out[:, : mixed_qkv_spec.shape[0]]
                if m.num_prefills == 0 and m.num_decodes == 0
                else None
            )
            if spec_token_start is not None:
                spec_out = core_attn_out[:, spec_slice]
            # KFREE4 d1 (K31_R2D_KFREE_SCRATCH < request
            # slots): kfree rows run in scratch waves on this stock step.
            r2d_w = None
            if site is not None:
                r2d_w = sys.modules.get("vllm.models.kimi_k3.nvidia.specialized_decode.runtime.r2d")
                if r2d_w is not None and not (r2d_w.KFREE and r2d_w.kf_waves_on()):
                    r2d_w = None
            if self.use_recoverssm and r2d_w is not None:
                core_attn_out_spec = r2d_w.kf_wave_verify(
                    self,
                    site,
                    m,
                    mixed_qkv_spec,
                    g1_spec,
                    beta_spec,
                    conv_weights,
                    spec_cu_seqlens,
                    spec_out,
                )
            elif self.use_recoverssm:
                core_attn_out_spec = self._recoverssm_verify(
                    m,
                    mixed_qkv_spec,
                    g1_spec,
                    beta_spec,
                    conv_weights,
                    spec_cu_seqlens,
                    spec_out,
                )
            else:
                mixed_qkv_spec = causal_conv1d_update(
                    mixed_qkv_spec,
                    conv_state,
                    conv_weights,
                    self.conv1d.bias,
                    activation="silu",
                    conv_state_indices=spec_state_indices_tensor[:, 0][
                        : m.num_spec_decodes
                    ],
                    num_accepted_tokens=num_accepted_tokens,
                    query_start_loc=spec_query_start_loc,
                    max_query_len=spec_state_indices_tensor.size(-1),
                    validate_data=False,
                    out=torch.empty_like(mixed_qkv_spec),
                )
                q_spec, k_spec, v_spec = (
                    rearrange(x, "n (h d) -> 1 n h d", d=self.head_dim)
                    for x in mixed_qkv_spec.split(self.local_projection_size, dim=-1)
                )
                core_attn_out_spec, _ = fused_recurrent_kda(
                    q=q_spec,
                    k=k_spec,
                    v=v_spec,
                    raw_g=g1_spec,
                    raw_beta=beta_spec,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    lower_bound=self.gate_lower_bound,
                    initial_state=recurrent_state,
                    cu_seqlens=spec_cu_seqlens,
                    ssm_state_indices=spec_state_indices_tensor,
                    num_accepted_tokens=num_accepted_tokens,
                    out=spec_out,
                )

        # Prefill or plain-decode path.
        core_attn_out_non_spec = None
        if mixed_qkv_ns is not None:
            assert g1_ns is not None and beta_ns is not None
            non_spec_out = None
            if non_spec_token_start is not None:
                non_spec_out = core_attn_out[:, non_spec_slice]
            if m.num_prefills > 0:
                q_ns, k_ns, v_ns = mixed_qkv_ns.split(
                    self.local_projection_size, dim=-1
                )

                # Separate convolution calls accept row-strided packed inputs
                # and produce dense Q/K/V without an additional V copy.
                def _prefill_conv(
                    x: torch.Tensor,
                    state: torch.Tensor,
                    weight: torch.Tensor,
                ) -> torch.Tensor:
                    return causal_conv1d_fn(
                        x.transpose(0, 1),
                        weight,
                        None,
                        activation="silu",
                        conv_states=state,
                        has_initial_state=has_initial_state,
                        cache_indices=non_spec_state_indices_tensor,
                        query_start_loc=non_spec_query_start_loc,
                        metadata=m,
                    ).transpose(0, 1)

                if (
                    conv_planes is not None
                    and m.conv_in_proj_fixup is not None
                    and has_initial_state is not None
                    and non_spec_query_start_loc is not None
                    and non_spec_state_indices_tensor is not None
                ):
                    # The in_proj epilogue ran the conv on all but the FIXUP
                    # rows; compute those from the raw rows and the old conv
                    # state, then write the new conv states.
                    from vllm.models.kimi_k3.nvidia.ops import k31_r2

                    n_ns = mixed_qkv_ns.shape[0]
                    k31_r2.fixup_planes(
                        conv_planes,
                        mixed_qkv_ns,
                        *m.conv_in_proj_fixup,
                        self.__dict__["_conv_in_proj_w"],
                        conv_state,
                        non_spec_query_start_loc,
                        non_spec_state_indices_tensor,
                        has_initial_state,
                    )
                    q_ns, k_ns, v_ns = conv_planes[:, :n_ns].unbind(0)
                elif (
                    has_initial_state is not None
                    and non_spec_query_start_loc is not None
                    and non_spec_state_indices_tensor is not None
                    and packed_causal_conv1d_supported(
                        mixed_qkv_ns,
                        conv_weights,
                        conv_state,
                        self.local_projection_size,
                    )
                ):
                    # One launch over the packed Q|K|V columns: no FP32 copies of
                    # the inputs, same FP32 math and conv state as the stock calls.
                    q_ns, k_ns, v_ns = packed_causal_conv1d_fn(
                        mixed_qkv_ns,
                        conv_weights,
                        None,
                        conv_state,
                        non_spec_query_start_loc,
                        non_spec_state_indices_tensor,
                        has_initial_state,
                        self.local_projection_size,
                    ).unbind(0)
                else:
                    q_ns = _prefill_conv(q_ns, q_conv_state, q_conv_weight)
                    k_ns = _prefill_conv(k_ns, k_conv_state, k_conv_weight)
                    v_ns = _prefill_conv(v_ns, v_conv_state, v_conv_weight)
                q_ns, k_ns, v_ns = (
                    rearrange(x, "n (h d) -> 1 n h d", d=self.head_dim)
                    for x in (q_ns, k_ns, v_ns)
                )

                assert non_spec_state_indices_tensor is not None
                assert has_initial_state is not None
                initial_state = gather_initial_states(
                    recurrent_state,
                    non_spec_state_indices_tensor,
                    has_initial_state,
                )
                if self.kda_prefill_backend == "flashkda":
                    assert self.gate_lower_bound is not None
                    assert self._flashkda_buffer_specs is not None
                    workspace_out, final_state, checkpoint_state, workspace = (
                        current_workspace_manager().get_simultaneous(
                            *self._flashkda_buffer_specs
                        )
                    )
                    flashkda_out = (
                        workspace_out if has_spec_decode else core_attn_out
                    )[:, : q_ns.shape[1]]
                    if non_spec_out is not None:
                        flashkda_out = non_spec_out
                    use_flashinfer = self._use_flashinfer_fp32_prefill(
                        q_ns.shape[1], initial_state.shape[0]
                    )
                    flashinfer_checkpoint = None
                    if use_flashinfer and checkpoint is not None:
                        flashinfer_checkpoint = _flashinfer_kda_checkpoint_args(
                            checkpoint, q_ns.device
                        )
                        use_flashinfer = flashinfer_checkpoint is not None
                    if use_flashinfer:
                        assert non_spec_query_start_loc is not None
                        num_sequences = initial_state.shape[0]
                        if checkpoint is not None:
                            assert checkpoint.checkpoint_offsets.shape == (
                                num_sequences,
                            )
                            checkpoint_state = checkpoint_state[:num_sequences]
                        prefill_cu_seqlens = m.flashinfer_prefill_query_start_loc
                        if prefill_cu_seqlens is None:
                            prefill_cu_seqlens = non_spec_query_start_loc.to(
                                torch.int64
                            )
                        plan = m.flashinfer_persistent_plan
                        if (
                            plan is not None
                            and checkpoint is None
                            and envs.VLLM_KIMI_K3_FLASHINFER_KDA_PERSISTENT
                        ):
                            _flashinfer_fp32_kda_prefill_persistent(
                                q=q_ns,
                                k=k_ns,
                                v=v_ns,
                                g=g1_ns,
                                beta=beta_ns,
                                A_log=self.A_log,
                                dt_bias=self.dt_bias,
                                lower_bound=self.gate_lower_bound,
                                state=initial_state,
                                out=flashkda_out,
                                plan=plan,
                            )
                        else:
                            _flashinfer_fp32_kda_prefill(
                                q=q_ns,
                                k=k_ns,
                                v=v_ns,
                                g=g1_ns,
                                beta=beta_ns,
                                A_log=self.A_log,
                                dt_bias=self.dt_bias,
                                lower_bound=self.gate_lower_bound,
                                state=initial_state,
                                cu_seqlens=prefill_cu_seqlens,
                                out=flashkda_out,
                                checkpoint_state=(
                                    checkpoint_state
                                    if flashinfer_checkpoint is not None
                                    else None
                                ),
                                checkpoint_args=flashinfer_checkpoint,
                            )
                        core_attn_out_non_spec = flashkda_out
                        # The kernel advanced the gathered states in place.
                        last_recurrent_state = initial_state
                        if checkpoint is not None:
                            assert self._checkpoint_exporter is not None
                            self._checkpoint_exporter.export(
                                checkpoint,
                                raw_qkv=mixed_qkv_ns,
                                conv_state=conv_state,
                                recurrent_checkpoint=checkpoint_state,
                                recurrent_state=recurrent_state,
                                cu_seqlens=non_spec_query_start_loc,
                            )
                    elif checkpoint is not None:
                        assert non_spec_query_start_loc is not None
                        num_sequences = initial_state.shape[0]
                        assert checkpoint.checkpoint_offsets.shape == (num_sequences,)
                        final_state = final_state[:num_sequences]
                        checkpoint_state = checkpoint_state[:num_sequences]
                        checkpoint_offsets = checkpoint.checkpoint_offsets
                        _flashkda_prefill(
                            q=q_ns,
                            k=k_ns,
                            v=v_ns,
                            g=g1_ns,
                            beta=beta_ns,
                            A_log=self.A_log,
                            dt_bias=self.dt_bias,
                            lower_bound=self.gate_lower_bound,
                            initial_state=initial_state,
                            cu_seqlens=non_spec_query_start_loc,
                            out=flashkda_out,
                            final_state=final_state,
                            workspace=workspace,
                            checkpoint_state=checkpoint_state,
                            checkpoint_offsets=checkpoint_offsets,
                        )
                        core_attn_out_non_spec = flashkda_out
                        last_recurrent_state = final_state
                        assert self._checkpoint_exporter is not None
                        self._checkpoint_exporter.export(
                            checkpoint,
                            raw_qkv=mixed_qkv_ns,
                            conv_state=conv_state,
                            recurrent_checkpoint=checkpoint_state,
                            recurrent_state=recurrent_state,
                            cu_seqlens=non_spec_query_start_loc,
                        )
                    else:
                        (
                            core_attn_out_non_spec,
                            last_recurrent_state,
                        ) = _flashkda_prefill(
                            q=q_ns,
                            k=k_ns,
                            v=v_ns,
                            g=g1_ns,
                            beta=beta_ns,
                            A_log=self.A_log,
                            dt_bias=self.dt_bias,
                            lower_bound=self.gate_lower_bound,
                            initial_state=initial_state,
                            cu_seqlens=non_spec_query_start_loc,
                            out=flashkda_out,
                            final_state=final_state[: initial_state.shape[0]],
                            workspace=workspace,
                        )
                elif self.kda_prefill_backend == "flashinfer":
                    assert self.gate_lower_bound is not None
                    assert m.flashinfer_prefill_query_start_loc is not None
                    if q_ns.shape[1] > initial_state.shape[0]:
                        assert m.flashinfer_prefill_seq_order is not None
                    need_workspace_out = non_spec_out is None and has_spec_decode
                    flashinfer_out = (
                        core_attn_out[:, : q_ns.shape[1]]
                        if non_spec_out is None
                        else non_spec_out
                    )
                    plan = (
                        m.flashinfer_checkpoint_plan if checkpoint is not None else None
                    )
                    state_checkpoints = None
                    if need_workspace_out or checkpoint is not None:
                        assert self._flashinfer_buffer_specs is not None
                        bufs = current_workspace_manager().get_simultaneous(
                            *self._flashinfer_buffer_specs
                        )
                        if need_workspace_out:
                            flashinfer_out = bufs[0][:, : q_ns.shape[1]]
                        if checkpoint is not None:
                            assert plan is not None and plan.slots is not None
                            state_checkpoints = bufs[1][: plan.num_checkpoints]
                    (
                        core_attn_out_non_spec,
                        last_recurrent_state,
                    ) = _flashinfer_kda_prefill(
                        q=q_ns,
                        k=k_ns,
                        v=v_ns,
                        raw_g=g1_ns,
                        raw_beta=beta_ns,
                        A_log=self.A_log,
                        dt_bias=self.dt_bias,
                        lower_bound=self.gate_lower_bound,
                        initial_state=initial_state,
                        cu_seqlens=m.flashinfer_prefill_query_start_loc,
                        out=flashinfer_out,
                        seq_order=m.flashinfer_prefill_seq_order,
                        state_checkpoints=state_checkpoints,
                        checkpoint_cu_starts=(
                            plan.cu_starts if plan is not None else None
                        ),
                        checkpoint_every_n_tokens=(
                            plan.every_n_tokens if plan is not None else 0
                        ),
                        checkpoint_state_indices=(
                            plan.slots if plan is not None else None
                        ),
                    )
                    if checkpoint is not None:
                        assert self._checkpoint_exporter is not None
                        assert non_spec_query_start_loc is not None and plan is not None
                        self._checkpoint_exporter.export(
                            checkpoint,
                            raw_qkv=mixed_qkv_ns,
                            conv_state=conv_state,
                            recurrent_checkpoint=state_checkpoints,
                            recurrent_state=recurrent_state,
                            cu_seqlens=non_spec_query_start_loc,
                            recurrent_rows=plan.rows,
                        )
                else:
                    checkpoint_state, checkpoint_offsets = (
                        get_triton_kda_checkpoint_buffer(
                            checkpoint,
                            self._triton_checkpoint_spec,
                            initial_state.shape[0],
                        )
                    )
                    (
                        core_attn_out_non_spec,
                        last_recurrent_state,
                    ) = chunk_kda_with_fused_gate(
                        q=q_ns,
                        k=k_ns,
                        v=v_ns,
                        raw_g=g1_ns,
                        raw_beta=beta_ns,
                        A_log=self.A_log,
                        g_bias=self.dt_bias,
                        lower_bound=self.gate_lower_bound,
                        initial_state=initial_state,
                        output_final_state=True,
                        use_qk_l2norm_in_kernel=True,
                        cu_seqlens=non_spec_query_start_loc,
                        out=non_spec_out,
                        checkpoint_state=checkpoint_state,
                        checkpoint_offsets=checkpoint_offsets,
                    )
                    if checkpoint is not None:
                        assert self._checkpoint_exporter is not None
                        self._checkpoint_exporter.export(
                            checkpoint,
                            raw_qkv=mixed_qkv_ns,
                            conv_state=conv_state,
                            recurrent_checkpoint=checkpoint_state,
                            recurrent_state=recurrent_state,
                            cu_seqlens=non_spec_query_start_loc,
                        )
                scatter_states(
                    recurrent_state,
                    last_recurrent_state,
                    non_spec_state_indices_tensor,
                )
            else:
                # Pure non-speculative decode.
                assert non_spec_state_indices_tensor is not None
                decode_conv_indices = non_spec_state_indices_tensor[
                    : mixed_qkv_ns.size(0)
                ]
                packed_conv_out = torch.empty_like(mixed_qkv_ns)
                mixed_qkv_ns = causal_conv1d_update(
                    mixed_qkv_ns,
                    conv_state,
                    conv_weights,
                    self.conv1d.bias,
                    activation="silu",
                    conv_state_indices=decode_conv_indices,
                    validate_data=True,
                    out=packed_conv_out,
                )
                (
                    core_attn_out_non_spec,
                    _,
                ) = fused_recurrent_kda_packed_decode(
                    mixed_qkv=mixed_qkv_ns,
                    raw_g=g1_ns,
                    raw_beta=beta_ns,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    lower_bound=self.gate_lower_bound,
                    initial_state=recurrent_state,
                    state_indices=decode_conv_indices,
                    out=non_spec_out,
                )

        # Restore the scheduler's original token order for mixed batches.
        if core_attn_out_spec is not None and core_attn_out_non_spec is not None:
            if spec_token_start is None:
                assert spec_token_indx is not None
                assert non_spec_token_indx is not None
                core_attn_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
                core_attn_out.index_copy_(
                    1, non_spec_token_indx, core_attn_out_non_spec
                )
        elif core_attn_out_non_spec is not None:
            if (
                self.kda_prefill_backend not in ("flashkda", "flashinfer")
                or m.num_prefills == 0
            ):
                # TODO: decode kernels write directly to core_attn_out
                core_attn_out[0, :num_actual_tokens] = core_attn_out_non_spec[
                    0, :num_actual_tokens
                ]
        else:
            assert core_attn_out_spec is not None
        if norm_quant_out is not None:
            from vllm.models.kimi_k3.nvidia.ops import k31_gnq

            if k31_gnq.supported(core_attn_out, g2):
                k31_gnq.gnorm_mxfp8(
                    core_attn_out,
                    g2,
                    self.__dict__["_norm_quant_weight"],
                    self.o_norm.eps,
                    out=norm_quant_out,
                )
                return True
        # Triton normalizes in place, so this is a self-copy with no device
        # work. Keep it for the out-of-place native implementation.
        core_attn_out.copy_(self.o_norm(core_attn_out, g2))
        return False
