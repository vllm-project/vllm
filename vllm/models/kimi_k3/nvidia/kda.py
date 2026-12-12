# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from typing import Any, Literal

import torch
from einops import rearrange
from torch import nn
from torch.nn.parameter import Parameter

from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.config.mamba import KDA_PREFILL_CORES
from vllm.distributed import divide, get_tensor_model_parallel_rank
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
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
from vllm.models.kimi_k3.nvidia.mxfp8 import selected as mxfp8_selected
from vllm.models.kimi_k3.nvidia.ops import kda_conv, kda_norm, kda_segscan, prefill_glue
from vllm.models.kimi_k3.nvidia.ops.kda_conv import (
    packed_causal_conv1d_fn,
    packed_causal_conv1d_supported,
)
from vllm.models.kimi_k3.nvidia.ops.mxfp8_act import Mxfp8Buffer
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
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

logger = init_logger(__name__)

_KDA_GATE_LOGBOUND_MIN = -5.0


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


def frost_out_feeds_o_norm(
    flashkda_out: torch.Tensor,
    core_attn_out: torch.Tensor | None,
    frost_out: torch.Tensor,
    o_mxfp8: Mxfp8Buffer | None,
) -> bool:
    """Whether a FROST prefill output may skip its copy into `core_attn_out`:
    only on a pure prefill step (the output covers all of `core_attn_out`)
    whose gated o_norm is the MXFP8 prefill kernel, the one o_norm that reads
    the FROST output (`o_norm_mxfp8(prefill_core_out)`). Every other o_norm
    (the in-place `kda_norm.rmsnorm_gated_` that runs when o_proj takes a BF16
    tensor, e.g. the TP fused GEMM-AR o_proj) normalizes `core_attn_out`
    itself, so the output must land there first."""
    return (
        o_mxfp8 is not None
        and core_attn_out is not None
        and flashkda_out.data_ptr() == core_attn_out.data_ptr()
        and frost_out.shape[1] == core_attn_out.shape[1]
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
    split_build: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    # FlashKDA hardcodes dense Q/K/V/G strides. Beta may be row-strided because
    # FlashKDA materializes its transposed [H, T] layout internally.
    # TODO: Teach FlashKDA to consume beta in [T, H] layout directly instead
    # of transposing it to contiguous [H, T] storage internally.
    if split_build and kda_segscan.narrow_vsplit_fits(
        q.shape[2], cu_seqlens.shape[0] - 1, q.shape[-1], q.device
    ):
        # The in-tree FlashKDA build (ops/flashkda_split, shared with the
        # segment-parallel prefill) splits the recurrence over 16- or 32-value-
        # column slices when that grid is resident in one wave: the same
        # per-column arithmetic as stock, and an fp32 state crosses the kernel
        # through bf16 as stock (bitwise); 1.2-1.3x faster at the C256 TP8
        # shapes, 1.1x at C512 TP4 (5 x 3480: 165 -> 147 us).
        kda_segscan.load_extension()
        op = torch.ops.k3_flashkda_split.fwd
    else:
        import vllm._flashkda_C  # noqa: F401

        op = torch.ops._flashkda_C.fwd
    op(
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


def resolve_kda_prefill_cores(
    vllm_config: VllmConfig,
    kda_prefill_backend: str,
    head_dim: int,
    specialized_prefill: bool,
) -> tuple[frozenset[str], bool]:
    """The KDA prefill cores this layer may run beside FlashKDA, and whether the
    choice is explicit.

    - `MambaConfig.prefill_backend` names one (`cudnn_frost`, `kda_persistent`,
      `flashkda_segscan`): that core, explicitly (a core that cannot run here
      then raises at layer init).
    - Otherwise, with the Kimi K3 `sm107_specialized` prefill backend selected,
      all three on an instance that prefills (`kda_segscan.wanted`), each kept
      where it can run and chosen per step by shape.
    - Otherwise none: the stock KDA prefill.

    All of them run on the FlashKDA path (`kda_prefill_backend` flashkda, head
    dim 128)."""
    requested = vllm_config.mamba_config.prefill_backend
    explicit = requested in KDA_PREFILL_CORES
    if not explicit and not specialized_prefill:
        return frozenset(), False
    if kda_prefill_backend != "flashkda" or head_dim != 128:
        if explicit:
            raise ValueError(
                f"--mamba-prefill-backend {requested.value} runs on the FlashKDA "
                "KDA prefill (CUDA SM10x, bfloat16, head_dim 128, bounded gate); "
                f"this layer resolved the '{kda_prefill_backend}' KDA prefill "
                f"backend with head_dim {head_dim}."
            )
        return frozenset(), False
    if explicit:
        return frozenset({requested.value}), True
    if not kda_segscan.wanted(vllm_config):
        return frozenset(), False
    return frozenset(c.value for c in KDA_PREFILL_CORES), False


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

    # GEMM-AR o_proj: False hands back a view of the GEMM-AR workspace (no
    # copy; bitwise). Set by the decoder layer, which then copies the output only
    # where it keeps it past the next GEMM-AR (model.gemm_ar_alias_out).
    gemm_ar_copy_out = True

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
        # The deferred-verify state protocol (ops/kda_records.py): set by the
        # specialized decode when its verify kernels store records (an FP32 state).
        # The stock verify then reads and writes the record format and the align
        # copies fold (vllm/v1/worker/mamba_utils.py record_state_heads).
        self.state_records = False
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
        # sm107_specialized prefill: the prefill short convolutions, the
        # recurrent-state write-back and the output gate norm run their bitwise
        # twins (ops/kda_conv.py, prefill_glue.write_state_rows, ops/kda_norm.py)
        # wherever they apply, and the KDA prefill cores run beside FlashKDA
        # (`_init_kda_prefill_cores`); otherwise the stock kernels.
        self.specialized_prefill = prefill_glue.selected(vllm_config)
        # sm107_specialized (prefill or decode) with an online-MXFP8 o_proj: the
        # output gate norm writes o_proj's MXFP8 input (`_o_norm_mxfp8`).
        self._mxfp8_producers = mxfp8_selected(vllm_config)
        self._o_norm_mxfp8_ok: bool | None = None
        # sm107_specialized prefill workers: the q|k|v in_proj GEMM with the conv
        # in its epilogue (specialized_prefill.kda_conv_in_proj, set after
        # weight loading).
        self._prefill_conv_in_proj: Any = None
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
        # KDA prefill cores beside FlashKDA (`resolve_kda_prefill_cores`): the
        # segment-parallel buffers, the split FlashKDA build, cuDNN FROST and
        # the persistent CuTe DSL core. Each is on only where it can run.
        self._segscan_bufs: kda_segscan.SegBuffers | None = None
        self._flashkda_split = False
        self._frost = False
        self._kda_persistent = False
        if kda_prefill_checkpoint_alignment(self.kda_prefill_backend) is not None:
            self._checkpoint_exporter = FlashKDAPrefillCheckpointExporter(
                state_len=self.conv_size - 1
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
            self._init_kda_prefill_cores(vllm_config, T, N)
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

    def _init_kda_prefill_cores(self, vllm_config: VllmConfig, T: int, N: int) -> None:
        """Set up the KDA prefill cores `resolve_kda_prefill_cores` picks; every
        one of them keeps FlashKDA's checkpoint alignment and exports."""
        cores, explicit = resolve_kda_prefill_cores(
            vllm_config,
            self.kda_prefill_backend,
            self.head_dim,
            self.specialized_prefill,
        )
        if not cores:
            return
        device = torch.device("cuda", torch.accelerator.current_device_index())
        H = self.local_num_heads
        fp32_state = self.get_state_dtype()[1] == torch.float32
        if "flashkda_segscan" in cores:
            self._flashkda_split = True
            # Segment-parallel prefill buffers, shared by every KDA layer and
            # allocated before the memory profile (also builds the extension).
            self._segscan_bufs = kda_segscan.init_buffers(T, H, device, N)
            if self._segscan_bufs is None:
                logger.info_once(
                    "KDA segment-parallel prefill: no segment plan fits %d heads "
                    "on this GPU; FlashKDA runs every prefill.",
                    H,
                )
        if "cudnn_frost" not in cores and "kda_persistent" not in cores:
            return
        from vllm.models.kimi_k3.nvidia.specialized_prefill import (
            kda as specialized_prefill_kda,
        )

        if "cudnn_frost" in cores:
            if explicit:
                if not fp32_state:
                    raise ValueError(
                        "--mamba-prefill-backend cudnn_frost needs an FP32 KDA "
                        "recurrent state."
                    )
                specialized_prefill_kda.require_frost(device)
                self._frost = True
            elif fp32_state:
                self._frost = specialized_prefill_kda.frost_available(device)
                if not self._frost:
                    logger.warning_once(
                        "Kimi K3 specialized prefill: cuDNN FROST KDA prefill is "
                        "unavailable (needs nvidia-cudnn-frontend >= 1.33); "
                        "those prefills run FlashKDA."
                    )
        if "kda_persistent" in cores:
            supported = fp32_state and specialized_prefill_kda.persistent_supported(
                device, self.gate_lower_bound
            )
            if explicit and not supported:
                raise ValueError(
                    "--mamba-prefill-backend kda_persistent needs an SM10x GPU, "
                    "the CuTe DSL (nvidia-cutlass-dsl), an FP32 KDA recurrent "
                    "state and a gate lower bound in [-5, 0); got "
                    f"{self.gate_lower_bound}."
                )
            self._kda_persistent = supported
            if supported:
                assert self.gate_lower_bound is not None
                specialized_prefill_kda.warm_persistent(
                    H, device, self.gate_lower_bound
                )

    def get_cache_checkpoint_alignment(self) -> int | None:
        return kda_prefill_checkpoint_alignment(self.kda_prefill_backend)

    def forward(
        self,
        hidden_states: "torch.Tensor | QuantizedActivation",
        positions: torch.Tensor,
        resid_prefix: tuple[torch.Tensor, bool] | None = None,
    ) -> torch.Tensor:
        # A QuantizedActivation is in_proj's MXFP8 input written by the
        # sm107_specialized prefill AttnRes (specialized_prefill.attn_res_*).
        # resid_prefix (prefill AttnRes dataflow C, attn_res_resid): (prefix,
        # add): the o_proj adds its output into the AttnRes prefix (add) or
        # stores it as the new prefix, and returns the prefix.
        qa = hidden_states if isinstance(hidden_states, QuantizedActivation) else None
        act_dtype = qa.orig_dtype if qa is not None else hidden_states.dtype
        act_device = qa.data.device if qa is not None else hidden_states.device
        num_tokens = qa.data.size(0) if qa is not None else hidden_states.size(0)
        projection_events = self._projection_events
        projection_aux_stream = self._projection_aux_stream
        checkpoint_rows = None
        deferred_qa = None
        conv_in_proj = self._prefill_conv_in_proj
        if (
            qa is None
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
        elif (
            qa is not None
            and conv_in_proj is not None
            and conv_in_proj.defer_to_break(qa)
        ):
            from vllm.models.kimi_k3.nvidia.specialized_prefill.kda_conv_in_proj import (  # noqa: E501
                contiguous_rows,
            )

            # Breakable (piecewise) capture: the q|k|v rows (fused GEMM + conv,
            # or the stock rows + conv) run in the eager _forward break, which
            # reads this step's metadata at replay.
            deferred_qa = qa
            mixed_qkv = None
            projected_rest = conv_in_proj.rest(qa)
            g_proj_states, f_a, beta = projected_rest.split(
                [self.local_projection_size, self.head_dim, self.local_num_heads],
                dim=-1,
            )[:3]
            beta = contiguous_rows(beta)
            g1 = self.f_b_proj(f_a)[0]
        elif (
            qa is not None
            and conv_in_proj is not None
            and (fused := conv_in_proj.fused(qa)) is not None
        ):
            from vllm.models.kimi_k3.nvidia.specialized_prefill.kda_conv_in_proj import (  # noqa: E501
                contiguous_rows,
            )

            # (3, T, P) q|k|v planes after conv + SiLU; _forward skips the conv.
            mixed_qkv, projected_rest, checkpoint_rows = fused
            g_proj_states, f_a, beta = projected_rest.split(
                [self.local_projection_size, self.head_dim, self.local_num_heads],
                dim=-1,
            )[:3]
            beta = contiguous_rows(beta)
            g1 = self.f_b_proj(f_a)[0]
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
        # sm107_specialized with an online-MXFP8 o_proj: the output gate norm
        # writes o_proj's MXFP8 input (preallocated here: _forward breaks the
        # CUDA graph capture).
        o_mxfp8 = None
        if self._o_norm_mxfp8(core_attn_out, g2):
            o_mxfp8 = Mxfp8Buffer(
                num_tokens,
                self.local_num_heads * self.head_dim,
                act_device,
                act_dtype,
            )
        self._forward(
            mixed_qkv=mixed_qkv,
            g1=g1,
            g2=g2,
            beta=beta,
            core_attn_out=core_attn_out,
            o_mxfp8=o_mxfp8,
            checkpoint_rows=checkpoint_rows,
            deferred_qa=deferred_qa,
        )
        if resid_prefix is not None:
            from vllm.models.kimi_k3.nvidia.specialized_prefill import (
                attn_res_resid,
            )

            gemm = attn_res_resid.gemm_for(self.o_proj)
            if o_mxfp8 is None or gemm is None:
                raise RuntimeError(
                    "KDA o_proj: the AttnRes prefix producer needs the MXFP8 o_proj "
                    "input and an attn_res_resid GEMM"
                )
            prefix, add = resid_prefix
            act = o_mxfp8.activation()
            if add:
                return gemm.add_into(act, prefix)
            return gemm.store_into(act, prefix)
        if o_mxfp8 is not None:
            return self.o_proj(o_mxfp8.activation())[0]
        core_attn_out = rearrange(core_attn_out, "1 n h d -> n (h d)")
        if self.gemm_rs_ar is not None and self.gemm_rs_ar.should_run(core_attn_out):
            return self.gemm_rs_ar.apply(
                core_attn_out, self.o_proj, copy_out=self.gemm_ar_copy_out
            )
        return self.o_proj(core_attn_out)[0]

    def resid_capable(self) -> bool:
        """The o_proj can add its output into the prefill AttnRes prefix
        (forward(resid_prefix=...), specialized_prefill.attn_res_resid)."""
        cap = getattr(self, "_resid_capable", None)
        if cap is None:
            from vllm.models.kimi_k3.nvidia.mxfp8 import takes_mxfp8_activation
            from vllm.models.kimi_k3.nvidia.specialized_prefill import (
                attn_res_resid,
            )

            cap = self._resid_capable = (
                self.specialized_prefill
                and self._mxfp8_producers
                and self.gemm_rs_ar is None
                and takes_mxfp8_activation(self.o_proj)
                and attn_res_resid.supported(self.o_proj)
            )
        return cap

    def _o_norm_mxfp8(self, core_attn_out: torch.Tensor, g2: torch.Tensor) -> bool:
        if self._o_norm_mxfp8_ok is None:
            from vllm.models.kimi_k3.nvidia.mxfp8 import takes_mxfp8_activation

            self._o_norm_mxfp8_ok = (
                self._mxfp8_producers
                and self.gemm_rs_ar is None
                and takes_mxfp8_activation(self.o_proj)
            )
        return (
            self._o_norm_mxfp8_ok
            and core_attn_out.is_contiguous()
            and kda_norm.supported(core_attn_out, g2, self.o_norm)
        )

    def _flashkda_family_prefill(
        self,
        m: KimiK3KDAMetadata,
        checkpoint: MambaPrefillCheckpointMetadata | None,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        mixed_qkv_ns: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        state_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        query_start_loc: torch.Tensor | None,
        non_spec_out: torch.Tensor | None,
        core_attn_out: torch.Tensor | None,
        ckpt_cu_seqlens: torch.Tensor | None = None,
        o_mxfp8: Mxfp8Buffer | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The FlashKDA prefill and the KDA prefill cores that share its
        contract, its workspace and its checkpoint export. Per step, the first
        that applies:

        1. Segment-parallel FlashKDA (`flashkda_segscan`) when its cost model
           finds a segment plan (long sequences, few sequences per SM).
        2. The persistent CuTe DSL core (`kda_persistent`): state rows read and
           written in place, prefill checkpoints as schedule boundaries.
        3. With a checkpoint (the prompt checkpoint or the internal snapshot):
           FlashKDA's in-kernel checkpoint export.
        4. cuDNN FROST (`cudnn_frost`).
        5. FlashKDA (V-split in-tree build when `flashkda_segscan` is on and its
           grid fits one wave; bitwise the stock build).

        Every route writes the checkpoint states the metadata asks for into the
        rows `checkpoint.state_indices` names (`_checkpoint_exporter`), so the
        prompt checkpoint and the snapshot column behave as with FlashKDA.

        `mixed_qkv_ns` / `ckpt_cu_seqlens`: the pre-conv rows the checkpoint
        export reads and their sequence starts (`query_start_loc` by default).
        `o_mxfp8`: the step's o_norm writes the MXFP8 o_proj input; a pure
        prefill step's FROST output is then returned as is, without its copy
        into `core_attn_out` (`frost_out_feeds_o_norm`).

        Returns the output and the final states (None when written in place).
        """
        assert self.gate_lower_bound is not None
        assert self._flashkda_buffer_specs is not None
        assert query_start_loc is not None
        workspace_out, final_state, checkpoint_state, workspace = (
            current_workspace_manager().get_simultaneous(*self._flashkda_buffer_specs)
        )
        if non_spec_out is not None:
            out = non_spec_out
        else:
            out = (workspace_out if core_attn_out is None else core_attn_out)[
                :, : q.shape[1]
            ]
        cu_cpu = m.non_spec_query_start_loc_cpu
        offsets = checkpoint.offsets if checkpoint is not None else None
        planned = cu_cpu is not None and (checkpoint is None or offsets is not None)
        lower_bound = self.gate_lower_bound

        def export(recurrent_checkpoint: torch.Tensor) -> None:
            if checkpoint is None:
                return
            assert self._checkpoint_exporter is not None
            self._checkpoint_exporter.export(
                checkpoint,
                raw_qkv=mixed_qkv_ns,
                conv_state=conv_state,
                recurrent_checkpoint=recurrent_checkpoint,
                recurrent_state=recurrent_state,
                cu_seqlens=(
                    query_start_loc if ckpt_cu_seqlens is None else ckpt_cu_seqlens
                ),
            )

        # 1. Segment-parallel FlashKDA.
        seg_plan = None
        if self._segscan_bufs is not None and planned and out.is_contiguous():
            assert cu_cpu is not None
            seg_plan = kda_segscan.make_plan(
                cu_cpu,
                self.local_num_heads,
                q.device,
                offsets,
                sms=self._segscan_bufs.sms,
                max_parts=self._segscan_bufs.n,
            )
        initial_state = None
        if seg_plan is not None:
            initial_state = gather_initial_states(
                recurrent_state, state_indices, has_initial_state
            )
        if seg_plan is not None and seg_plan.num_seqs == initial_state.shape[0]:
            assert self._segscan_bufs is not None
            n = initial_state.shape[0]
            kda_segscan.segmented_prefill(
                plan=seg_plan,
                bufs=self._segscan_bufs,
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                lower_bound=lower_bound,
                initial_state=initial_state,
                out=out,
                final_state=final_state[:n],
                workspace=workspace,
                checkpoint_state=(
                    checkpoint_state[:n] if checkpoint is not None else None
                ),
            )
            export(checkpoint_state[:n])
            return out, final_state[:n]

        # 2. Persistent core, state rows in place.
        if (
            self._kda_persistent
            and planned
            and out.is_contiguous()
            and initial_state is None
        ):
            from vllm.models.kimi_k3.nvidia.specialized_prefill import (
                kda as specialized_prefill_kda,
            )

            assert cu_cpu is not None
            if specialized_prefill_kda.checkpoint_cuts_supported(cu_cpu, offsets):
                specialized_prefill_kda.persistent_prefill(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    self.A_log,
                    self.dt_bias,
                    lower_bound,
                    None,
                    query_start_loc,
                    cu_cpu,
                    state_cache=recurrent_state,
                    state_indices=state_indices,
                    has_initial_state=has_initial_state,
                    out=out,
                    step_memo=specialized_prefill_kda.step_memo_for(m),
                    checkpoint_offsets=offsets,
                    checkpoint_out=checkpoint_state if checkpoint is not None else None,
                )
                if offsets is not None:
                    export(checkpoint_state[: len(offsets)])
                return out, None

        if initial_state is None:
            initial_state = gather_initial_states(
                recurrent_state, state_indices, has_initial_state
            )
        n = initial_state.shape[0]
        # 3. FlashKDA with its in-kernel checkpoint export.
        if checkpoint is not None:
            assert checkpoint.checkpoint_offsets.shape == (n,)
            _flashkda_prefill(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                lower_bound=lower_bound,
                initial_state=initial_state,
                cu_seqlens=query_start_loc,
                out=out,
                final_state=final_state[:n],
                workspace=workspace,
                checkpoint_state=checkpoint_state[:n],
                checkpoint_offsets=checkpoint.checkpoint_offsets,
                split_build=self._flashkda_split,
            )
            export(checkpoint_state[:n])
            return out, final_state[:n]
        # 4. cuDNN FROST.
        if self._frost:
            from vllm.models.kimi_k3.nvidia.specialized_prefill import (
                kda as specialized_prefill_kda,
            )

            frost_out, last_state = specialized_prefill_kda.frost_prefill(
                q,
                k,
                v,
                g,
                beta,
                self.A_log,
                self.dt_bias,
                lower_bound,
                initial_state,
                query_start_loc,
            )
            if frost_out_feeds_o_norm(out, core_attn_out, frost_out, o_mxfp8):
                return frost_out, last_state
            out.copy_(frost_out)
            return out, last_state
        # 5. FlashKDA.
        return _flashkda_prefill(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=lower_bound,
            initial_state=initial_state,
            cu_seqlens=query_start_loc,
            out=out,
            final_state=final_state[:n],
            workspace=workspace,
            split_build=self._flashkda_split,
        )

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
        mixed_qkv: torch.Tensor | None,
        g1: torch.Tensor,
        g2: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
        o_mxfp8: Mxfp8Buffer | None = None,
        checkpoint_rows: Any = None,
        deferred_qa: QuantizedActivation | None = None,
    ) -> None:
        """`o_mxfp8`: the output gate norm writes o_proj's MXFP8 input there
        instead of normalizing `core_attn_out` in place. `mixed_qkv` may be the
        (3, T, P) q|k|v planes the prefill in_proj conv GEMM already convolved
        (with `checkpoint_rows`, the pre-conv rows a checkpoint export reads), or
        None when `deferred_qa` defers those rows to this eager break."""
        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        if attn_metadata_raw is None:
            return

        from vllm.models.kimi_k3.nvidia.ops.kda_records import materialize
        from vllm.models.kimi_k3.nvidia.ops.third_party.kda import (
            chunk_kda_with_fused_gate,
            fused_recurrent_kda,
            fused_recurrent_kda_packed_decode,
        )

        assert isinstance(attn_metadata_raw, dict)
        attn_metadata_narrowed = attn_metadata_raw.get(self.prefix)
        if attn_metadata_narrowed is None:
            return
        assert isinstance(attn_metadata_narrowed, KimiK3KDAMetadata)
        m = attn_metadata_narrowed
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
        if deferred_qa is not None:
            # forward() deferred the q|k|v rows here (breakable capture).
            fused = self._prefill_conv_in_proj.planes(deferred_qa)
            if fused is None:
                mixed_qkv = self._prefill_conv_in_proj.qkv_rows(deferred_qa)
            else:
                mixed_qkv, checkpoint_rows = fused
        assert mixed_qkv is not None
        # (3, T, P): q|k|v planes the prefill in_proj already convolved (pure
        # prefill steps only, kda_conv_in_proj.planes).
        qkv_planes = mixed_qkv.dim() == 3
        # The checkpoint exporter's pre-conv rows: the in_proj output, or the
        # windows the fused in_proj saved (its planes are convolved).
        assert not qkv_planes or checkpoint is None or checkpoint_rows is not None
        mixed_qkv = (
            mixed_qkv[:, :num_actual_tokens]
            if qkv_planes
            else mixed_qkv[:num_actual_tokens]
        )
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
            # (stock-format checkpoints: never under the record protocol)
            assert not getattr(self, "state_records", False)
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
            return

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
            return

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
        assert not (qkv_planes and has_spec_decode)

        if checkpoint_rows is not None:
            ckpt_raw_qkv, ckpt_cu_seqlens = checkpoint_rows
        else:
            ckpt_raw_qkv, ckpt_cu_seqlens = mixed_qkv_ns, non_spec_query_start_loc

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
            if self.use_recoverssm:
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
                records = getattr(self, "state_records", False)
                if records:  # the accepted state into slot 0
                    materialize(
                        recurrent_state,
                        spec_state_indices_tensor,
                        num_accepted_tokens,
                        m.num_spec_decodes,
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
                    records=records,
                )

        # Prefill or plain-decode path.
        core_attn_out_non_spec = None
        # The o_norm input of a prefill step (the FROST output itself when its
        # copy into core_attn_out is skipped, frost_out_feeds_o_norm).
        prefill_core_out = core_attn_out
        if mixed_qkv_ns is not None:
            assert g1_ns is not None and beta_ns is not None
            non_spec_out = None
            if non_spec_token_start is not None:
                non_spec_out = core_attn_out[:, non_spec_slice]
            if m.num_prefills > 0:
                if not qkv_planes:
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
                    xt = x.transpose(0, 1)
                    if self.specialized_prefill and kda_conv.supported(
                        xt, weight, state, m
                    ):
                        assert non_spec_state_indices_tensor is not None
                        assert non_spec_query_start_loc is not None
                        assert has_initial_state is not None
                        return kda_conv.kda_prefill_conv(
                            xt,
                            weight,
                            state,
                            non_spec_query_start_loc,
                            non_spec_state_indices_tensor,
                            has_initial_state,
                            m,
                        ).transpose(0, 1)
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

                have_meta = (
                    has_initial_state is not None
                    and non_spec_query_start_loc is not None
                    and non_spec_state_indices_tensor is not None
                )
                if qkv_planes:
                    q_ns, k_ns, v_ns = mixed_qkv_ns.unbind(0)
                elif (
                    have_meta
                    and self.specialized_prefill
                    and kda_conv.qkv_conv_supported(
                        mixed_qkv_ns,
                        conv_weights,
                        conv_state,
                        self.local_projection_size,
                    )
                ):
                    # One persistent CUDA launch over the packed Q|K|V columns,
                    # stock arithmetic and conv state (ops/kda_qkv_conv).
                    assert has_initial_state is not None
                    assert non_spec_query_start_loc is not None
                    assert non_spec_state_indices_tensor is not None
                    q_ns, k_ns, v_ns = kda_conv.qkv_conv(
                        mixed_qkv_ns,
                        conv_weights,
                        conv_state,
                        non_spec_query_start_loc,
                        non_spec_state_indices_tensor,
                        has_initial_state,
                        self.local_projection_size,
                    ).unbind(0)
                elif have_meta and packed_causal_conv1d_supported(
                    mixed_qkv_ns,
                    conv_weights,
                    conv_state,
                    self.local_projection_size,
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
                # The FlashKDA family gathers (or reads in place) the initial
                # states itself (`_flashkda_family_prefill`).
                initial_state = (
                    None
                    if self.kda_prefill_backend == "flashkda"
                    else gather_initial_states(
                        recurrent_state,
                        non_spec_state_indices_tensor,
                        has_initial_state,
                    )
                )
                if self.kda_prefill_backend == "flashkda":
                    assert self.gate_lower_bound is not None
                    (
                        core_attn_out_non_spec,
                        last_recurrent_state,
                    ) = self._flashkda_family_prefill(
                        m,
                        checkpoint,
                        q_ns,
                        k_ns,
                        v_ns,
                        g1_ns,
                        beta_ns,
                        mixed_qkv_ns=ckpt_raw_qkv,
                        conv_state=conv_state,
                        recurrent_state=recurrent_state,
                        state_indices=non_spec_state_indices_tensor,
                        has_initial_state=has_initial_state,
                        query_start_loc=non_spec_query_start_loc,
                        non_spec_out=non_spec_out,
                        core_attn_out=None if has_spec_decode else core_attn_out,
                        ckpt_cu_seqlens=ckpt_cu_seqlens,
                        o_mxfp8=o_mxfp8,
                    )
                    if (
                        core_attn_out_non_spec.data_ptr() != core_attn_out.data_ptr()
                        and o_mxfp8 is not None
                        and not has_spec_decode
                        and non_spec_out is None
                    ):
                        # Pure prefill: o_norm reads the FROST output.
                        prefill_core_out = core_attn_out_non_spec
                elif self.kda_prefill_backend == "flashinfer":
                    assert self.gate_lower_bound is not None
                    assert initial_state is not None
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
                            raw_qkv=ckpt_raw_qkv,
                            conv_state=conv_state,
                            recurrent_checkpoint=state_checkpoints,
                            recurrent_state=recurrent_state,
                            cu_seqlens=ckpt_cu_seqlens,
                            recurrent_rows=plan.rows,
                        )
                else:
                    assert initial_state is not None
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
                            raw_qkv=ckpt_raw_qkv,
                            conv_state=conv_state,
                            recurrent_checkpoint=checkpoint_state,
                            recurrent_state=recurrent_state,
                            cu_seqlens=ckpt_cu_seqlens,
                        )
                if last_recurrent_state is None:
                    pass  # the persistent core wrote the state rows in place
                elif self.specialized_prefill:
                    # One row-copy launch (same result as the index_put_).
                    prefill_glue.write_state_rows(
                        recurrent_state,
                        non_spec_state_indices_tensor,
                        last_recurrent_state,
                    )
                else:
                    recurrent_state[non_spec_state_indices_tensor] = (
                        last_recurrent_state.to(recurrent_state.dtype)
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
        if (
            o_mxfp8 is not None
            and m.num_prefills > 0
            and self.kda_prefill_backend == "flashkda"
        ):
            from vllm.models.kimi_k3.nvidia.specialized_prefill import (
                kda as specialized_prefill_kda,
            )

            # Prefill: the HBM-rate gated o_norm + MXFP8 kernel (same layout
            # contract as kda_norm, checked in forward()).
            specialized_prefill_kda.o_norm_mxfp8(
                prefill_core_out,
                g2.flatten(-2),
                self.o_norm.weight,
                self.o_norm.eps,
                o_mxfp8,
            )
        elif o_mxfp8 is not None:
            # forward() checked kda_norm.supported for these tensors.
            kda_norm.rmsnorm_gated_mxfp8(
                core_attn_out, g2, self.o_norm.weight, self.o_norm.eps, out=o_mxfp8
            )
        elif self.specialized_prefill and kda_norm.supported(
            core_attn_out, g2, self.o_norm
        ):
            # In place, bitwise FLA's rms_norm_gated (ops/kda_norm.py).
            kda_norm.rmsnorm_gated_(
                core_attn_out, g2, self.o_norm.weight, self.o_norm.eps
            )
        else:
            # Triton normalizes in place, so this is a self-copy with no device
            # work. Keep it for the out-of-place native implementation.
            core_attn_out.copy_(self.o_norm(core_attn_out, g2))
