# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import itertools
import math
from collections.abc import Callable, Hashable, Sequence
from functools import cache
from typing import Self

import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, ModelConfig, VllmConfig, get_current_vllm_config
from vllm.config.cache import QUANTIZED_MAMBA_SSM_DTYPES
from vllm.config.mamba import MambaBackendEnum
from vllm.distributed import (
    divide,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp, PluggableLayer
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.abstract import MambaBase, ReplaySSMPlan
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    create_conv_temporal_state_spec,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.mamba.ops.layernorm_gated import rms_norm_gated
from vllm.model_executor.layers.mamba.ops.selective_state_update_replayssm_output_only import (  # noqa: E501
    selective_state_update_replayssm_output_only,
)
from vllm.model_executor.layers.mamba.ops.selective_state_update_replayssm_spec import (  # noqa: E501
    replayssm_materialize,
    selective_state_update_replayssm_spec,
)
from vllm.model_executor.layers.mamba.ops.ssd_combined import (
    mamba_chunk_scan_combined_varlen,
)
from vllm.model_executor.layers.mamba.ops.ssd_flashinfer import (
    FLASHINFER_SSD_HEAD_DIM,
    FLASHINFER_SSD_STATE_SIZE,
    mamba_chunk_scan_flashinfer,
)
from vllm.model_executor.layers.mamba.ops.ssm_state_quantization import (
    dequantize_ssm_state,
    quantize_ssm_state,
)
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    plan_replayssm_decode,
    selective_state_update,
    selective_state_update_replayssm_flashinfer,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import (
    LoaderFunction,
    composed_weight_loader,
    sharded_weight_loader,
)
from vllm.model_executor.parameter import BasevLLMParameter
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.replayssm_utils import _cuda_i64_ptrs, _cuda_i64_slot_strides

logger = init_logger(__name__)

# Max length of the SSD autotune warmup, in chunks.
_SSD_WARMUP_MAX_CHUNKS = 32
_DEFAULT_TIME_STEP_LIMIT: tuple[float, float] = (0.0, float("inf"))


def _normalize_time_step_limit(
    time_step_limit: Sequence[float | None] | None,
) -> tuple[float, float]:
    """Normalize a model config's ``time_step_limit`` into ``(dt_min, dt_max)``."""
    if time_step_limit is None:
        return _DEFAULT_TIME_STEP_LIMIT
    if len(time_step_limit) != 2:
        raise ValueError(f"time_step_limit must have length 2, got {time_step_limit!r}")
    dt_min = 0.0 if time_step_limit[0] is None else float(time_step_limit[0])
    dt_max = float("inf") if time_step_limit[1] is None else float(time_step_limit[1])
    if math.isnan(dt_min) or math.isnan(dt_max) or dt_min > dt_max:
        raise ValueError(
            f"Invalid time_step_limit: ({dt_min}, {dt_max}); "
            "bounds must be non-NaN with dt_min <= dt_max"
        )
    return (dt_min, dt_max)


def _view_mtp_decode_tensor(
    tensor: torch.Tensor, decode_batch: int, spec_query_len: int
) -> torch.Tensor:
    return tensor.view(decode_batch, spec_query_len, *tensor.shape[1:])


# Added by the IBM Team, 2024


# Adapted from transformers.models.mamba2.modeling_mamba2.MambaRMSNormGated
# --8<-- [start:mixer2_gated_rms_norm]
@CustomOp.register("mixer2_gated_rms_norm")
class Mixer2RMSNormGated(CustomOp):
    # --8<-- [end:mixer2_gated_rms_norm]

    def __init__(
        self,
        full_hidden_size: int,
        full_n_groups: int,
        use_rms_norm: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.full_hidden_size = full_hidden_size
        self.group_size = full_hidden_size // full_n_groups
        self.per_rank_hidden_size = full_hidden_size // self.tp_size
        self.n_groups = full_hidden_size // self.group_size

        self.variance_epsilon = eps
        self.use_rms_norm = use_rms_norm
        if self.use_rms_norm:
            # Register norm weight only if we're actually applying RMSNorm
            self.weight = nn.Parameter(torch.ones(self.per_rank_hidden_size))
            set_weight_attrs(self.weight, {"weight_loader": sharded_weight_loader(0)})
        else:
            # Avoid checkpoint mismatch by skipping unused parameter
            self.register_parameter("weight", None)
        assert self.full_hidden_size % self.tp_size == 0, (
            "Tensor parallel world size must divide hidden size."
        )

    def forward_native(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
    ):
        # Three tensor-parallel cases:
        #   1. n_groups is 1
        #      In this case we parallelize along the reduction dim.
        #      Each rank computes a local sum of squares followed by AllReduce
        #   2. tp_size divides n_groups
        #      Each rank only reduces within its local group(s).
        #      No collective ops necessary.
        #   3. The general case can be pretty complicated so we AllGather
        #      the input and then redundantly compute the RMSNorm.
        input_dtype = x.dtype
        x = x * nn.functional.silu(gate.to(torch.float32))
        if not self.use_rms_norm:
            return x.to(input_dtype)

        if self.n_groups == 1:
            if self.tp_size > 1:
                # Compute local sum and then reduce to obtain global sum
                local_sums = x.pow(2).sum(dim=-1, keepdim=True)
                global_sums = tensor_model_parallel_all_reduce(local_sums)
                # Calculate the variance
                count = self.tp_size * x.shape[-1]
                variance = global_sums / count

            else:
                variance = x.pow(2).mean(-1, keepdim=True)
            x = x * torch.rsqrt(variance + self.variance_epsilon)
        else:
            redundant_tp: bool = self.n_groups % self.tp_size != 0
            if redundant_tp:
                # To handle the general case, redundantly apply the variance
                x = tensor_model_parallel_all_gather(x, -1)

            *prefix_dims, hidden_dim = x.shape
            group_count = hidden_dim // self.group_size
            x_grouped = x.view(*prefix_dims, group_count, self.group_size)
            variance = x_grouped.pow(2).mean(-1, keepdim=True)
            x_grouped = x_grouped * torch.rsqrt(variance + self.variance_epsilon)
            x = x_grouped.view(*prefix_dims, hidden_dim)

            if redundant_tp:
                start = self.per_rank_hidden_size * self.tp_rank
                end = start + self.per_rank_hidden_size
                x = x[..., start:end]

        return self.weight * x.to(input_dtype)

    def forward_cuda(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        input_dtype = x.dtype
        if not self.use_rms_norm:
            # Keep gate in float32 for numerical stability during silu
            return x * nn.functional.silu(gate.to(torch.float32)).to(input_dtype)

        if ((self.n_groups % self.tp_size) != 0) or self.n_groups != 1:
            return self.forward_native(x, gate)

        return rms_norm_gated(
            x,
            self.weight.data,
            bias=None,
            z=gate,
            eps=self.variance_epsilon,
            norm_before_gate=False,
        )

    def forward_xpu(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.forward_cuda(x, gate)


def mamba_v2_sharded_weight_loader(
    shard_spec: list[tuple[int, int, float]],
    tp_size: int,
    tp_rank: int,
) -> LoaderFunction:
    """Create a weight loader for mamba v2. This ensures that the projections
    are correctly sharded so that they can be split into x, B, C. It also
    ensures that all the groups corresponding to a head shard is placed
    together with it.
    """

    def loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        # - track boundary of (sharded) param, and loaded_weight, respectively
        boundary, loaded_boundary = 0, 0

        # - iterate over the shard specs
        for full_dim, extra, duplicate_groups in shard_spec:
            # - full dim is the model dim (before TP).
            # - extra > 0, means there is expected overall increase
            #   of dimensions. This is so because of replication.
            # - ratio is used map the tp_rank to the actual shard
            #   rank. This is useful when there is replication of
            #   groups to accompany head shards.

            # - size of the loaded shard
            shard_size = full_dim // tp_size

            # - compute the rank into the loaded shard.
            # - if there is replication, different TP shards will
            #   take from the same rank.
            # NOTE: currently we only support duplication
            # in the case where num_groups == 1
            rank = 0 if duplicate_groups else tp_rank

            # - leftmost boundary index into loaded weight.
            loaded_skip = rank * shard_size
            loaded_start_idx = loaded_boundary + loaded_skip

            # - take these many dims from the loaded weight.
            take = min(shard_size, full_dim - extra - loaded_skip)

            # - always shard on dim 0
            # - the ignore is for a mundane mypy error as it does not
            #   seem to handle slices well.
            # https://github.com/python/mypy/issues/2410
            target_slice = param.data[boundary : (boundary + take), ...]
            target_slice.copy_(
                loaded_weight[
                    loaded_start_idx : (
                        loaded_start_idx + take
                    )  # type: ignore[misc]
                ].view(target_slice.shape)
            )

            # move indexing boundaries
            boundary += shard_size
            loaded_boundary += full_dim - extra

    return loader


# Output slices of the Mamba2 input projection, in row order.
MAMBA2_IN_PROJ_SLICES = ("z", "x", "B", "C", "dt")


def _in_proj_group_name(group: tuple[str, ...]) -> str:
    if len(group) == len(MAMBA2_IN_PROJ_SLICES):
        return "in_proj"
    return "_".join(group) + "_proj"


def _in_proj_groups(
    quant_config: QuantizationConfig | None, prefix: str
) -> list[tuple[str, ...]]:
    """Group in_proj slices by weight format, one GEMM per format."""
    if quant_config is None:
        return [MAMBA2_IN_PROJ_SLICES]
    groups: dict[Hashable, list[str]] = {}
    for name in MAMBA2_IN_PROJ_SLICES:
        key = quant_config.get_linear_format(f"{prefix}.{name}_proj")
        groups.setdefault(key, []).append(name)
    return [tuple(group) for group in groups.values()]


def mamba2_in_proj_stacked_mapping(
    model: nn.Module, quant_config: QuantizationConfig | None
) -> dict[str, tuple[str, int]]:
    """Map per-slice in_proj checkpoint tensors into each mixer's groups."""
    if (
        quant_config is not None
        and type(quant_config).get_linear_format is QuantizationConfig.get_linear_format
    ):
        return {}
    return {
        f".{name}.{slice_name}_proj.": (
            f".{name}.{_in_proj_group_name(group)}.",
            index,
        )
        for name, mixer in model.named_modules()
        if isinstance(mixer, MambaMixer2)
        for group in mixer.in_proj_groups
        if len(group) > 1
        for index, slice_name in enumerate(group)
    }


# Adapted from transformers.models.mamba.modeling_mamba.MambaMixer
# --8<-- [start:mamba_mixer2]
@PluggableLayer.register("mamba_mixer2")
class MambaMixer2(MambaBase, PluggableLayer):
    """Compute ∆, A, B, C, and D the state space parameters and compute
    the `contextualized_states`. A, D are input independent
    (see Mamba paper [1] Section 3.5.2 "Interpretation of A"
    for why A isn't selective) ∆, B, C are input-dependent
    (this is a key difference between Mamba and the linear time
    invariant S4, and is why Mamba is called
    **selective** state spaces)
    """

    # --8<-- [end:mamba_mixer2]

    time_step_limit: tuple[float, float] = _DEFAULT_TIME_STEP_LIMIT
    has_time_step_limit: bool = False
    _zero_dt_bias: torch.Tensor | None

    def __init__(
        self,
        hidden_size: int,
        ssm_state_size: int,
        conv_kernel_size: int,
        intermediate_size: int,
        use_conv_bias: bool,
        use_bias: bool,
        n_groups: int = 1,
        num_heads: int = 128,
        head_dim: int = 64,
        rms_norm_eps: float = 1e-5,
        activation: str = "silu",
        use_rms_norm: bool = True,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        time_step_limit: Sequence[float | None] | None = None,
    ):
        super().__init__()

        # For TP, the sharding plan is as follows:
        # - for the conv modules, since
        #   conv_dim = intermediate_size * 2 * n_groups * ssm_state_size,
        #   we shard intermediate_size and n_groups
        # - since intermediate_size = n_heads * head_dim, sharding on
        #   intermediate_size is achieved by sharding on n_heads.
        # - IF, world_size divides groups, then sharding
        #   (n_groups / world_size, n_heads / world_size)
        #   also maintains the invariant n_heads % n_groups == 0
        # - HOWEVER IF, world_size DOES NOT divide groups, then we need
        #   to allocate extra space in the shard, such that groups
        #   may be replicated to follow the head shard.
        # - NOTE: currently for the world size DOES NOT divide groups
        #   case, we only support the case when n_groups == 1
        self.tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()

        assert num_heads % self.tp_size == 0, (
            "Tensor parallel world size must divide num heads."
        )

        assert (n_groups % self.tp_size) == 0 or n_groups == 1, (
            "If tensor parallel world size does not divide num_groups, "
            "then num_groups must equal 1."
        )

        self.ssm_state_size = ssm_state_size
        self.conv_kernel_size = conv_kernel_size
        self._checkpoint_exporter = MambaPrefillCheckpointExporter(
            state_len=conv_kernel_size - 1
        )
        self.activation = activation

        self.intermediate_size = intermediate_size
        self.head_dim = head_dim
        self.num_heads = num_heads
        # 8-bit SSM state stores an FP32 scale per state row as the third state.
        self.ssm_state_quantized = (
            cache_config is not None
            and cache_config.mamba_ssm_cache_dtype in QUANTIZED_MAMBA_SSM_DTYPES
        )
        if self.ssm_state_quantized and (
            self.head_dim != 64 or self.ssm_state_size != 128
        ):
            raise ValueError(
                "8-bit --mamba-ssm-cache-dtype requires head_dim 64 and "
                f"ssm_state_size 128; got head_dim {self.head_dim}, "
                f"ssm_state_size {self.ssm_state_size}"
            )

        self.n_groups = n_groups
        # n_groups before extra groups pad it to a multiple of the TP size.
        self.model_n_groups = n_groups
        if n_groups % self.tp_size != 0:
            # - for TP we shard conv_dim by sharding on n_groups,
            # - but if n_groups cannot divide tp_size, we need to
            #   extend some extra groups
            groups = MambaStateShapeCalculator.extra_groups_for_head_shards(
                n_groups, self.tp_size
            )
            self.n_groups = n_groups + groups

        self.groups_ssm_state_size = self.n_groups * self.ssm_state_size
        self.conv_dim = intermediate_size + 2 * self.groups_ssm_state_size

        self.in_proj_groups = _in_proj_groups(quant_config, prefix)
        if len(self.in_proj_groups) > 1 and n_groups % self.tp_size != 0:
            raise ValueError(
                "Mamba2 in_proj slices with different weight formats require the "
                "tensor parallel size to divide n_groups."
            )

        if n_groups % self.tp_size == 0:
            self.conv1d = MergedColumnParallelLinear(
                input_size=conv_kernel_size,
                output_sizes=[
                    intermediate_size,
                    self.groups_ssm_state_size,
                    self.groups_ssm_state_size,
                ],
                bias=use_conv_bias,
                quant_config=None,
                prefix=f"{prefix}.conv1d",
            )

            slice_sizes = dict(
                zip(
                    MAMBA2_IN_PROJ_SLICES,
                    (
                        intermediate_size,
                        intermediate_size,
                        self.groups_ssm_state_size,
                        self.groups_ssm_state_size,
                        self.num_heads,
                    ),
                )
            )
            for group in self.in_proj_groups:
                self._make_group(
                    group,
                    hidden_size,
                    [slice_sizes[name] for name in group],
                    use_bias,
                    quant_config,
                    prefix,
                )
        else:
            # This is the n_groups == 1 case,
            # where we need to duplicate groups if TP>1.

            self.conv1d = ColumnParallelLinear(
                input_size=conv_kernel_size,
                output_size=self.conv_dim,
                bias=use_conv_bias,
                quant_config=None,
                prefix=f"{prefix}.conv1d",
            )

            self.in_proj = ColumnParallelLinear(
                input_size=hidden_size,
                output_size=intermediate_size + self.conv_dim + self.num_heads,
                bias=use_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.in_proj",
            )

            # - because in_proj is a concatenation of 3 weights, we
            #   need to interleave them before sharding
            # - use the custom weight loader mamba_v2_sharded_weight_loader
            #   for conv1d.bias, covn1d.weight and in_proj.weight
            # - need to set these settings, to assign the groups
            #   to the head shards
            group_shard_settings = (
                self.groups_ssm_state_size,  # expected model size
                (self.n_groups - n_groups) * self.ssm_state_size,  # extra dims assigned
                n_groups == 1,  # if there was only one group
            )
            intermediate_settings = (intermediate_size, 0, False)
            head_settings = (self.num_heads, 0, False)

            # - the weight already has a "weight_loader" attribute
            #   which set_weight_attrs will raise if we do not
            #   delete before trying to override it
            # - ditto for the other two weights below
            delattr(self.conv1d.bias, "weight_loader")
            set_weight_attrs(
                self.conv1d.bias,
                {
                    "weight_loader": mamba_v2_sharded_weight_loader(
                        [
                            intermediate_settings,
                            group_shard_settings,
                            group_shard_settings,
                        ],
                        self.tp_size,
                        tp_rank,
                    )
                },
            )

            delattr(self.conv1d.weight, "weight_loader")
            set_weight_attrs(
                self.conv1d.weight,
                {
                    "weight_loader": mamba_v2_sharded_weight_loader(
                        [
                            intermediate_settings,
                            group_shard_settings,
                            group_shard_settings,
                        ],
                        self.tp_size,
                        tp_rank,
                    )
                },
            )

            # Create the custom weight loader for Mamba sharding with group
            # replication. This handles the interleaved projections correctly.
            mamba_loader = mamba_v2_sharded_weight_loader(
                [
                    intermediate_settings,  # for gate
                    intermediate_settings,
                    group_shard_settings,
                    group_shard_settings,
                    head_settings,  # for dt
                ],
                self.tp_size,
                tp_rank,
            )

            # Apply the custom weight loader to in_proj.weight and its scales.
            # Works for both non-quantized (Parameter) and quantized
            # (ModelWeightParameter which extends BasevLLMParameter)
            for attr_name in ("weight", "weight_scale", "input_scale"):
                param = getattr(self.in_proj, attr_name, None)
                if param is not None:
                    if isinstance(param, BasevLLMParameter):
                        param.weight_loader = mamba_loader
                    else:
                        if hasattr(param, "weight_loader"):
                            delattr(param, "weight_loader")
                        set_weight_attrs(param, {"weight_loader": mamba_loader})

        # unsqueeze to fit conv1d weights shape into the linear weights shape.
        # Can't do this in `weight_loader` since it already exists in
        # `ColumnParallelLinear` and `MergedColumnParallelLinear`,
        # and `set_weight_attrs` doesn't allow to override it
        self.conv1d.weight.data = self.conv1d.weight.data.unsqueeze(1)
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        self.register_buffer("conv_weights", conv_weights, persistent=False)

        # - these are TPed by heads to reduce the size of the
        #   temporal shape
        self.A = nn.Parameter(
            torch.empty(
                divide(num_heads, self.tp_size),
                dtype=torch.float32,
            )
        )
        self.D = nn.Parameter(torch.ones(num_heads // self.tp_size))
        self.dt_bias = nn.Parameter(torch.ones(num_heads // self.tp_size))
        self.time_step_limit = _normalize_time_step_limit(time_step_limit)
        self.has_time_step_limit = self.time_step_limit[
            0
        ] > 0.0 or self.time_step_limit[1] < float("inf")
        # Non-persistent zero bias used during decode when dt_bias, softplus,
        # and time_step_limit clamping are applied before the recurrent kernel.
        self.register_buffer(
            "_zero_dt_bias",
            torch.zeros_like(self.dt_bias) if self.has_time_step_limit else None,
            persistent=False,
        )
        self.use_rms_norm = use_rms_norm

        set_weight_attrs(self.D, {"weight_loader": sharded_weight_loader(0)})
        a_weight_loader = composed_weight_loader(
            sharded_weight_loader(0), lambda x: -torch.exp(x.float()), elementwise=True
        )
        set_weight_attrs(self.A, {"weight_loader": a_weight_loader})
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})

        self.out_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=use_bias,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )

        self.norm = Mixer2RMSNormGated(
            intermediate_size, n_groups, self.use_rms_norm, eps=rms_norm_eps
        )

        self._ssd_kernels_warmed_up = False

        # - get hidden_states, B and C after depthwise convolution.
        self.split_hidden_states_B_C_fn = lambda hidden_states_B_C: torch.split(
            hidden_states_B_C,
            [
                self.intermediate_size // self.tp_size,
                self.groups_ssm_state_size // self.tp_size,
                self.groups_ssm_state_size // self.tp_size,
            ],
            dim=-1,
        )

        vllm_config = get_current_vllm_config()
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        self.model_config = model_config
        self.cache_config = cache_config
        self.prefix = prefix
        self.use_replayssm = (
            cache_config.use_replayssm if cache_config is not None else False
        )
        self.replayssm_buffer_len = (
            cache_config.replayssm_buffer_len
            if cache_config is not None and cache_config.use_replayssm
            else None
        )
        self.mamba_config = vllm_config.mamba_config
        self.use_flashinfer_replayssm = vllm_config.use_flashinfer_replayssm
        self.use_replayssm_trackers = vllm_config.use_replayssm_trackers
        self.use_flashinfer_prefill = (
            self.mamba_config.prefill_backend == MambaBackendEnum.FLASHINFER
        )
        if self.use_flashinfer_prefill and self.has_time_step_limit:
            logger.warning_once(
                "FlashInfer Mamba2 prefill backend does not support "
                "time_step_limit=%s; falling back to Triton SSD prefill.",
                self.time_step_limit,
            )
            self.use_flashinfer_prefill = False
        if self.use_flashinfer_prefill and (
            self.head_dim != FLASHINFER_SSD_HEAD_DIM
            or self.ssm_state_size != FLASHINFER_SSD_STATE_SIZE
            or (model_config is not None and model_config.dtype != torch.bfloat16)
        ):
            raise ValueError(
                "--mamba-prefill-backend flashinfer requires bfloat16 activations, "
                f"head_dim {FLASHINFER_SSD_HEAD_DIM} and ssm_state_size "
                f"{FLASHINFER_SSD_STATE_SIZE}; got head_dim {self.head_dim}, "
                f"ssm_state_size {self.ssm_state_size}"
            )
        self.D_bf16_cache: torch.Tensor | None = None
        self.D_bf16_version = -1
        if self.use_replayssm and self.num_heads % self.tp_size != 0:
            raise ValueError(
                "--use-replayssm requires tensor-parallel heads to divide evenly"
            )
        # ReplaySSM appends the x/B/dt rings and the int32 ring trackers
        # (ring_start, num_committed) to (conv_state, ssm_state).
        _n_state = 6 if self.use_replayssm else 2
        _n_state += int(self.ssm_state_quantized)
        self.kv_cache = tuple(torch.tensor([]) for _ in range(_n_state))
        # Triton plans each decode step in one layer per cache group.
        self._plans_replayssm_decode = True
        # Stochastic-rounding seed slot, bound by
        # assign_replayssm_decode_planners(); the first layer also
        # holds the whole buffer and refreshes it once per step.
        self._replayssm_rand_seed: torch.Tensor | None = None
        self._replayssm_rand_seeds: torch.Tensor | None = None

        self.num_spec = vllm_config.num_speculative_tokens

        # Pre-compute sizes for forward pass
        self.tped_intermediate_size = self.intermediate_size // self.tp_size
        self.tped_conv_size = self.conv_dim // self.tp_size
        self.tped_dt_size = self.num_heads // self.tp_size

        self.split_hidden_states_B_C_fn = lambda hidden_states_B_C: torch.split(
            hidden_states_B_C,
            [
                self.tped_intermediate_size,
                self.groups_ssm_state_size // self.tp_size,
                self.groups_ssm_state_size // self.tp_size,
            ],
            dim=-1,
        )

        # Check if running on Blackwell (SM100+) for kernel tuning
        self.is_blackwell = current_platform.is_device_capability_family(100)

    def _make_group(
        self,
        group: tuple[str, ...],
        input_size: int,
        output_sizes: list[int],
        bias: bool,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        name = _in_proj_group_name(group)
        if len(group) == 1:
            layer = ColumnParallelLinear(
                input_size,
                output_sizes[0],
                bias=bias,
                quant_config=quant_config,
                prefix=f"{prefix}.{name}",
            )
        else:
            if quant_config is not None and quant_config.get_linear_format(
                f"{prefix}.{name}"
            ) != quant_config.get_linear_format(f"{prefix}.{group[0]}_proj"):
                # Copy first: packed_modules_mapping may be the model class's dict.
                quant_config.packed_modules_mapping = {
                    **quant_config.packed_modules_mapping,
                    name: [f"{s}_proj" for s in group],
                }
            layer = MergedColumnParallelLinear(
                input_size=input_size,
                output_sizes=output_sizes,
                bias=bias,
                quant_config=quant_config,
                prefix=f"{prefix}.{name}",
            )
            layer.requires_shared_weight_global_scale = True
        setattr(self, name, layer)

    def _project_in(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return gate (`z`) and conv + SSM input (`in_proj` or `x, B, C, dt`)."""
        if len(self.in_proj_groups) == 1:
            projected_states = self.in_proj(hidden_states)[0]
            gate = projected_states[..., : self.tped_intermediate_size]
            return gate, projected_states
        slices: dict[str, torch.Tensor] = {}
        ssm_in: torch.Tensor | None = None
        rest = MAMBA2_IN_PROJ_SLICES[1:]
        for group in self.in_proj_groups:
            layer = getattr(self, _in_proj_group_name(group))
            out, _ = layer(hidden_states)
            if group == rest:
                ssm_in = out
            else:
                slices.update(
                    zip(group, out.split(layer.output_partition_sizes, dim=-1))
                )
        if ssm_in is None:
            ssm_in = torch.cat([slices[name] for name in rest], dim=-1)
        return slices["z"], ssm_in

    def forward(
        self,
        hidden_states: torch.Tensor,
        mup_vector: torch.Tensor | None = None,
    ):
        # 1. Gated MLP's linear projection
        gate, projected_states = self._project_in(hidden_states)
        if mup_vector is not None:
            assert len(self.in_proj_groups) == 1, "mup_vector needs a fused in_proj"
            projected_states = projected_states * mup_vector
            gate = projected_states[..., : self.tped_intermediate_size]

        # 2. Prepare inputs for conv + SSM
        ssm_output = torch.empty(
            [
                hidden_states.shape[0],
                (self.num_heads // self.tp_size) * self.head_dim,
            ],
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        # 3. conv + SSM
        # (split `projected_states` into hidden_states_B_C, dt in the custom op to
        # ensure it is not treated as an intermediate tensor by torch compile)
        torch.ops.vllm.mamba_mixer2(
            projected_states,
            ssm_output,
            _encode_layer_name(self.prefix),
        )

        # 4. gated MLP
        # GatedRMSNorm internally applying SiLU to the gate
        # SiLU is applied internally before normalization, unlike standard
        # norm usage
        hidden_states = self.norm(ssm_output, gate)

        # 5. Final linear projection
        output, _ = self.out_proj(hidden_states)

        return output

    def D_bf16(self) -> torch.Tensor:
        """`D` cast to bfloat16 for FlashInfer's SSD, refreshed whenever the
        float32 parameter is (re)loaded."""
        if self.D_bf16_cache is None or self.D_bf16_version != self.D._version:
            self.D_bf16_cache = self.D.detach().to(torch.bfloat16)
            self.D_bf16_version = self.D._version
        return self.D_bf16_cache

    def _warmup_ssd_kernels(self, projected_states: torch.Tensor) -> None:
        """Run a minimal SSD forward pass to trigger Triton autotuning
        while GPU memory is still plentiful (before SSM cache allocation).
        """
        if self._ssd_kernels_warmed_up:
            return
        self._ssd_kernels_warmed_up = True
        logger.info_once("Warming up Mamba2 SSD Triton kernels...")

        device = projected_states.device
        dtype = projected_states.dtype

        nheads = self.num_heads // self.tp_size
        ngroups = self.n_groups // self.tp_size
        headdim = self.head_dim
        dstate = self.ssm_state_size

        if self.model_config is None:
            return
        chunk_size = self.model_config.get_mamba_chunk_size()

        # Triton's autotuner includes tensor dtypes in its cache key,
        # so state_dtype must match what real inference uses.
        ssm_state_dtype = (
            torch.float32 if self.ssm_state_quantized else self.get_state_dtype()[1]
        )

        # Prefill-sized warmup: the profile run has max_num_batched_tokens rows.
        nchunks = max(
            1, min(_SSD_WARMUP_MAX_CHUNKS, projected_states.shape[0] // chunk_size)
        )
        seqlen = nchunks * chunk_size
        batch = 1

        x = torch.randn(seqlen, nheads, headdim, device=device, dtype=dtype)
        dt = torch.randn(seqlen, nheads, device=device, dtype=dtype)
        B = torch.randn(seqlen, ngroups, dstate, device=device, dtype=dtype)
        C = torch.randn(seqlen, ngroups, dstate, device=device, dtype=dtype)
        cu_seqlens = torch.tensor([0, seqlen], device=device, dtype=torch.int32)
        cu_chunk_seqlens = torch.tensor(
            [i * chunk_size for i in range(nchunks + 1)],
            device=device,
            dtype=torch.int32,
        )
        last_chunk_indices = torch.tensor(
            [nchunks - 1], device=device, dtype=torch.int32
        )
        seq_idx = torch.zeros(nchunks, device=device, dtype=torch.int32)
        out = torch.empty(seqlen, nheads, headdim, device=device, dtype=dtype)
        final_states = torch.empty(
            batch, nheads, headdim, dstate, device=device, dtype=ssm_state_dtype
        )
        final_state_indices = torch.zeros(batch, device=device, dtype=torch.int32)

        # Two kernels (_state_passing_fwd, _chunk_scan_fwd) use
        # HAS_INITSTATES as a constexpr, and _state_passing_fwd also
        # HAS_FINAL_STATES, producing separate compiled binaries. Warm up
        # all code paths so none triggers JIT compilation during inference.
        for use_initial_states, write_final_states in itertools.product(
            (False, True), repeat=2
        ):
            initial_states = (
                torch.randn(
                    batch,
                    nheads,
                    headdim,
                    dstate,
                    device=device,
                    dtype=ssm_state_dtype,
                )
                if use_initial_states
                else None
            )
            try:
                mamba_chunk_scan_combined_varlen(
                    x=x,
                    dt=dt,
                    A=self.A,
                    B=B,
                    C=C,
                    chunk_size=chunk_size,
                    cu_seqlens=cu_seqlens,
                    cu_chunk_seqlens=cu_chunk_seqlens,
                    last_chunk_indices=last_chunk_indices,
                    seq_idx=seq_idx,
                    out=out,
                    D=self.D,
                    z=None,
                    dt_bias=self.dt_bias,
                    initial_states=initial_states,
                    dt_softplus=True,
                    dt_limit=self.time_step_limit,
                    state_dtype=ssm_state_dtype,
                    final_states_out=final_states if write_final_states else None,
                    final_state_indices=(
                        final_state_indices if write_final_states else None
                    ),
                )
            except Exception:
                logger.warning(
                    "Mamba2 SSD kernel warmup failed for layer %s "
                    "(initial_states=%s, final_states=%s). First inference may "
                    "experience latency spike or OOM due to autotuner.",
                    self.prefix,
                    use_initial_states,
                    write_final_states,
                    exc_info=True,
                )

        if self.use_flashinfer_prefill:
            for use_initial_states in (False, True):
                mamba_chunk_scan_flashinfer(
                    x,
                    dt,
                    self.A,
                    B,
                    C,
                    self.D_bf16(),
                    self.dt_bias,
                    cu_seqlens,
                    out,
                    final_states,
                    final_state_indices,
                    torch.ones(batch, device=device, dtype=torch.bool)
                    if use_initial_states
                    else None,
                )

        logger.debug("Mamba2 SSD kernel warmup completed for layer %s", self.prefix)
        torch.accelerator.empty_cache()

    def conv_ssm_forward(
        self,
        projected_states: torch.Tensor,
        output: torch.Tensor,
    ):
        if len(self.in_proj_groups) == 1:
            # The fused in_proj output still holds the gate (z) up front.
            projected_states = projected_states[..., self.tped_intermediate_size :]
        hidden_states_B_C, dt = torch.split(
            projected_states,
            [self.tped_conv_size, self.tped_dt_size],
            dim=-1,
        )

        forward_context = get_forward_context()
        # attn_metadata contains metadata necessary for the mamba2 triton
        # kernels to operate in continuous batching and in chunked prefill
        # modes; they are computed at top-level model forward since they
        # stay the same and reused for all mamba layers in the same iteration
        attn_metadata_raw = forward_context.attn_metadata

        assert self.cache_config is not None
        use_spec_decode = self.num_spec > 0
        ssm_state_quantized = self.ssm_state_quantized
        ring_start = prev_num_accepted = None

        attn_metadata: AttentionMetadata | None = None
        if attn_metadata_raw is not None:
            assert isinstance(attn_metadata_raw, dict)
            attn_metadata = attn_metadata_raw.get(self.prefix)
        if attn_metadata is not None:
            assert isinstance(attn_metadata, Mamba2AttentionMetadata)
            # conv_state must be (..., dim, width-1) for the conv kernels.
            # DS layout stores it that way directly; SD layout needs a
            # transpose (which keeps dim contiguous via stride tricks).
            conv_state = (
                self.kv_cache[0]
                if is_conv_state_dim_first()
                else self.kv_cache[0].transpose(-1, -2)
            )
            ssm_state = self.kv_cache[1]
            if self.use_replayssm:
                # The x/B/dt rings precede the ring trackers, the last state.
                x_cache, B_cache, dt_cache = self.kv_cache[-4:-1]
                ring_start = self._replayssm_ring_start
                if self.use_replayssm_trackers:
                    prev_num_accepted = self._replayssm_prev_num_accepted
            else:
                x_cache = dt_cache = B_cache = None
            has_initial_states_p = attn_metadata.has_initial_states_p
            prep_initial_states = attn_metadata.prep_initial_states
            chunk_size = attn_metadata.chunk_size
            seq_idx_p = attn_metadata.seq_idx_p
            query_start_loc_p = attn_metadata.query_start_loc_p
            cu_chunk_seqlen_p = attn_metadata.cu_chunk_seqlen_p
            last_chunk_indices_p = attn_metadata.last_chunk_indices_p
            state_indices_tensor_p = attn_metadata.state_indices_tensor_p
            state_indices_tensor_d = attn_metadata.state_indices_tensor_d
            replayssm_state_indices_d = attn_metadata.replayssm_state_indices_d
            num_accepted_tokens = attn_metadata.num_accepted_tokens
            query_start_loc_d = attn_metadata.query_start_loc_d
            num_decodes = attn_metadata.num_decodes
            num_decode_tokens = attn_metadata.num_decode_tokens
            checkpoint_chunk_idx = attn_metadata.checkpoint_chunk_idx
            checkpoint_meta = attn_metadata.checkpoint_meta

        if attn_metadata is None:
            # V1 profile run -- warm up SSD kernels so that autotuning
            # completes before SSM cache allocation.
            self._warmup_ssd_kernels(projected_states)
            hidden_states_B_C = (
                hidden_states_B_C.transpose(0, 1).clone().transpose(0, 1)
            ).contiguous()
            hidden_states, _B, _C = self.split_hidden_states_B_C_fn(hidden_states_B_C)
            return hidden_states

        num_prefills = attn_metadata.num_prefills
        num_prefill_tokens = attn_metadata.num_prefill_tokens
        has_prefill = num_prefills > 0
        has_decode = num_decodes > 0
        num_actual_tokens = num_prefill_tokens + num_decode_tokens

        # Split along token dimension
        hidden_states_B_C_d, hidden_states_B_C_p = torch.split(
            hidden_states_B_C[:num_actual_tokens],
            [num_decode_tokens, num_prefill_tokens],
            dim=0,
        )
        dt_d, dt_p = torch.split(
            dt[:num_actual_tokens],
            [num_decode_tokens, num_prefill_tokens],
            dim=0,
        )

        preallocated_ssm_out_d, preallocated_ssm_out_p = torch.split(
            output[:num_actual_tokens],
            [num_decode_tokens, num_prefill_tokens],
            dim=0,
        )

        # Process prefill requests
        if has_prefill:
            # 2. Convolution sequence transformation
            # - It will read the initial states for every sequence,
            #   that has "has_initial_states_p" == True,
            #   from "cache_indices", using "state_indices_tensor_p".
            # - It writes the state at the sequence end to the "conv_state"
            #   cache in positions pointed to by "state_indices_tensor_p".
            x = hidden_states_B_C_p.transpose(
                0, 1
            )  # this is the form that causal-conv see
            hidden_states_B_C_p = causal_conv1d_fn(
                x,
                self.conv_weights,
                self.conv1d.bias,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=has_initial_states_p,
                cache_indices=state_indices_tensor_p,
                metadata=attn_metadata,
                query_start_loc=query_start_loc_p,
            ).transpose(0, 1)[:num_prefill_tokens]

            hidden_states_p, B_p, C_p = self.split_hidden_states_B_C_fn(
                hidden_states_B_C_p
            )

            # 3. State Space Model sequence transformation
            # NOTE: final output is an in-place update of out tensor
            assert preallocated_ssm_out_p is not None
            assert state_indices_tensor_p is not None
            has_checkpoints = checkpoint_chunk_idx is not None
            if self.use_flashinfer_prefill and not has_checkpoints:
                assert query_start_loc_p is not None
                mamba_chunk_scan_flashinfer(
                    hidden_states_p.view(
                        num_prefill_tokens,
                        self.num_heads // self.tp_size,
                        self.head_dim,
                    ),
                    dt_p,
                    self.A,
                    B_p.view(num_prefill_tokens, self.n_groups // self.tp_size, -1),
                    C_p.view(num_prefill_tokens, self.n_groups // self.tp_size, -1),
                    self.D_bf16(),
                    self.dt_bias,
                    query_start_loc_p,
                    preallocated_ssm_out_p.view(num_prefill_tokens, -1, self.head_dim),
                    ssm_state,
                    state_indices_tensor_p,
                    has_initial_states_p if prep_initial_states else None,
                )
            else:
                initial_states = None
                if has_initial_states_p is not None and prep_initial_states:
                    assert state_indices_tensor_p is not None
                    if ssm_state_quantized:
                        initial_states = dequantize_ssm_state(
                            ssm_state,
                            self.ssm_state_scale,
                            state_indices_tensor_p,
                            has_initial_states_p,
                        )
                    else:
                        initial_states = torch.where(
                            has_initial_states_p[:, None, None, None],
                            ssm_state[state_indices_tensor_p],
                            0,
                        )
                # Without checkpoints, the SSD scan writes each sequence's final
                # state straight into its ssm_state slot.
                varlen_states = mamba_chunk_scan_combined_varlen(
                    hidden_states_p.view(
                        num_prefill_tokens,
                        self.num_heads // self.tp_size,
                        self.head_dim,
                    ),
                    dt_p,
                    self.A,
                    B_p.view(num_prefill_tokens, self.n_groups // self.tp_size, -1),
                    C_p.view(num_prefill_tokens, self.n_groups // self.tp_size, -1),
                    chunk_size=chunk_size,
                    D=self.D,
                    z=None,
                    dt_bias=self.dt_bias,
                    seq_idx=seq_idx_p,
                    cu_seqlens=query_start_loc_p,
                    cu_chunk_seqlens=cu_chunk_seqlen_p,
                    last_chunk_indices=last_chunk_indices_p,
                    initial_states=initial_states,
                    return_intermediate_states=has_checkpoints,
                    dt_softplus=True,
                    dt_limit=self.time_step_limit,
                    out=preallocated_ssm_out_p.view(
                        num_prefill_tokens, -1, self.head_dim
                    ),
                    state_dtype=torch.float32
                    if ssm_state_quantized
                    else ssm_state.dtype,
                    final_states_out=None
                    if has_checkpoints or ssm_state_quantized
                    else ssm_state,
                    final_state_indices=None
                    if has_checkpoints or ssm_state_quantized
                    else state_indices_tensor_p,
                )

            if has_checkpoints:
                # update ssm states
                # - varlen state is a (num_chunks, nheads, headdim, dstate)
                #   tensor
                final_states = varlen_states[last_chunk_indices_p]
                assert checkpoint_meta is not None
                assert query_start_loc_p is not None
                self._checkpoint_exporter.export(
                    checkpoint_meta,
                    raw_qkv=x.transpose(0, 1),
                    conv_state=conv_state,
                    recurrent_checkpoint=None if ssm_state_quantized else varlen_states,
                    recurrent_state=None if ssm_state_quantized else ssm_state,
                    cu_seqlens=query_start_loc_p,
                    recurrent_rows=checkpoint_chunk_idx,
                )
                if not ssm_state_quantized:
                    ssm_state[state_indices_tensor_p] = final_states
            if ssm_state_quantized:
                self.store_quantized_ssm_state(
                    final_states if has_checkpoints else varlen_states,
                    state_indices_tensor_p,
                )
                if has_checkpoints:
                    assert checkpoint_meta is not None
                    self.store_quantized_ssm_state(
                        varlen_states,
                        checkpoint_meta.state_indices,
                        source_indices=checkpoint_chunk_idx,
                    )
            if (
                ring_start is not None
                and not self.use_replayssm_trackers
                and self._plans_replayssm_decode
            ):
                # Triton decode appends to the ring that prefill leaves empty.
                ring_start.index_fill_(0, state_indices_tensor_p.long(), 0)

        # Process decode requests
        if has_decode:
            assert state_indices_tensor_d is not None

            # 2. Convolution sequence transformation
            hidden_states_B_C_d = causal_conv1d_update(
                hidden_states_B_C_d,
                conv_state,
                self.conv_weights,
                self.conv1d.bias,
                self.activation,
                conv_state_indices=state_indices_tensor_d,
                num_accepted_tokens=num_accepted_tokens,
                query_start_loc=query_start_loc_d,
                # ReplaySSM keeps one physical state block while a speculative
                # decode call still processes the full target + draft window.
                max_query_len=(
                    1 + self.num_spec
                    if self.use_replayssm and use_spec_decode
                    else state_indices_tensor_d.size(-1)
                ),
            )

            hidden_states_d, B_d, C_d = self.split_hidden_states_B_C_fn(
                hidden_states_B_C_d
            )

            # 3. State Space Model sequence transformation
            n_groups = self.n_groups // self.tp_size
            A_d = (
                self.A[:, None, ...][:, :, None]
                .expand(-1, self.head_dim, self.ssm_state_size)
                .to(dtype=torch.float32)
            )
            if self.has_time_step_limit:
                # Recurrent SSU kernels have no dt_limit argument, so apply
                # bias, softplus, and clamping here and pass a zero bias with
                # dt_softplus=False to the kernel.
                dt_d = (
                    torch.nn.functional.softplus(dt_d.float() + self.dt_bias.float())
                    .clamp(
                        min=self.time_step_limit[0],
                        max=self.time_step_limit[1],
                    )
                    .to(dt_d.dtype)
                )
                assert self._zero_dt_bias is not None
                dt_bias = self._zero_dt_bias[:, None, ...].expand(-1, self.head_dim)
                dt_softplus = False
            else:
                dt_bias = self.dt_bias[:, None, ...].expand(-1, self.head_dim)
                dt_softplus = True
            dt_d = dt_d[:, :, None].expand(-1, -1, self.head_dim)
            D_d = self.D[:, None, ...].expand(-1, self.head_dim)
            B_d = B_d.view(-1, n_groups, B_d.shape[1] // n_groups)
            C_d = C_d.view(-1, n_groups, C_d.shape[1] // n_groups)
            hidden_states_d = hidden_states_d.view(
                -1, self.num_heads // self.tp_size, self.head_dim
            )

            assert preallocated_ssm_out_d is not None
            # - the hidden is reshaped into (bs, num_heads, head_dim)
            # - mamba_cache_params.ssm_state's slots will be selected
            #   using state_indices_tensor_d
            # NOTE: final output is an in-place update of out tensor
            preallocated_ssm_out_d = preallocated_ssm_out_d.view(
                num_decode_tokens, -1, self.head_dim
            )
            if self.use_replayssm:
                assert self.replayssm_buffer_len is not None
                if self.use_replayssm_trackers:
                    # Both kernels replay a window of ring_len - (1 + num_spec).
                    assert x_cache is not None
                    assert (
                        x_cache.size(2) == self.replayssm_buffer_len + 1 + self.num_spec
                    )
                if self.mamba_config.backend == MambaBackendEnum.FLASHINFER:
                    assert ring_start is not None
                    assert prev_num_accepted is not None
                    assert attn_metadata.replayssm_scratch is not None
                    fi_cu_seqlens = query_start_loc_d
                    fi_max_seqlen = None
                    if use_spec_decode:
                        spec_query_len = 1 + self.num_spec
                        fi_max_seqlen = spec_query_len
                        assert replayssm_state_indices_d is not None
                        decode_batch = replayssm_state_indices_d.size(0)
                        if num_decode_tokens == decode_batch * spec_query_len:
                            hidden_states_d = _view_mtp_decode_tensor(
                                hidden_states_d, decode_batch, spec_query_len
                            )
                            dt_d = _view_mtp_decode_tensor(
                                dt_d, decode_batch, spec_query_len
                            )
                            B_d = _view_mtp_decode_tensor(
                                B_d, decode_batch, spec_query_len
                            )
                            C_d = _view_mtp_decode_tensor(
                                C_d, decode_batch, spec_query_len
                            )
                            preallocated_ssm_out_d = _view_mtp_decode_tensor(
                                preallocated_ssm_out_d,
                                decode_batch,
                                spec_query_len,
                            )
                            fi_cu_seqlens = None
                            fi_max_seqlen = None
                    if self._replayssm_rand_seeds is not None:
                        self._replayssm_rand_seeds.random_(0, 2**32)
                    selective_state_update_replayssm_flashinfer(
                        ssm_state,
                        hidden_states_d,
                        dt_d,
                        A_d,
                        B_d,
                        C_d,
                        preallocated_ssm_out_d,
                        x_cache,
                        B_cache,
                        dt_cache,
                        ring_start,
                        prev_num_accepted,
                        D=D_d,
                        dt_bias=dt_bias,
                        dt_softplus=dt_softplus,
                        state_batch_indices=replayssm_state_indices_d,
                        scratch=attn_metadata.replayssm_scratch,
                        enable_stochastic_rounding=(
                            self.mamba_config.enable_stochastic_rounding
                        ),
                        stochastic_rounding_philox_rounds=(
                            self.mamba_config.stochastic_rounding_philox_rounds
                        ),
                        rand_seed=self._replayssm_rand_seed,
                        cu_seqlens=fi_cu_seqlens,
                        max_seqlen=fi_max_seqlen,
                        enable_pdl=False,
                        state_scale=self.ssm_state_scale
                        if ssm_state_quantized
                        else None,
                    )
                elif self.use_replayssm_trackers:
                    assert ring_start is not None
                    assert prev_num_accepted is not None
                    assert replayssm_state_indices_d is not None
                    assert query_start_loc_d is not None
                    selective_state_update_replayssm_spec(
                        ssm_state,
                        x_cache,
                        B_cache,
                        dt_cache,
                        ring_start,
                        prev_num_accepted,
                        hidden_states_d,
                        dt_d,
                        A_d,
                        B_d,
                        C_d,
                        preallocated_ssm_out_d,
                        cu_seqlens=query_start_loc_d,
                        max_seqlen=1 + self.num_spec,
                        state_batch_indices=replayssm_state_indices_d,
                        D=D_d,
                        dt_bias=dt_bias,
                        dt_softplus=dt_softplus,
                    )
                else:
                    assert ring_start is not None
                    assert attn_metadata.write_pos_d is not None
                    assert attn_metadata.is_flush_d is not None
                    if self._plans_replayssm_decode:
                        # Plan this step once per cache group: every layer of
                        # the group reads the same write_pos/is_flush rows.
                        plan_replayssm_decode(
                            ring_start,
                            state_indices_tensor_d,
                            attn_metadata.write_pos_d,
                            attn_metadata.is_flush_d,
                            buffer_len=self.replayssm_buffer_len,
                            seq_lens=attn_metadata.replayssm_seq_lens_d,
                            align_block_size=attn_metadata.replayssm_align_block_size,
                        )
                    selective_state_update_replayssm_output_only(
                        ssm_state,
                        hidden_states_d,
                        dt_d,
                        A_d,
                        B_d,
                        C_d,
                        D_d,
                        dt_bias,
                        dt_softplus=dt_softplus,
                        x_cache=x_cache,
                        dt_cache=dt_cache,
                        B_cache=B_cache,
                        bc_pre=attn_metadata.bc_pre_scratch,
                        write_pos=attn_metadata.write_pos_d,
                        is_flush=attn_metadata.is_flush_d,
                        max_cache_len=self.replayssm_buffer_len,
                        state_batch_indices=state_indices_tensor_d,
                        out=preallocated_ssm_out_d,
                        enable_stochastic_rounding=(
                            self.mamba_config.enable_stochastic_rounding
                        ),
                        cache_philox_rounds=(
                            self.mamba_config.stochastic_rounding_philox_rounds
                        ),
                    )
            else:
                selective_state_update(
                    ssm_state,
                    hidden_states_d,
                    dt_d,
                    A_d,
                    B_d,
                    C_d,
                    D_d,
                    dt_bias,
                    dt_softplus=dt_softplus,
                    state_batch_indices=state_indices_tensor_d,
                    dst_state_batch_indices=state_indices_tensor_d,
                    out=preallocated_ssm_out_d,
                    num_accepted_tokens=num_accepted_tokens,
                    cu_seqlens=query_start_loc_d,
                    is_blackwell=self.is_blackwell,
                )

    def get_cache_checkpoint_alignment(self) -> int | None:
        # The block-boundary state can be exported from inside one forward
        # pass, so the scheduler need not split the prefill; every reader
        # acts on this only with prefix caching. The metadata builder puts a chunk
        # end exactly on the checkpoint, so any token position works.
        return 1

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        assert self.model_config is not None
        assert self.cache_config is not None
        base_dtype = MambaStateDtypeCalculator.mamba2_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )
        if self.use_replayssm:
            return MambaStateDtypeCalculator.append_replayssm_ring(
                base_dtype, self.model_config.dtype
            )
        return base_dtype

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        assert self.cache_config is not None
        tp_world_size = get_tensor_model_parallel_world_size()
        base_shape = MambaStateShapeCalculator.mamba2_state_shape(
            intermediate_size=self.intermediate_size,
            tp_world_size=tp_world_size,
            n_groups=self.n_groups,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            state_size=self.ssm_state_size,
            conv_kernel=self.conv_kernel_size,
            num_spec=self.num_spec,
            mamba_ssm_cache_dtype=self.cache_config.mamba_ssm_cache_dtype,
        )
        if self.use_replayssm:
            assert self.replayssm_buffer_len is not None
            return MambaStateShapeCalculator.append_replayssm_ring(
                base_shapes=base_shape,
                n_groups=self.n_groups,
                tp_world_size=tp_world_size,
                logical_window=self.replayssm_buffer_len,
                backend=self.mamba_config.backend,
                num_speculative_tokens=self.num_spec,
            )
        return base_shape

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> MambaSpec:
        spec = super().get_kv_cache_spec(vllm_config)
        if len(spec.shapes) != 2:
            return spec
        # The conv state is `x | B | C`, with `x` as long as the
        # `[heads, head_dim, state]` temporal state's heads.
        conv, temporal = spec.shapes
        x = temporal[0] * temporal[1]
        groups = (conv[0 if is_conv_state_dim_first() else 1] - x) // 2
        return create_conv_temporal_state_spec(
            spec,
            {"x": x, "B": groups, "C": groups},
            conv_part_max_tp_shards=dict.fromkeys("BC", self.model_n_groups),
        )

    @property
    def ssm_state_scale(self) -> torch.Tensor:
        """FP32 decode scale per SSM state row (8-bit SSM state only)."""
        assert self.ssm_state_quantized
        return self.kv_cache[2]

    def store_quantized_ssm_state(
        self,
        states: torch.Tensor,
        state_indices: torch.Tensor,
        source_indices: torch.Tensor | None = None,
    ) -> None:
        """Encode FP32 prefill states into the 8-bit SSM state and its scales."""
        quantize_ssm_state(
            states,
            self.kv_cache[1],
            self.ssm_state_scale,
            state_indices,
            source_indices,
        )

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.MAMBA2

    def make_replayssm_materializer(
        self, layers: Sequence[Self], plan: ReplaySSMPlan
    ) -> Callable[[int], None]:
        assert all(layer.A.dtype == self.A.dtype for layer in layers), (
            "ReplaySSM trackers require equal materialization geometry"
        )
        if self.use_flashinfer_replayssm:
            # FlashInfer reads the SSM state and the x and B rings with 16-byte
            # copies. The page layout makes them aligned for supported models;
            # fail clearly instead of faulting inside the kernel otherwise.
            for layer in layers:
                for name, state in zip(
                    ("ssm state", "x ring", "B ring"),
                    (layer.kv_cache[1], *layer.kv_cache[-4:-2]),
                ):
                    slot_stride = state.stride(0) * state.element_size()
                    if state.data_ptr() % 16 or slot_stride % 16:
                        raise ValueError(
                            f"FlashInfer ReplaySSM needs a 16-byte-aligned {name}, "
                            f"but layer {layer.prefix} has base address "
                            f"{state.data_ptr():#x} and slot stride {slot_stride} "
                            "bytes: this model's Mamba page layout is not aligned."
                        )
        # Per layer: the SSM state's and the x, B and dt rings' base pointers and
        # slot strides, then A. The rings precede the ring trackers, the last state.
        tables: list[torch.Tensor] = []
        for idx in (1, -4, -3, -2):
            states = [layer.kv_cache[idx] for layer in layers]
            tables += [_cuda_i64_ptrs(states), _cuda_i64_slot_strides(states)]
        tables.append(_cuda_i64_ptrs([layer.A for layer in layers]))
        state, x_ring, B_ring = self.kv_cache[1], self.kv_cache[-4], self.kv_cache[-3]
        state_dtype, input_dtype, A_dtype = state.dtype, x_ring.dtype, self.A.dtype
        num_heads, dim, dstate = state.shape[1:]
        heads_per_group = num_heads // B_ring.size(1)
        ring_buffer_len = x_ring.size(2)

        if not self.use_flashinfer_replayssm:

            def materialize(num_reqs: int) -> None:
                replayssm_materialize(
                    *tables,
                    *plan,
                    num_reqs=num_reqs,
                    state_dtype=state_dtype,
                    input_dtype=input_dtype,
                    matrixA_dtype=A_dtype,
                    num_heads=num_heads,
                    dim=dim,
                    dstate=dstate,
                    heads_per_group=heads_per_group,
                    ring_buffer_len=ring_buffer_len,
                )

            return materialize

        device = state.device
        if self.ssm_state_quantized:
            # 8-bit SSM state: each layer's FP32 scale page.
            scales = [layer.ssm_state_scale for layer in layers]
            tables += [_cuda_i64_ptrs(scales), _cuda_i64_slot_strides(scales)]
        else:
            zero_table = torch.zeros(len(layers), dtype=torch.int64, device=device)
            tables += [zero_table, zero_table]
        mamba_config = self.mamba_config
        max_window = self.replayssm_buffer_len
        assert max_window is not None

        def materialize_flashinfer(num_reqs: int) -> None:
            rand_seed = None
            philox_rounds = 0
            if mamba_config.enable_stochastic_rounding:
                rand_seed = torch.randint(
                    0, 2**32, (1,), device=device, dtype=torch.int64
                )
                philox_rounds = mamba_config.stochastic_rounding_philox_rounds or 10
            _load_flashinfer_replayssm_materialize()(
                *tables,
                *plan,
                state_dtype=state_dtype,
                input_dtype=input_dtype,
                matrixA_dtype=A_dtype,
                dim=dim,
                dstate=dstate,
                num_heads=num_heads,
                heads_per_group=heads_per_group,
                max_window=max_window,
                ring_buffer_len=ring_buffer_len,
                pad_slot_id=NULL_BLOCK_ID,
                rand_seed=rand_seed,
                philox_rounds=philox_rounds,
            )

        return materialize_flashinfer

    def replayssm_prefilling_rows(
        self, attn_metadata: object, num_reqs: int
    ) -> torch.Tensor:
        assert isinstance(attn_metadata, Mamba2AttentionMetadata)
        # Decodes run first; every later row rewrote its canonical state.
        return torch.arange(num_reqs, device="cpu") >= attn_metadata.num_decodes


@cache
def _load_flashinfer_replayssm_materialize() -> Callable[..., None]:
    try:
        from flashinfer.mamba.replayssm_materialize import (
            replayssm_materialize as flashinfer_replayssm_materialize,
        )
    except ImportError as e:
        raise ImportError(
            "FlashInfer ReplaySSM prefix caching requires "
            "flashinfer.mamba.replayssm_materialize"
        ) from e
    return flashinfer_replayssm_materialize


@eager_break_during_capture
def mamba_mixer2(
    projected_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    layer_name = _resolve_layer_name(layer_name)
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    self.conv_ssm_forward(projected_states=projected_states, output=output)


direct_register_custom_op(
    op_name="mamba_mixer2",
    op_func=mamba_mixer2,
    mutates_args=["output"],
)
