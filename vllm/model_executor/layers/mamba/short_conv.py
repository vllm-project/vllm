# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from dataclasses import replace

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, ModelConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter
from vllm.model_executor.layers.mamba.mamba_utils import (
    ConvComponentSpec,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import MambaSpec


# --8<-- [start:short_conv]
@PluggableLayer.register("short_conv")
class ShortConv(MambaBase, PluggableLayer):
    # --8<-- [end:short_conv]

    def __init__(
        self,
        config,
        dim: int,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.conv_dim = dim
        self.L_cache = config.conv_L_cache
        self.bias = config.conv_bias
        self._checkpoint_exporter = MambaPrefillCheckpointExporter(
            state_len=self.L_cache - 1
        )

        self.conv = ColumnParallelLinear(
            input_size=self.L_cache,
            output_size=dim,
            bias=self.bias,
            prefix=f"{prefix}.conv1d",
        )
        # unsqueeze to fit conv1d weights shape into the linear weights shape.
        # Can't do this in `weight_loader` since it already exists in
        # `ColumnParallelLinear` and `set_weight_attrs`
        # doesn't allow to override it
        self.conv.weight.data = self.conv.weight.data.unsqueeze(1)

        self.in_proj = MergedColumnParallelLinear(
            input_size=dim,
            output_sizes=[dim] * 3,
            bias=self.bias,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj",
        )
        self.out_proj = RowParallelLinear(
            input_size=dim,
            output_size=dim,
            bias=self.bias,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )

        vllm_config = get_current_vllm_config()
        self.num_spec = vllm_config.num_speculative_tokens
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
        self.kv_cache = (torch.tensor([]),)

        self.model_config = model_config
        self.cache_config = cache_config
        self.prefix = prefix

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ):
        # Reference torch causal conv1d; runs on all CPU platforms. AMX kernels
        # for causal conv can be plugged in here later.
        from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
            causal_conv1d_fn_cpu as causal_conv1d_torch,
        )
        from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
            causal_conv1d_update_cpu,
            causal_conv1d_update_torch,
        )
        from vllm.platforms import CpuArchEnum, current_platform

        forward_context = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        attn_metadata: AttentionMetadata | None = None
        if attn_metadata_raw is not None:
            assert isinstance(attn_metadata_raw, dict)
            attn_metadata = attn_metadata_raw.get(self.prefix)
            assert attn_metadata is None or isinstance(
                attn_metadata, ShortConvAttentionMetadata
            )

        BCx, _ = self.in_proj(hidden_states)
        B, C, x = BCx.chunk(3, dim=-1)

        # (dim, kernel_size) — same reshape as forward_cuda
        conv_weights = self.conv.weight.view(
            self.conv.weight.size(0), self.conv.weight.size(2)
        )

        if attn_metadata is None:
            # Profile run — output value doesn't matter
            Bx = (B * x).contiguous()
            output_tensor, _ = self.out_proj(C * Bx)
            output[: hidden_states.shape[0]] = output_tensor
            return

        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )  # (num_blocks, dim, state_len)

        num_prefills = attn_metadata.num_prefills
        num_decodes = attn_metadata.num_decode_tokens
        num_prefill_tokens = attn_metadata.num_prefill_tokens
        has_prefill = num_prefills > 0
        has_decode = num_decodes > 0
        num_actual_tokens = num_decodes + num_prefill_tokens

        B_d, B_p = torch.split(
            B[:num_actual_tokens], [num_decodes, num_prefill_tokens], dim=0
        )
        C_d, C_p = torch.split(
            C[:num_actual_tokens], [num_decodes, num_prefill_tokens], dim=0
        )
        x_d, x_p = torch.split(
            x[:num_actual_tokens], [num_decodes, num_prefill_tokens], dim=0
        )

        conv_output_list = []

        if has_prefill:
            assert attn_metadata.state_indices_tensor_p is not None
            Bx_p = (B_p * x_p).transpose(0, 1)  # (dim, num_prefill_tokens)
            out_p = causal_conv1d_torch(
                Bx_p,
                conv_weights,
                self.conv.bias,
                conv_state,
                attn_metadata.query_start_loc_p,
                attn_metadata.state_indices_tensor_p.flatten(),
                attn_metadata.has_initial_states_p,
                activation=None,
            ).transpose(0, 1)[:num_prefill_tokens]  # (num_prefill_tokens, dim)
            conv_output_list.append(C_p * out_p)

        if has_decode:
            assert attn_metadata.state_indices_tensor_d is not None
            state_indices_d = attn_metadata.state_indices_tensor_d.flatten()
            Bx_d = B_d * x_d  # (num_decodes, dim)
            if current_platform.get_cpu_architecture() == CpuArchEnum.ARM:
                state_indices_long = state_indices_d.to(torch.long)
                valid_pos = torch.nonzero(
                    state_indices_long > NULL_BLOCK_ID, as_tuple=True
                )[0]
                if valid_pos.numel() == state_indices_long.numel():
                    conv_state_view = conv_state.index_select(0, state_indices_long)
                    out_d = causal_conv1d_update_torch(
                        Bx_d.unsqueeze(-1),
                        conv_state_view,
                        conv_weights,
                        self.conv.bias,
                        activation=None,
                    ).squeeze(-1)
                    conv_state.index_copy_(0, state_indices_long, conv_state_view)
                else:
                    out_d = torch.zeros_like(Bx_d)
                    if valid_pos.numel() > 0:
                        valid_indices = state_indices_long.index_select(0, valid_pos)
                        conv_state_view = conv_state.index_select(0, valid_indices)
                        valid_out = causal_conv1d_update_torch(
                            Bx_d.index_select(0, valid_pos).unsqueeze(-1),
                            conv_state_view,
                            conv_weights,
                            self.conv.bias,
                            activation=None,
                        ).squeeze(-1)
                        conv_state.index_copy_(0, valid_indices, conv_state_view)
                        out_d.index_copy_(0, valid_pos, valid_out)
            else:
                out_d = causal_conv1d_update_cpu(
                    Bx_d,
                    conv_state,
                    conv_weights,
                    self.conv.bias,
                    activation=None,
                    conv_state_indices=state_indices_d,
                )
            conv_output_list.insert(0, C_d * out_d)

        hidden_states_out = torch.vstack(conv_output_list)
        output[:num_actual_tokens], _ = self.out_proj(hidden_states_out)

    def forward(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ):
        torch.ops.vllm.short_conv(
            hidden_states,
            output,
            self.prefix,
        )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        output: torch.Tensor,
    ):
        forward_context = get_forward_context()
        # ShortConvAttentionMetadata contains metadata necessary for the
        # short_conv triton kernels to operate in continuous batching and in
        # chunked prefill modes; they are computed at top-level model forward
        # since they stay the same and reused for all mamba layers in the same
        # iteration.
        attn_metadata_raw = forward_context.attn_metadata
        attn_metadata: AttentionMetadata | None = None
        if attn_metadata_raw is not None:
            assert isinstance(attn_metadata_raw, dict)
            attn_metadata = attn_metadata_raw.get(self.prefix)
        if attn_metadata is not None:
            assert isinstance(attn_metadata, ShortConvAttentionMetadata)
            conv_state = (
                self.kv_cache[0]
                if is_conv_state_dim_first()
                else self.kv_cache[0].transpose(-1, -2)
            )
            state_indices_tensor_p = attn_metadata.state_indices_tensor_p
            state_indices_tensor_d = attn_metadata.state_indices_tensor_d
            has_initial_states_p = attn_metadata.has_initial_states_p
            query_start_loc_p = attn_metadata.query_start_loc_p
            num_accepted_tokens = attn_metadata.num_accepted_tokens
            query_start_loc_d = attn_metadata.query_start_loc_d

        BCx, _ = self.in_proj(hidden_states)

        B, C, x = BCx.chunk(3, dim=-1)

        conv_weights = self.conv.weight.view(
            self.conv.weight.size(0), self.conv.weight.size(2)
        )

        if attn_metadata is None:
            # V1 profile run
            Bx = (B * x).contiguous()
            hidden_states = C * Bx
            contextualized_states, _ = self.out_proj(hidden_states)
            return contextualized_states

        num_prefills = attn_metadata.num_prefills  # request count
        num_decodes = attn_metadata.num_decode_tokens  # token count (=request)
        num_prefill_tokens = attn_metadata.num_prefill_tokens  # token count
        has_prefill = num_prefills > 0
        has_decode = num_decodes > 0
        num_actual_tokens = num_decodes + num_prefill_tokens

        # NOTE: V1 puts decode before prefill
        # Separate prefill and decode by splitting varlen input
        # Split along token dimension
        B_d, B_p = torch.split(
            B[:num_actual_tokens],
            [num_decodes, num_prefill_tokens],
            dim=0,
        )
        C_d, C_p = torch.split(
            C[:num_actual_tokens],
            [num_decodes, num_prefill_tokens],
            dim=0,
        )
        x_d, x_p = torch.split(
            x[:num_actual_tokens],
            [num_decodes, num_prefill_tokens],
            dim=0,
        )
        conv_output_list = []

        if has_prefill:
            Bx_p = (B_p * x_p).transpose(0, 1)
            Bx = causal_conv1d_fn(
                Bx_p,
                conv_weights,
                self.conv.bias,
                activation=None,
                conv_states=conv_state,
                has_initial_state=has_initial_states_p,
                cache_indices=state_indices_tensor_p,
                metadata=attn_metadata,
                query_start_loc=query_start_loc_p,
            ).transpose(0, 1)[:num_prefill_tokens]
            if attn_metadata.checkpoint is not None:
                assert query_start_loc_p is not None
                self._checkpoint_exporter.export(
                    attn_metadata.checkpoint,
                    raw_qkv=Bx_p.transpose(0, 1),
                    conv_state=conv_state,
                    cu_seqlens=query_start_loc_p,
                )

            y = C_p * Bx
            conv_output_list.append(y)

        if has_decode:
            Bx_d = (B_d * x_d).contiguous()
            if num_accepted_tokens is not None:
                # Speculative decode: the verify step feeds >1 query token per
                # decode request, so use the spec-aware conv update path
                # (mirrors mamba_mixer2). state_indices_tensor_d is
                # (num_decodes, 1 + num_spec_tokens) here.
                assert state_indices_tensor_d is not None
                Bx = causal_conv1d_update(
                    Bx_d,
                    conv_state,
                    conv_weights,
                    self.conv.bias,
                    activation=None,
                    conv_state_indices=state_indices_tensor_d,
                    num_accepted_tokens=num_accepted_tokens,
                    query_start_loc=query_start_loc_d,
                    max_query_len=state_indices_tensor_d.size(-1),
                )
            else:
                # Non-spec decode
                Bx = causal_conv1d_update(
                    Bx_d,
                    conv_state,
                    conv_weights,
                    self.conv.bias,
                    activation=None,
                    conv_state_indices=state_indices_tensor_d,
                )
            y = C_d * Bx
            conv_output_list.insert(0, y)

        # Merge prefill and decode outputs before passing to gated MLP
        hidden_states = torch.vstack(conv_output_list)

        # Final linear projection
        output[:num_actual_tokens], _ = self.out_proj(hidden_states)

    def get_cache_checkpoint_alignment(self) -> int | None:
        # The window ending at a checkpoint is a copy of its last inputs, so
        # any position works; the CPU path has no export.
        return None if current_platform.is_cpu() else 1

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        assert self.model_config is not None
        assert self.cache_config is not None
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
        )

    def get_state_shape(self) -> tuple[tuple[int, ...]]:
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=get_tensor_model_parallel_world_size(),
            intermediate_size=self.conv_dim,
            conv_kernel=self.L_cache,
            num_spec=self.num_spec,
        )

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> MambaSpec:
        spec = super().get_kv_cache_spec(vllm_config)
        if spec.tp_replicated:
            return spec
        dim_first = is_conv_state_dim_first()
        dim, state_len = spec.shapes[0] if dim_first else spec.shapes[0][::-1]
        conv_spec = ConvComponentSpec(
            block_size=spec.block_size,
            parts=(("conv", dim),),
            state_len=state_len,
            element_bytes=spec.dtypes[0].itemsize,
            dim_first=dim_first,
        )
        return replace(spec, component_specs=(("conv", conv_spec),))

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.SHORT_CONV


@eager_break_during_capture
def short_conv(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    forward_context: ForwardContext = get_forward_context()
    self = forward_context.no_compile_layers[layer_name]
    if not current_platform.is_cpu():
        self.forward_cuda(hidden_states=hidden_states, output=output)
    else:
        self.forward_native(hidden_states=hidden_states, output=output)


direct_register_custom_op(
    op_name="short_conv",
    op_func=short_conv,
    mutates_args=["output"],
)
