# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-resident Qwen4Exp position-learning enhancement layers."""

import os
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm import envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CacheConfig, ModelConfig, VllmConfig, get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointExporter,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_shard
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionBackend,
    PleShortConvAttentionMetadata,
)
from vllm.v1.worker.gpu.spec_decode.tree import tree_from_config

from ..common.ops.ple import ple_conv, ple_conv_tree, ple_gate
from .ngram_embedding import Qwen4ExpNGramEmbedding
from .ple_tree import tree_conv_kwargs, tree_state_indices

logger = init_logger(__name__)


class Qwen4ExpPLEGroupedNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float,
        group_size: int | None,
        dtype: torch.dtype | None,
    ) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by "
                f"group_size ({group_size})"
            )
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        if self.group_size is None:
            variance = hidden_states.square().mean(dim=-1, keepdim=True)
            normalized = hidden_states * torch.rsqrt(variance + self.eps)
        else:
            grouped = hidden_states.unflatten(
                -1, (hidden_states.shape[-1] // self.group_size, self.group_size)
            )
            variance = grouped.square().mean(dim=-1, keepdim=True)
            normalized = (grouped * torch.rsqrt(variance + self.eps)).flatten(-2)
        return (normalized * (1.0 + self.weight.float())).to(input_dtype)


class Qwen4ExpPLEV8Projection(MergedColumnParallelLinear):
    """Keep the optional packed BF16 weights with the replicated K/V projection."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ple_v8 = None
        self.register_buffer("_ple_v8_packed", None, persistent=False)

    def process_weights_after_loading(self) -> None:
        if (
            type(self.quant_method) is not UnquantizedLinearMethod
            or self.bias is not None
        ):
            self._ple_v8 = None
            return
        weight = getattr(self, "weight", None)
        if not (
            weight is not None
            and weight.is_cuda
            and not torch.version.hip
            and weight.dtype == torch.bfloat16
            and weight.shape == (12800, 2560)
            and weight.is_contiguous()
            and torch.cuda.get_device_capability(weight.device) == (12, 0)
            and torch.cuda.get_device_properties(weight.device).multi_processor_count
            == 188
        ):
            self._ple_v8 = None
            return
        from vllm.models.qwen4_exp.nvidia.ops.ple_kv_v8 import Projection, pack_weights

        if self._ple_v8 is None:
            import vllm

            image = Path(vllm.__file__).resolve().parent / "q38_ple_kv_v8.cubin"
            if not image.is_file():
                return
            try:
                self._ple_v8 = Projection(weight.device, image)
            except (OSError, RuntimeError) as error:
                logger.warning("Could not load optional V8 PLE projection: %s", error)
                return
        # Preserve the destination address used by graphs across a weight update.
        self._ple_v8_packed = pack_weights(weight.detach(), self._ple_v8_packed)


class Qwen4ExpPLELayer(nn.Module, MambaBase):
    _tree_num_nodes: int | None = None

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        vllm_config: VllmConfig,
        layer_idx: int = 0,
        ple_dense_layer_id: int | None = None,
        prefix: str = "",
        use_sequence_parallel: bool = False,
    ) -> None:
        super().__init__()
        self.use_sequence_parallel = use_sequence_parallel
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.model_config: ModelConfig = model_config
        self.cache_config: CacheConfig = cache_config
        self.layer_idx = layer_idx
        self.ple_dense_layer_id = (
            int(ple_dense_layer_id)
            if ple_dense_layer_id is not None
            else int(layer_idx)
        )
        self.prefix = prefix
        self.hidden_size = int(config.hidden_size)
        self.hc_count = config.hc_count
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.conv_kernel_size = int(config.ple_conv_kernel_size)
        self.short_conv_dilation = int(config.ngram_size)
        self.conv_state_len = (self.conv_kernel_size - 1) * self.short_conv_dilation
        # The conv window ending at a checkpoint is a copy of its last inputs.
        self._checkpoint_exporter = MambaPrefillCheckpointExporter(
            state_len=self.conv_state_len
        )
        self.num_spec_tokens = vllm_config.num_speculative_tokens
        spec_tree = tree_from_config(vllm_config)
        if spec_tree is not None:
            self._tree_num_nodes = spec_tree.num_nodes
        self.activation = "silu"
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config,
            int(config.ple_embed_dim),
            self.ple_dense_layer_id,
            vllm_config.scheduler_config.max_num_batched_tokens,
            data_parallel_rank=vllm_config.parallel_config.data_parallel_rank,
            prefix=f"{prefix}.ple_embedding",
            quant_config=quant_config,
            params_dtype=model_config.dtype,
            use_sequence_parallel=self.use_sequence_parallel,
        )
        # Projection weights stay replicated even when their token rows are sharded.
        enable_v8_projection = (
            os.getenv("Q38_PLE_KV_V8") == "1"
            and self.layer_idx == 1
            and not self.use_sequence_parallel
            and vllm_config.parallel_config.tensor_parallel_size == 1
            and vllm_config.lora_config is None
            and not envs.VLLM_BATCH_INVARIANT
            and vllm_config.offload_config.uva.cpu_offload_gb == 0
            and vllm_config.offload_config.prefetch.offload_group_size == 0
            and os.getenv("Q38_DDTREE_KC") == "6"
            and getattr(vllm_config.speculative_config, "speculative_token_tree", None)
            == "dynamic:7:7:2"
        )
        projection_cls = (
            Qwen4ExpPLEV8Projection
            if enable_v8_projection
            else MergedColumnParallelLinear
        )
        self.kv_proj = projection_cls(
            int(config.ple_embed_dim),
            [self.hc_hidden_size, self.hidden_size],
            bias=False,
            params_dtype=model_config.dtype,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_proj",
            disable_tp=True,
        )
        norm_args = (
            self.hc_hidden_size,
            config.rms_norm_eps,
            self.hidden_size,
            model_config.dtype,
        )
        self.norm_key = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.norm_query = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.norm_conv = Qwen4ExpPLEGroupedNorm(*norm_args)
        self.conv1d = nn.Conv1d(
            self.hc_hidden_size,
            self.hc_hidden_size,
            self.conv_kernel_size,
            groups=self.hc_hidden_size,
            padding=self.conv_state_len,
            dilation=self.short_conv_dilation,
            bias=False,
            dtype=model_config.dtype,
        )
        nn.init.zeros_(self.conv1d.weight)
        self.conv1d.weight._no_reinit = True
        self.kv_cache = (torch.tensor([]),)
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    @property
    def _ple_v8(self):
        return getattr(self.kv_proj, "_ple_v8", None)

    def _dequantize_embeddings(
        self,
        embeddings: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Dequantize PLE lookup output."""
        return self.ple_embedding.ngram_embedding.dequantize(
            embeddings,
            output_dtype,
        )

    def start_prefetch(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> None:
        """Start the pinned PLE lookup while the preceding decoder layer runs."""
        self.ple_embedding.start_prefetch(input_ids, query_start_loc, ngram_context)

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.SHORT_CONV

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return True

    def get_attn_backend(self) -> type[PleShortConvAttentionBackend]:
        return PleShortConvAttentionBackend

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            self.model_config.dtype, self.cache_config.mamba_cache_dtype
        )

    def get_state_shape(self) -> Sequence[tuple[int, ...]]:
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=self.hc_hidden_size,
            conv_kernel=self.conv_state_len + 1,
            num_spec=self.num_spec_tokens,
        )

    def get_cache_checkpoint_alignment(self) -> int | None:
        return 1

    def _short_conv_dilated_dispatch(
        self,
        inputs: torch.Tensor,
        residual: torch.Tensor,
        outer_residual: torch.Tensor | None,
        metadata: PleShortConvAttentionMetadata,
        conv_state: torch.Tensor,
        conv_weights: torch.Tensor,
    ) -> None:
        num_prefills = metadata.num_prefills
        num_decodes = metadata.num_decodes
        num_decode_tokens = metadata.num_decode_tokens
        num_prefill_tokens = metadata.num_prefill_tokens
        has_prefill = num_prefills > 0
        has_decode = num_decodes > 0
        has_spec = metadata.spec_sequence_masks is not None
        has_non_spec = has_prefill or has_decode
        inputs = inputs[: metadata.num_actual_tokens]
        residual = residual[: metadata.num_actual_tokens]
        if outer_residual is not None:
            outer_residual = outer_residual[: metadata.num_actual_tokens]

        spec_token_indices = None
        non_spec_token_indices = None
        if has_spec and has_non_spec:
            assert metadata.spec_token_indx is not None
            assert metadata.non_spec_token_indx is not None
            spec_token_indices = metadata.spec_token_indx
            non_spec_token_indices = metadata.non_spec_token_indx

        if has_spec:
            assert metadata.spec_state_indices_tensor is not None
            query_start_loc = metadata.spec_query_start_loc
            num_accepted_tokens = metadata.num_accepted_tokens
            assert query_start_loc is not None
            assert num_accepted_tokens is not None
            if self._tree_num_nodes is not None:
                # Tree speculative decoding: every spec step keeps one
                # state column per draft node, so the next step can continue
                # from any accepted node. Tree verify batches take their taps
                # along each node's root path (static tree, or the per-request
                # run-time topology of a dynamic tree); other spec steps (e.g.
                # decode rows without drafts) are chains in the same column
                # layout.
                ple_conv_tree(
                    inputs=inputs,
                    residual=residual,
                    conv_state=conv_state,
                    conv_weights=conv_weights,
                    state_indices=tree_state_indices(metadata, self._tree_num_nodes),
                    outer_residual=outer_residual,
                    dilation=self.short_conv_dilation,
                    query_start_loc=query_start_loc,
                    num_accepted_tokens=num_accepted_tokens,
                    num_nodes=self._tree_num_nodes,
                    token_indices=spec_token_indices,
                    **tree_conv_kwargs(metadata),
                )
            else:
                spec_state_indices = metadata.spec_state_indices_tensor[
                    : metadata.num_spec_decodes
                ]
                # Mixed batches stay in their original row order; the kernels
                # map logical spec/non-spec rows instead of materializing both
                # groups.
                ple_conv(
                    inputs=inputs,
                    residual=residual,
                    conv_state=conv_state,
                    conv_weights=conv_weights,
                    state_indices=spec_state_indices,
                    outer_residual=outer_residual,
                    mode="spec",
                    dilation=self.short_conv_dilation,
                    query_start_loc=query_start_loc,
                    num_accepted_tokens=num_accepted_tokens,
                    spec_query_len=metadata.spec_query_len,
                    token_indices=spec_token_indices,
                )

        if not has_non_spec:
            return

        state_indices = metadata.state_indices_tensor
        assert state_indices is not None
        if has_prefill:
            state_indices_d, state_indices_p = torch.split(
                state_indices, [num_decodes, num_prefills], dim=0
            )
            if non_spec_token_indices is None:
                inputs_d, inputs_p = torch.split(
                    inputs, [num_decode_tokens, num_prefill_tokens], dim=0
                )
                residual_d, residual_p = torch.split(
                    residual, [num_decode_tokens, num_prefill_tokens], dim=0
                )
                outer_residual_d: torch.Tensor | None = None
                outer_residual_p: torch.Tensor | None = None
                if outer_residual is not None:
                    outer_residual_d, outer_residual_p = torch.split(
                        outer_residual,
                        [num_decode_tokens, num_prefill_tokens],
                        dim=0,
                    )
                token_indices_d = None
                token_indices_p = None
            else:
                inputs_d = inputs_p = inputs
                residual_d = residual_p = residual
                outer_residual_d = outer_residual_p = outer_residual
                token_indices_d, token_indices_p = torch.split(
                    non_spec_token_indices,
                    [num_decode_tokens, num_prefill_tokens],
                    dim=0,
                )

            if has_decode:
                ple_conv(
                    inputs=inputs_d,
                    residual=residual_d,
                    conv_state=conv_state,
                    conv_weights=conv_weights,
                    state_indices=state_indices_d,
                    outer_residual=outer_residual_d,
                    mode="decode",
                    dilation=self.short_conv_dilation,
                    has_initial_states=metadata.has_initial_states_d,
                    token_indices=token_indices_d,
                )

            query_start_loc = metadata.query_start_loc_p
            if query_start_loc is None:
                raise ValueError("query_start_loc is required for prefill short-conv")
            has_initial_states = metadata.has_initial_states_p
            if has_initial_states is None:
                raise ValueError(
                    "has_initial_states_p is required for prefill short-conv"
                )
            ple_conv(
                inputs=inputs_p,
                residual=residual_p,
                conv_state=conv_state,
                conv_weights=conv_weights,
                state_indices=state_indices_p,
                outer_residual=outer_residual_p,
                mode="prefill",
                dilation=self.short_conv_dilation,
                query_start_loc=query_start_loc,
                has_initial_states=has_initial_states,
                token_indices=token_indices_p,
            )
            if metadata.checkpoint is not None:
                assert metadata.non_spec_query_start_loc is not None
                self._checkpoint_exporter.export(
                    metadata.checkpoint,
                    raw_qkv=inputs,
                    conv_state=conv_state,
                    cu_seqlens=metadata.non_spec_query_start_loc,
                    token_indices=non_spec_token_indices,
                )
        else:
            num_decode_rows = (
                non_spec_token_indices.numel()
                if non_spec_token_indices is not None
                else inputs.size(0)
            )
            ple_conv(
                inputs=inputs,
                residual=residual,
                conv_state=conv_state,
                conv_weights=conv_weights,
                state_indices=state_indices[:num_decode_rows],
                outer_residual=outer_residual,
                mode="decode",
                dilation=self.short_conv_dilation,
                has_initial_states=metadata.has_initial_states_d,
                token_indices=non_spec_token_indices,
            )

    # State routing consumes the current request metadata on every replay.
    @eager_break_during_capture
    def _short_conv(
        self,
        inputs: torch.Tensor,
        residual: torch.Tensor,
        outer_residual: torch.Tensor | None,
    ) -> None:
        """Update convolution state, optionally fusing both residual additions."""
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        # Profiling omits all metadata or this Mamba entry. Short convolution
        # is a no-op there, but preserve the outer residual addition.
        if attn_metadata is None:
            if outer_residual is not None:
                residual.add_(outer_residual)
            return

        if not isinstance(attn_metadata, dict):
            raise RuntimeError(
                "PLE short-conv expects per-layer attention metadata dict "
                f"during inference, got {type(attn_metadata).__name__}."
            )

        layer_attn_metadata = attn_metadata.get(self.prefix)
        if layer_attn_metadata is None:
            if outer_residual is not None:
                residual.add_(outer_residual)
            return
        if not isinstance(layer_attn_metadata, PleShortConvAttentionMetadata):
            raise TypeError(
                "Expected PleShortConvAttentionMetadata for layer "
                f"'{self.prefix}', got "
                f"{type(layer_attn_metadata).__name__}."
            )

        conv_state = self.kv_cache[0]
        # Canonicalize both backend cache layouts to [slot, channel, window].
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        conv_weights = self.conv1d.weight.squeeze(1)

        state_capacity = self.conv_state_len + self.num_spec_tokens
        if state_capacity > 0:
            state_size = conv_state.size(-1)
            if state_size < state_capacity:
                raise RuntimeError(
                    "PLE short-conv cache is smaller than expected for "
                    f"dilated convolution: got {state_size}, "
                    f"expect at least {state_capacity}."
                )
            conv_state = conv_state[..., -state_capacity:]
        self._short_conv_dilated_dispatch(
            inputs=inputs,
            residual=residual,
            outer_residual=outer_residual,
            metadata=layer_attn_metadata,
            conv_state=conv_state,
            conv_weights=conv_weights.to(dtype=inputs.dtype),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        input_ids = input_ids.reshape(-1)
        if (
            not self.use_sequence_parallel
            and input_ids.shape[0] != hidden_states.shape[0]
        ):
            raise ValueError(
                "PLE expects input_ids and hidden_states to have the same "
                f"token length, got {input_ids.shape[0]} and "
                f"{hidden_states.shape[0]}"
            )
        embeddings = self.ple_embedding(
            hidden_states,
            input_ids,
            query_start_loc,
            ngram_context,
        )
        assert embeddings.shape[0] == hidden_states.shape[0]
        embeddings = self._dequantize_embeddings(embeddings, hidden_states.dtype)
        if self._ple_v8 is None:
            kv, _ = self.kv_proj(embeddings)
        else:
            kv = torch.ops.vllm.qwen4exp_ple_kv_v8(
                embeddings,
                self.kv_proj.weight,
                self.kv_proj._ple_v8_packed,
                self.prefix,
            )
        key, value = kv.split(self.kv_proj.output_sizes, dim=-1)
        gated_output, conv_input = ple_gate(
            key,
            value,
            hidden_states,
            self.norm_key.weight,
            self.norm_query.weight,
            self.norm_conv.weight,
            self.norm_key.eps,
        )
        if self.use_sequence_parallel:
            # Only convolution needs full tokens. Add residuals on local shards.
            conv_input = sp_all_gather(conv_input)[: input_ids.shape[0]]
            # Metadata may omit padding tokens or all tokens during profiling.
            conv_output = torch.zeros_like(conv_input)
            self._short_conv(conv_input, conv_output, outer_residual=None)
            gated_output.add_(sp_shard(conv_output))
            gated_output.add_(hidden_states)
        else:
            self._short_conv(conv_input, gated_output, hidden_states)
        return gated_output


__all__ = [
    "Qwen4ExpPLEGroupedNorm",
    "Qwen4ExpPLELayer",
]
