# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Glimmer's last decoder layer: K and V for every row, the rest for few.

In a prefill step nothing reads the last layer's output but the rows projected to
logits, one per request. Its K and V are read by later steps, so every row still
writes them: a GEMM over the 2 * kv_size K and V rows of the packed QKVG weight
(a view, no copy), the K norm and the cache write. The logits rows then run
through the layer's own forward as a batch of one-token queries over their whole
sequence, the way a decode step runs them.

Off by default. `VLLM_ROCM_MUSE_GLIMMER_LAST_LAYER_KV_ONLY=1` turns it on when the
model is built; without it nothing here is installed and the layer keeps its
class's forward. With it, every step outside the regime below calls that forward:

* steps that replay or capture a graph (up to the largest captured size);
* steps with no prefill row, or where the logits rows are more than half;
* steps in which a request reads every prompt row (prompt log-probabilities).

The rows come from the model state, which sees the batch; `prepare_attn` hands
them over for the one forward that runs under the metadata it built.
"""

import os
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import VllmConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.forward_context import (
    BatchDescriptor,
    get_forward_context,
    is_forward_context_available,
    override_forward_context,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import unified_kv_cache_update
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.models.muse_glimmer.common.kernels import (
    _weightless_qk_norm_rope_kernel,
    fused_weightless_qk_norm_rope,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.rocm_aiter_fa import AiterFlashAttentionImpl
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states import resolve_model_state_cls
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)

ENV_GATE = "VLLM_ROCM_MUSE_GLIMMER_LAST_LAYER_KV_ONLY"

_marker_logged = False


def _log_active_once() -> None:
    global _marker_logged
    if not _marker_logged:
        _marker_logged = True
        logger.warning("ARETE_ACTIVE last_layer_kv_only-muse-glimmer-1-5-30b-r1-C6")


@dataclass(slots=True)
class LastLayerStep:
    """One step's kept rows, valid only under the step's own attention metadata."""

    attn_metadata: dict[str, Any]
    kept_attn_metadata: dict[str, Any]
    rows: torch.Tensor


class LastLayerKVOnly:
    """Dispatches the last layer's forward: the stock one, or K and V plus rows."""

    def __init__(self, layer: nn.Module) -> None:
        self.layer = layer
        self.attn = layer.self_attn
        self.layer_name = self.attn.attn.layer_name
        # The bound method the layer had: what every other step calls.
        self.stock_forward = layer.forward
        # Set by the model state each step; None keeps the stock forward.
        self.step: LastLayerStep | None = None
        self.num_steps = 0

    def install(self) -> None:
        self.layer.forward = self.forward

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        *,
        normalized_input: torch.Tensor | None = None,
        next_input_norm: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        step, self.step = self.step, None
        if (
            step is None
            or normalized_input is None
            or next_input_norm is not None
            or normalized_input.dtype != torch.bfloat16
            or positions.ndim != 1
            or not self._runs_under(step)
        ):
            return self.stock_forward(
                positions,
                hidden_states,
                residual,
                normalized_input=normalized_input,
                next_input_norm=next_input_norm,
            )

        self._write_kv(positions, normalized_input)
        rows = step.rows
        kept_context = replace(
            get_forward_context(),
            attn_metadata=step.kept_attn_metadata,
            # No slots: the rows' K and V are in the cache already.
            slot_mapping={},
            batch_descriptor=BatchDescriptor(num_tokens=rows.shape[0]),
            is_padding=None,
        )
        with override_forward_context(kept_context):
            kept, _ = self.stock_forward(
                positions.index_select(0, rows),
                hidden_states.index_select(0, rows),
                None,
                normalized_input=normalized_input.index_select(0, rows),
                next_input_norm=None,
            )
        # Zeros, not uninitialized memory: a reader this module does not know of
        # then sees the same wrong rows every time.
        output = kept.new_zeros((hidden_states.shape[0], *kept.shape[1:]))
        output.index_copy_(0, rows, kept)
        self.num_steps += 1
        _log_active_once()
        # The last layer's second output has no reader on the last pipeline stage.
        return output, output

    def _runs_under(self, step: LastLayerStep) -> bool:
        """Whether this is the eager forward `step` was prepared for."""
        if not is_forward_context_available() or BreakableCUDAGraphCapture.is_active():
            return False
        context = get_forward_context()
        return (
            context.attn_metadata is step.attn_metadata
            and context.cudagraph_runtime_mode == CUDAGraphMode.NONE
            and isinstance(context.slot_mapping, dict)
            and context.slot_mapping.get(self.layer_name) is not None
        )

    def _write_kv(self, positions: torch.Tensor, normalized: torch.Tensor) -> None:
        """Project K and V of every row, norm K and write both to the cache."""
        attn = self.attn
        proj = attn.qkv_proj
        first = attn.q_size
        weight = proj.weight.data[first : first + 2 * attn.kv_size]
        kv = proj.quant_method.apply(SimpleNamespace(weight=weight), normalized)
        _, key = fused_weightless_qk_norm_rope(
            kv,
            positions,
            attn.rotary_emb.cos_sin_cache if attn.rotary_emb is not None else None,
            0,
            attn.num_kv_heads,
            attn.qk_norm.variance_epsilon,
            attn.scale_query_by,
        )
        heads = (-1, attn.num_kv_heads, attn.head_dim)
        unified_kv_cache_update(
            key.view(heads), kv[:, attn.kv_size :].view(heads), self.layer_name
        )

    def warm_up(self) -> None:
        """Compile the K-only variant of the norm kernel, which no stock call uses."""
        attn = self.attn
        device = attn.qkv_proj.weight.device
        kv = torch.empty((8, 2 * attn.kv_size), dtype=torch.bfloat16, device=device)
        positions = torch.empty(8, dtype=torch.int64, device=device)
        _weightless_qk_norm_rope_kernel.warmup(
            kv,
            positions,
            attn.rotary_emb.cos_sin_cache if attn.rotary_emb is not None else None,
            kv.new_empty((8, 0)),
            kv.new_empty((8, attn.kv_size)),
            8,
            kv.stride(0),
            positions.stride(0),
            0,
            attn.num_kv_heads,
            attn.qk_norm.variance_epsilon,
            attn.scale_query_by,
            8,
            launch_pdl=current_platform.is_arch_support_pdl(),
            grid=(1, attn.num_kv_heads),
        )


class LastLayerKVOnlyModelState(DefaultModelState):
    """DefaultModelState that also prepares the last layer's kept rows."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.last_layer: LastLayerKVOnly = self.model.last_layer_kv_only
        self._reads_prompt_rows_np = np.zeros(self.max_num_reqs, dtype=bool)
        # Every kept row is one query: row i starts at i. Shared by all steps.
        self._row_starts_cpu = torch.arange(self.max_num_reqs + 1, dtype=torch.int32)
        self._row_starts = self._row_starts_cpu.to(self.device)

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        self.last_layer.warm_up()

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        params = new_req_data.sampling_params
        self._reads_prompt_rows_np[req_index] = params is not None and (
            params.prompt_logprobs is not None
            or params.prompt_logprob_token_ids is not None
        )

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        self.last_layer.step = None
        attn_metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )
        if (
            cudagraph_mode == CUDAGraphMode.NONE
            and not for_capture
            and self._skips_rows(input_batch)
        ):
            num_reqs = input_batch.num_reqs
            bounds = input_batch.seq_lens_cpu_upper_bound
            self.last_layer.step = LastLayerStep(
                attn_metadata=attn_metadata,
                # The requests' own sequences and blocks, each with its last row
                # as a one-token query. The group's one per-step buffer, its
                # kernel block table, is rewritten with the values it holds.
                kept_attn_metadata=build_attn_metadata(
                    attn_groups=self._groups_of_last_layer(attn_groups),
                    num_reqs=num_reqs,
                    num_tokens=num_reqs,
                    query_start_loc_gpu=self._row_starts[: num_reqs + 1],
                    query_start_loc_cpu=self._row_starts_cpu[: num_reqs + 1],
                    max_query_len=1,
                    seq_lens=input_batch.seq_lens,
                    max_seq_len=bounds[:num_reqs].max().item(),
                    block_tables=block_tables,
                    slot_mappings=slot_mappings,
                    kv_cache_config=kv_cache_config,
                    seq_lens_cpu_upper_bound=bounds,
                ),
                # The rows the sampler reads, by the index it reads them with.
                rows=input_batch.logits_indices,
            )
        return attn_metadata

    def _skips_rows(self, input_batch: InputBatch) -> bool:
        num_reqs = input_batch.num_reqs
        return (
            input_batch.has_prefill
            and input_batch.num_draft_tokens == 0
            and input_batch.pcp is None
            and input_batch.logits_indices.shape[0] == num_reqs
            and input_batch.num_tokens >= 2 * num_reqs
            and not self._reads_prompt_rows_np[
                input_batch.idx_mapping_np[:num_reqs]
            ].any()
        )

    def _groups_of_last_layer(
        self, attn_groups: list[list[AttentionGroup]]
    ) -> list[list[AttentionGroup]]:
        # Not kept: the runner builds new groups when it re-initializes the KV cache.
        name = self.last_layer.layer_name
        return [
            [group for group in groups if name in group.layer_names]
            for groups in attn_groups
        ]


def _unsupported_reason(model: nn.Module, vllm_config: VllmConfig) -> str | None:
    """Why this server must keep the stock last layer, or None."""
    parallel = vllm_config.parallel_config
    model_config = vllm_config.model_config
    text_model = model.model
    if (
        parallel.tensor_parallel_size > 1
        or parallel.pipeline_parallel_size > 1
        or parallel.data_parallel_size > 1
        or parallel.prefill_context_parallel_size > 1
        or parallel.decode_context_parallel_size > 1
        or parallel.use_ubatching
    ):
        return "it runs on one rank without microbatches"
    if vllm_config.speculative_config is not None:
        return "a drafter reads the target's hidden states"
    if vllm_config.aux_output_config.enabled:
        return "auxiliary outputs read every row"
    if vllm_config.kv_transfer_config is not None:
        return "a KV connector hooks the layer's attention call"
    if vllm_config.lora_config is not None or vllm_config.quant_config is not None:
        return "it slices the unquantized packed projection, without LoRA"
    if model_config.runner_type != "generate":
        return "pooling reads every row"
    if model_config.is_mm_prefix_lm or model_config.rswa_window is not None:
        return "the last row must attend causally to its whole sequence"
    if vllm_config.compilation_config.mode != CompilationMode.NONE:
        return "the layer is called from a compiled graph"
    if vllm_config.cache_config.kv_sharing_fast_prefill:
        return "KV-sharing fast prefill already trims rows"
    if resolve_model_state_cls(vllm_config, model) is not DefaultModelState:
        return "the model does not use the default model state"
    if not text_model.fuse_across_layers:
        return "the layer needs the previous layer's fused norm"
    attn = text_model.layers[text_model.end_layer - 1].self_attn
    impl = attn.attn.impl
    if (
        attn.output_gate_proj is not None
        or not attn.use_fused_qk
        or type(attn.qkv_proj.quant_method) is not UnquantizedLinearMethod
    ):
        return "the layer has no packed QKVG projection with the fused K norm"
    if (
        type(impl) is not AiterFlashAttentionImpl
        or impl.sliding_window[0] != -1
        or impl.kv_cache_dtype != "auto"
        or impl.akr_decode is not None
        or impl.akr_prefill is not None
        or attn.attn.kv_sharing_target_layer_name is not None
        or attn.attn.kv_cache_update_bypass
    ):
        return "the layer is not full attention over its own unquantized KV cache"
    return None


def maybe_install_last_layer_kv_only(model: nn.Module, vllm_config: VllmConfig) -> None:
    """Install the path on a MuseGlimmerForCausalLM when the gate asks for it."""
    if os.environ.get(ENV_GATE, "0").strip().lower() not in ("1", "true"):
        return
    reason = _unsupported_reason(model, vllm_config)
    if reason is not None:
        logger.warning("%s is set, but the last layer stays stock: %s", ENV_GATE, reason)
        return
    text_model = model.model
    last_layer = LastLayerKVOnly(text_model.layers[text_model.end_layer - 1])
    last_layer.install()
    model.last_layer_kv_only = last_layer
    # Read by resolve_model_state_cls; set only here, so that without the gate the
    # runner resolves the model's state as it always did.
    model.get_model_state_cls = lambda: LastLayerKVOnlyModelState
