# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash DFly2 speculator and target KV/index reuse."""

from collections.abc import Callable
from copy import copy
from dataclasses import replace
from typing import Any, NamedTuple

import torch
from torch import nn

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.models.hy_v4.common.dfly_inputs import (
    build_dfly_reuse_indices,
    prepare_dfly_inputs,
    write_dfly_query_slots,
)
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import KVCacheConfig, MLAAttentionSpec
from vllm.v1.worker.gpu.attn_utils import (
    build_attn_metadata,
    build_slot_mappings_by_layer,
    init_attn_backend,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    get_target_lm_head,
    maybe_share_target_embed,
    share_target_lm_head,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.utils import AttentionGroup, customize_attention_spec

from .attention import Glm5NextMLAAttention
from .dfly import Glm5NextDFlyForCausalLM

logger = init_logger(__name__)

_VALID_CACHE_DTYPES = (
    "auto",
    "bfloat16",
    "fp8",
    "fp8_e4m3",
    "fp8_ds_mla",
    "mxfp4_mla",
)


class DFlyProposeInputs(NamedTuple):
    """Target step results and sampling state used to build a DFly query block."""

    query_start_loc: torch.Tensor
    positions: torch.Tensor
    idx_mapping: torch.Tensor
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    last_sampled: torch.Tensor
    last_hidden_states: torch.Tensor
    temperature: torch.Tensor
    seeds: torch.Tensor


@triton.jit
def _build_acorr_context_indices_kernel(
    out_ptr,
    out_row_stride,
    alive_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    positions_ptr,
    snapshot_ptr,
    snapshot_row_stride,
    active_ptr,
    source_rows_ptr,
    anchors_ptr,
    padded_batch,
    TARGET_HISTORY_WIDTH: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    OUT_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Per request: context-only top-k + local window (no draft block slots)."""
    req_idx = tl.program_id(0)
    active = tl.load(active_ptr + req_idx)
    anchor = tl.load(anchors_ptr + req_idx)
    source_row = tl.load(source_rows_ptr + req_idx).to(tl.int64)

    history_ptr = snapshot_ptr + source_row * snapshot_row_stride
    out_row = out_ptr + req_idx.to(tl.int64) * out_row_stride
    window_start = anchor - LOCAL_WINDOW

    has_any = tl.zeros((), dtype=tl.int32)
    for i in range(0, OUT_WIDTH, BLOCK_SIZE):
        cols = i + tl.arange(0, BLOCK_SIZE)
        is_history = cols < TARGET_HISTORY_WIDTH
        history = tl.load(history_ptr + cols, mask=is_history & active, other=-1)
        history = tl.where((history >= 0) & (history < window_start), history, -1)
        window_col = cols - TARGET_HISTORY_WIDTH
        is_window = (window_col >= 0) & (window_col < LOCAL_WINDOW)
        window = tl.maximum(window_start + window_col, -1)
        value = tl.where(is_history, history, tl.where(is_window, window, -1))
        value = tl.where(active, value, -1)
        tl.store(out_row + cols, value.to(tl.int32), mask=cols < OUT_WIDTH)
        block_any = tl.max(tl.where((cols < OUT_WIDTH) & (value >= 0), 1, 0), axis=0)
        has_any = has_any | block_any

    alive = active & (has_any > 0)
    tl.store(alive_ptr + req_idx, alive)
    tl.store(seq_lens_ptr + req_idx, tl.where(alive, anchor, 1).to(tl.int32))
    tl.store(positions_ptr + req_idx, tl.where(alive, anchor, 0).to(tl.int64))
    tl.store(query_start_loc_ptr + req_idx, req_idx.to(tl.int32))
    if req_idx == padded_batch - 1:
        tl.store(query_start_loc_ptr + padded_batch, req_idx.to(tl.int32) + 1)


def build_acorr_context_indices(
    *,
    out: torch.Tensor,
    alive: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    snapshot: torch.Tensor,
    active: torch.Tensor,
    source_rows: torch.Tensor,
    anchors: torch.Tensor,
    target_history_width: int,
    local_window: int,
    padded_batch: int,
) -> None:
    """Fill context-only sparse indices and 1-token metadata for acorr."""
    out_width = out.shape[1]
    assert out.stride(-1) == 1 and snapshot.stride(-1) == 1
    _build_acorr_context_indices_kernel[(padded_batch,)](
        out,
        out.stride(0),
        alive,
        seq_lens,
        query_start_loc,
        positions,
        snapshot,
        snapshot.stride(0),
        active,
        source_rows,
        anchors,
        padded_batch,
        TARGET_HISTORY_WIDTH=target_history_width,
        LOCAL_WINDOW=local_window,
        OUT_WIDTH=out_width,
        BLOCK_SIZE=1024,
    )


class Glm5NextDFlyTargetReuse:
    """Bind GLM-5.3 DFly2 draft layers to paired target KV caches & indexers."""

    def __init__(
        self,
        target: nn.Module,
        draft: Glm5NextDFlyForCausalLM,
        vllm_config: VllmConfig,
    ) -> None:
        dfly_config = draft.dfly_config
        if vllm_config.cache_config.cache_dtype not in _VALID_CACHE_DTYPES:
            raise ValueError(
                "GLM-5.3 DFly requires BF16, FP8, or MXFP4 MLA KV cache; "
                f"got {vllm_config.cache_config.cache_dtype!r}"
            )
        language_model = (
            target.get_language_model()
            if hasattr(target, "get_language_model")
            else target
        )
        target_layers = language_model.model.layers
        self.index_layers: dict[int, Glm5NextMLAAttention] = {}
        self.backbone_pairs: list[
            tuple[Glm5NextMLAAttention, Glm5NextMLAAttention]
        ] = []
        self.aliases: dict[str, str] = {}
        self.draft = draft
        self.dfly_config = dfly_config

        def target_attention(index: int) -> Glm5NextMLAAttention:
            attn = target_layers[index].self_attn
            if not isinstance(attn, Glm5NextMLAAttention):
                raise ValueError(
                    f"GLM-5.3 DFly target layer {index} is not Glm5NextMLAAttention"
                )
            return attn

        def validate_mla_spec(source_mla, dest_mla, layer_desc: str) -> None:
            storage_specs: list[MLAAttentionSpec] = []
            for mla in (source_mla, dest_mla):
                spec = mla.get_kv_cache_config(vllm_config).spec
                if not isinstance(spec, MLAAttentionSpec):
                    raise ValueError("GLM-5.3 DFly requires MLA KV cache specs")
                customized_spec = customize_attention_spec(
                    mla.get_attn_backend(), spec, mla.layer_name
                )
                if not isinstance(customized_spec, MLAAttentionSpec):
                    raise ValueError(
                        "GLM-5.3 DFly backend must preserve the MLA KV cache spec"
                    )
                storage_specs.append(
                    replace(
                        customized_spec,
                        topk_buffer_width=None,
                        is_index_group_leader=False,
                    )
                )
            if storage_specs[0] != storage_specs[1]:
                raise ValueError(
                    f"GLM-5.3 DFly {layer_desc} has incompatible cache spec"
                )

        for index in dfly_config.target_index_layers:
            attn = target_attention(index)
            wrapper = attn.mla_attn
            if (
                attn.indexer is None
                or wrapper.skip_topk
                or wrapper.topk_indices_buffer is None
            ):
                raise ValueError(
                    f"GLM-5.3 DFly target index layer {index} must run its own indexer"
                )
            if wrapper.topk_indices_buffer.shape[-1] < draft.model.target_history_width:
                raise ValueError(
                    f"GLM-5.3 DFly target index layer {index} top-k buffer width "
                    f"({wrapper.topk_indices_buffer.shape[-1]}) is smaller than "
                    f"expected ({draft.model.target_history_width})"
                )
            self.index_layers[index] = attn

        for layer, index in zip(draft.model.layers, dfly_config.target_kv_layers):
            source, dest = target_attention(index), layer.self_attn
            if source.num_local_heads != dest.num_local_heads:
                raise ValueError(
                    "GLM-5.3 DFly target and draft must use matching attention TP"
                )
            validate_mla_spec(
                source.mla_attn.mla_attn,
                dest.mla_attn.mla_attn,
                f"target KV layer {index}",
            )
            self.backbone_pairs.append((source, dest))
            self.aliases[dest.mla_attn.mla_attn.layer_name] = (
                source.mla_attn.mla_attn.layer_name
            )

        if len(set(self.aliases.values())) != len(self.aliases):
            raise ValueError("GLM-5.3 DFly needs a distinct target KV layer per layer")

        # Attentive correction reads the paired target KV cache of `source_layer`
        # without ever writing to it.
        acorr_target_idx = dfly_config.target_kv_layers[
            dfly_config.attentive_source_layer
        ]
        acorr_source = target_attention(acorr_target_idx)
        acorr_dest = draft.model.hidden_correction.attention.mla_attn
        validate_mla_spec(
            acorr_source.mla_attn.mla_attn,
            acorr_dest,
            f"attentive correction target KV layer {acorr_target_idx}",
        )
        self.acorr_pair = (acorr_source.mla_attn.mla_attn, acorr_dest)
        self.aliases[acorr_dest.layer_name] = acorr_source.mla_attn.mla_attn.layer_name

        # Stack snapshot buffers for every unique target index layer.
        index_layer_ids = list(self.index_layers)
        first = next(iter(self.index_layers.values())).mla_attn.topk_indices_buffer
        assert first is not None
        self.snapshots = torch.full(
            (len(index_layer_ids), *first.shape),
            -1,
            dtype=first.dtype,
            device=first.device,
        )
        for slot, index in enumerate(index_layer_ids):
            self.index_layers[index].mla_attn.topk_snapshot = self.snapshots[slot]
        self.layer_snapshot_slots = torch.tensor(
            [index_layer_ids.index(i) for i in dfly_config.target_index_layers],
            dtype=torch.int32,
            device=first.device,
        )
        acorr_index_layer = dfly_config.target_index_layers[
            dfly_config.attentive_source_layer
        ]
        self.acorr_snapshot_slot = index_layer_ids.index(acorr_index_layer)
        self._set_backbone_storage_aliases(True)
        self._set_acorr_storage_alias(True)
        # External DFly index buffers can contain `-1` holes before trailing
        # causal block slots and have fewer valid entries than `topk_tokens`;
        # opt ROCm's ragged sparse MLA backend into per-layer compaction.
        for _, dest in self.backbone_pairs:
            impl = dest.mla_attn.mla_attn.impl
            if hasattr(impl, "compact_invalid_topk"):
                impl.compact_invalid_topk = True
        if hasattr(acorr_dest.impl, "compact_invalid_topk"):
            acorr_dest.impl.compact_invalid_topk = True

    def _set_backbone_storage_aliases(self, enabled: bool) -> None:
        """Toggle KV-sharing aliases on the 3 backbone draft layers.

        Aliasing binds draft layers to the target layers' KV cache allocation;
        releasing it afterward allows the backbone to write its temporary draft
        query-block KV into lookahead slots.
        """
        for source, dest in self.backbone_pairs:
            dest.mla_attn.mla_attn.kv_sharing_target_layer_name = (
                source.mla_attn.mla_attn.layer_name if enabled else None
            )

    def _set_acorr_storage_alias(self, enabled: bool) -> None:
        """Attentive correction is strictly read-only, so its alias stays on."""
        source_mla, dest_mla = self.acorr_pair
        dest_mla.kv_sharing_target_layer_name = (
            source_mla.layer_name if enabled else None
        )

    def validate_groups(self, config: KVCacheConfig) -> None:
        self._set_backbone_storage_aliases(True)
        self._set_acorr_storage_alias(True)
        groups = {
            name: i
            for i, group in enumerate(config.kv_cache_groups)
            for name in group.layer_names
        }
        for draft_name, target_name in self.aliases.items():
            if draft_name not in groups or groups[draft_name] != groups.get(
                target_name
            ):
                raise ValueError(
                    f"GLM-5.3 DFly alias {draft_name} and {target_name} must share "
                    "a KV cache group"
                )

    def validate_storage(self) -> None:
        pairs = [
            (source.mla_attn.mla_attn, dest.mla_attn.mla_attn)
            for source, dest in self.backbone_pairs
        ] + [self.acorr_pair]
        for source_mla, dest_mla in pairs:
            a, b = source_mla.kv_cache, dest_mla.kv_cache
            if (
                a.numel() == 0
                or a.data_ptr() != b.data_ptr()
                or a.shape != b.shape
                or a.stride() != b.stride()
                or a.dtype != b.dtype
            ):
                raise ValueError(
                    "GLM-5.3 DFly draft and target KV must alias the same local layout"
                )
        # Release only backbone aliases so they can write query-block KV into
        # lookahead slots; keep attentive correction read-only forever.
        self._set_backbone_storage_aliases(False)
        self._set_acorr_storage_alias(True)

    def update_indices(
        self,
        *,
        active: torch.Tensor,
        source_rows: torch.Tensor,
        anchors: torch.Tensor,
        padded_batch: int,
        acorr_ctx_alive: torch.Tensor,
        acorr_seq_lens: torch.Tensor,
        acorr_query_start_loc: torch.Tensor,
        acorr_positions: torch.Tensor,
    ) -> None:
        build_dfly_reuse_indices(
            self.draft.model.topk_indices,
            self.snapshots,
            self.layer_snapshot_slots,
            active,
            source_rows,
            anchors,
            self.draft.model.target_history_width,
            self.dfly_config.context_local_window,
            self.draft.model.query_width,
            padded_batch,
        )
        build_acorr_context_indices(
            out=self.draft.model.acorr_topk_indices,
            alive=acorr_ctx_alive,
            seq_lens=acorr_seq_lens,
            query_start_loc=acorr_query_start_loc,
            positions=acorr_positions,
            snapshot=self.snapshots[self.acorr_snapshot_slot],
            active=active,
            source_rows=source_rows,
            anchors=anchors,
            target_history_width=self.draft.model.target_history_width,
            local_window=self.dfly_config.context_local_window,
            padded_batch=padded_batch,
        )


class Glm5NextDFlyQueryModel(nn.Module):
    """Fixed-shape GLM-5.3 DFly2 query computation (backbone + slot-by-slot acorr)."""

    def __init__(
        self,
        model: Glm5NextDFlyForCausalLM,
        draft_tokens: torch.Tensor,
        block_keys: torch.Tensor,
        sample_fn: Callable[[int, torch.Tensor], torch.Tensor],
    ) -> None:
        super().__init__()
        self.model = model
        self.query_width = model.model.query_width
        self.sample_fn = sample_fn
        self.register_buffer("draft_tokens", draft_tokens, persistent=False)
        self.register_buffer("block_keys", block_keys, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        target_hidden: torch.Tensor,
        active: torch.Tensor,
        acorr_ctx_alive: torch.Tensor,
    ) -> torch.Tensor:
        batch = active.shape[0]
        raw_embeddings = self.model.embed_input_ids(input_ids)
        # Keep un-fused anchor embeddings for hidden_correction slots 0 and 1.
        anchor_embeds = raw_embeddings[:: self.query_width]
        fused_embeddings = raw_embeddings.clone()
        fused_embeddings[:: self.query_width] = self.model.model.mtp_fusion(
            anchor_embeds, target_hidden
        )

        hidden = self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=fused_embeddings,
        ).view(batch, self.query_width, -1)

        block_keys = self.block_keys[:batch]
        self.model.model.hidden_correction.write_slot0_block_key(
            hidden[:, 0], anchor_embeds, block_keys
        )

        previous_embed = anchor_embeds
        num_steps = self.query_width - 1
        for step in range(num_steps):
            slot = step + 1
            corrected = self.model.apply_hidden_correction(
                hidden[:, slot],
                previous_embed,
                block_keys,
                slot,
                acorr_ctx_alive,
            )
            previous = self.sample_fn(step, corrected)
            self.draft_tokens[:batch, step] = torch.where(active, previous, -1)
            if step + 1 < num_steps:
                previous_embed = self.model.embed_input_ids(previous)
        return self.draft_tokens[:batch]


class Glm5NextDFlySpeculator(DraftModelSpeculator):
    can_reuse_target_attn_metadata = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        cache_dtype = vllm_config.cache_config.cache_dtype
        if cache_dtype not in _VALID_CACHE_DTYPES:
            raise ValueError(
                "GLM-5.3 DFly requires BF16, FP8, or MXFP4 MLA KV cache; "
                f"got {cache_dtype!r}"
            )
        spec = vllm_config.speculative_config
        assert spec is not None
        draft_cache_dtype = spec.kv_cache_dtype or cache_dtype
        target_dtype = "bfloat16" if cache_dtype == "auto" else cache_dtype
        draft_dtype = "bfloat16" if draft_cache_dtype == "auto" else draft_cache_dtype
        if draft_dtype != target_dtype:
            raise ValueError(
                "GLM-5.3 DFly draft and target must use the same MLA KV cache dtype; "
                "omit speculative_config.kv_cache_dtype to inherit the target"
            )
        kv_transfer = vllm_config.kv_transfer_config
        if (
            kv_transfer is not None
            and kv_transfer.kv_connector != "DecodeBenchConnector"
        ):
            raise ValueError("GLM-5.3 DFly does not support PD disaggregation")
        if (
            vllm_config.lora_config is not None
            or vllm_config.parallel_config.use_ubatching
        ):
            raise ValueError("GLM-5.3 DFly does not support LoRA or microbatching")
        super().__init__(vllm_config, device)

        config = super().attn_vllm_config
        config.model_config = copy(self.draft_model_config)
        config.parallel_config = copy(vllm_config.parallel_config)
        config.attention_config = copy(config.attention_config)
        config.attention_config.sparse_mla_force_mqa = True
        config.attention_config.use_non_causal = False
        config.compilation_config = copy(config.compilation_config)
        config.cache_config = vllm_config.cache_config
        config.quant_config = None
        self._draft_vllm_config = config

        self.num_query_per_req = self.num_speculative_steps + 1
        self.target_hidden_states = torch.zeros(
            self.max_num_reqs, self.hidden_size, dtype=self.dtype, device=device
        )
        self.active_requests = torch.zeros(
            self.max_num_reqs, dtype=torch.bool, device=device
        )
        self.source_rows = torch.zeros(
            self.max_num_reqs, dtype=torch.int64, device=device
        )
        self.anchors = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        # Persistent 1-token-per-request buffers for attentive correction.
        self.acorr_ctx_alive = torch.zeros(
            self.max_num_reqs, dtype=torch.bool, device=device
        )
        self.acorr_seq_lens = torch.ones(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        self.acorr_query_start_loc = torch.arange(
            self.max_num_reqs + 1, dtype=torch.int32, device=device
        )
        self.acorr_positions = torch.zeros(
            self.max_num_reqs, dtype=torch.int64, device=device
        )
        self.acorr_is_prefilling = torch.zeros(
            self.max_num_reqs, dtype=torch.bool, device="cpu"
        )
        self._step_cols = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        )
        self.block_keys: torch.Tensor | None = None
        self.query_model: Glm5NextDFlyQueryModel | None = None
        self.cudagraph_manager: CudaGraphManager | None = None
        self.reuse: Glm5NextDFlyTargetReuse | None = None
        self._storage_validated = False
        self._slot_mappings: torch.Tensor | None = None
        self._acorr_slot_mappings: torch.Tensor | None = None
        self.acorr_attn_groups: list[list[AttentionGroup]] = []
        self._backbone_layer_names: set[str] = set()
        self._acorr_layer_names: set[str] = set()

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        config = self._draft_vllm_config
        config.quant_config = VllmConfig.get_quantization_config(
            self.draft_model_config, get_draft_load_config(config)
        )
        draft = get_model(
            vllm_config=config,
            model_config=self.draft_model_config,
            load_config=get_draft_load_config(config),
            prefix="dfly",
        )
        if not isinstance(draft, Glm5NextDFlyForCausalLM):
            raise TypeError("GLM-5.3 DFly speculator requires Glm5NextDFlyForCausalLM")
        language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        maybe_share_target_embed(draft, draft.model, language_model.model)
        head = share_target_lm_head(
            draft,
            get_target_lm_head(target_model, language_model),
            quantization=None,
        )
        if head is None or draft.model.embed_tokens is None:
            raise ValueError(
                "GLM-5.3 DFly requires compatible target embedding and LM head"
            )
        if (
            head.weight.dtype != self.dtype
            or draft.model.embed_tokens.weight.dtype != self.dtype
        ):
            raise ValueError(
                "GLM-5.3 DFly requires BF16 shared embedding and LM head weights"
            )
        draft.logits_processor.head_dtype = self.vllm_config.model_config.head_dtype
        self.block_keys = torch.zeros(
            self.max_num_reqs,
            self.num_query_per_req,
            draft.config.kv_lora_rank,
            dtype=self.dtype,
            device=self.device,
        )
        self._backbone_layer_names = set(draft.get_backbone_kv_cache_layer_names())
        self._acorr_layer_names = {draft.get_acorr_kv_cache_layer_name()}
        self.reuse = Glm5NextDFlyTargetReuse(target_model, draft, self.vllm_config)
        self.query_model = Glm5NextDFlyQueryModel(
            draft, self.draft_tokens, self.block_keys, self._sample_step
        )
        config.quant_config = draft.model.quant_config
        config.model_config.hf_config = draft.config
        config.model_config.hf_text_config = draft.config
        logger.info(
            "GLM-5.3 DFly2: %d layers, N=%d, TP=%d, DP=%d, "
            "target index/KV=%s/%s, acorr source=%d, cache=%s, max_len=%d",
            len(draft.model.layers),
            self.num_speculative_steps,
            config.parallel_config.tensor_parallel_size,
            config.parallel_config.data_parallel_size,
            draft.dfly_config.target_index_layers,
            draft.dfly_config.target_kv_layers,
            draft.dfly_config.attentive_source_layer,
            config.cache_config.cache_dtype,
            self.max_model_len,
        )
        return draft

    @property
    def attn_vllm_config(self) -> VllmConfig:
        return self._draft_vllm_config

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
        kernel_block_sizes: list[int],
    ) -> None:
        self.model_state = model_state
        self.kv_cache_config = kv_cache_config
        self.block_tables = block_tables
        self.target_input_buffers = target_input_buffers
        self.target_attn_groups = target_attn_groups

        # Separate AttentionGroup / metadata builders for the 3 backbone layers
        # (query_width tokens per req) and the attentive correction layer
        # (1 token per req), so persistent CUDA-graph buffers never collide.
        self.attn_groups, backbone_cg_support, _ = init_attn_backend(
            kv_cache_config,
            self.attn_vllm_config,
            self.device,
            active_layer_names=self._backbone_layer_names,
            kernel_block_sizes=kernel_block_sizes,
        )
        self.acorr_attn_groups, acorr_cg_support, _ = init_attn_backend(
            kv_cache_config,
            self.attn_vllm_config,
            self.device,
            active_layer_names=self._acorr_layer_names,
            kernel_block_sizes=kernel_block_sizes,
        )
        self.attn_cg_support = (
            backbone_cg_support
            if backbone_cg_support.min_cg_support.value
            <= acorr_cg_support.min_cg_support.value
            else acorr_cg_support
        )
        self._configure_decode_metadata_update()

        assert self.reuse is not None
        self.reuse.validate_groups(kv_cache_config)
        self._storage_validated = False
        self._slot_mappings = torch.full(
            (len(kv_cache_config.kv_cache_groups), self.max_num_tokens),
            PAD_SLOT_ID,
            dtype=torch.int64,
            device=self.device,
        )
        self._acorr_slot_mappings = torch.full(
            (len(kv_cache_config.kv_cache_groups), self.max_num_reqs),
            PAD_SLOT_ID,
            dtype=torch.int64,
            device=self.device,
        )

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        query_width = self.num_query_per_req
        max_reqs = min(self.max_num_reqs, self.max_num_tokens // query_width)
        if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL:
            cg_support = self.attn_cg_support
            if (
                cg_support.min_cg_support.value
                >= AttentionCGSupport.UNIFORM_BATCH.value
            ):
                self.cudagraph_manager = CudaGraphManager(
                    self._draft_vllm_config,
                    self.device,
                    CUDAGraphMode.FULL_DECODE_ONLY,
                    decode_query_lens={query_width: max_reqs},
                )
                logger.info(
                    "GLM-5.3 DFly CUDA graphs: FULL, %d tokens per request, "
                    "up to %d requests",
                    query_width,
                    max_reqs,
                )
                return
            logger.warning(
                "GLM-5.3 DFly draft attention (%s) does not support FULL CUDA graphs; "
                "using breakable PIECEWISE graphs.",
                cg_support.min_cg_attn_backend,
            )

        config = copy(self._draft_vllm_config)
        config.compilation_config = copy(config.compilation_config)
        compilation = config.compilation_config
        request_sizes = set(compilation.decode_cudagraph_capture_request_sizes or ())
        request_sizes.update(
            min(cdiv(size, query_width), max_reqs)
            for size in compilation.prefill_cudagraph_capture_token_sizes or ()
        )
        compilation.prefill_cudagraph_capture_token_sizes = sorted(
            n * query_width for n in request_sizes if 0 < n <= max_reqs
        )
        compilation.use_breakable_cudagraph = True
        mode = (
            CUDAGraphMode.NONE
            if cudagraph_mode == CUDAGraphMode.NONE
            else CUDAGraphMode.PIECEWISE
        )
        self.cudagraph_manager = CudaGraphManager(
            config, self.device, mode, decode_query_lens={query_width: max_reqs}
        )
        if mode != CUDAGraphMode.NONE:
            assert self.query_model is not None
            self.cudagraph_manager.init_breakable_cg_runner(self.query_model)
            logger.info(
                "GLM-5.3 DFly CUDA graphs: breakable PIECEWISE, query token buckets=%s",
                compilation.prefill_cudagraph_capture_token_sizes,
            )

    @torch.inference_mode()
    def capture(self) -> None:
        manager = self.cudagraph_manager
        if manager is None or not manager.needs_capture():
            return
        assert self.reuse is not None
        self.reuse.validate_storage()

        def create_forward_fn(
            desc: BatchExecutionDescriptor, warmup: bool
        ) -> Callable[[CUDAGraphMode], None]:
            count = desc.num_tokens
            batch = count // self.num_query_per_req
            self.block_tables.get_dummy_block_tables(batch)
            self._prepare_query(
                self._dummy_propose_inputs(), 0, batch, write_slots=True
            )
            self.draft_max_seq_len = (
                self.max_model_len
                if desc.cg_mode == CUDAGraphMode.FULL
                else self.num_query_per_req
            )
            metadata, slots = self._query_attention_state(
                desc, torch.zeros(batch, dtype=torch.int32, device="cpu")
            )

            def forward(cg_mode: CUDAGraphMode) -> None:
                self._run_query_model(count, metadata, slots, cg_mode)

            return forward

        manager.capture(
            create_forward_fn, progress_bar_desc="Capturing GLM-5.3 DFly CUDA graphs"
        )

    def _dummy_propose_inputs(self) -> DFlyProposeInputs:
        return DFlyProposeInputs(
            query_start_loc=self.input_buffers.query_start_loc,
            positions=self.input_buffers.positions,
            idx_mapping=self.idx_mapping,
            num_sampled=self.source_rows,
            num_rejected=self.source_rows,
            last_sampled=self.draft_tokens,
            last_hidden_states=self.target_hidden_states,
            temperature=self.temperature,
            seeds=self.seeds,
        )

    def _prepare_query(
        self,
        inputs: DFlyProposeInputs,
        num_reqs: int,
        padded_batch: int,
        write_slots: bool,
    ) -> None:
        assert self.reuse is not None
        assert isinstance(self.model, Glm5NextDFlyForCausalLM)
        prepare_dfly_inputs(
            input_ids=self.input_buffers.input_ids,
            positions=self.input_buffers.positions,
            is_padding=self.input_buffers.is_padding,
            query_start_loc=self.input_buffers.query_start_loc,
            seq_lens=self.input_buffers.seq_lens,
            active=self.active_requests,
            source_rows=self.source_rows,
            anchors=self.anchors,
            target_hidden_out=self.target_hidden_states,
            mrope_positions=None,
            draft_idx_mapping=self.idx_mapping,
            out_temperature=self.temperature,
            out_seeds=self.seeds,
            target_query_start_loc=inputs.query_start_loc,
            target_positions=inputs.positions,
            idx_mapping=inputs.idx_mapping,
            num_sampled=inputs.num_sampled,
            num_rejected=inputs.num_rejected,
            last_sampled=inputs.last_sampled,
            target_hidden=inputs.last_hidden_states,
            mrope_delta=None,
            temperature=inputs.temperature,
            seeds=inputs.seeds,
            max_model_len=self.max_model_len_gpu,
            mask_token_id=self.model.dfly_config.mask_token_id,
            query_width=self.num_query_per_req,
            num_reqs=num_reqs,
            padded_batch=padded_batch,
        )
        if write_slots:
            assert self._slot_mappings is not None
            for gid, groups in enumerate(self.attn_groups):
                if groups:
                    write_dfly_query_slots(
                        self._slot_mappings[gid],
                        self.input_buffers.positions,
                        self.active_requests,
                        self.block_tables.input_block_tables[gid],
                        self.block_tables.block_sizes[gid],
                        self.max_model_len_gpu,
                        self.num_query_per_req,
                        padded_batch,
                    )
        self.reuse.update_indices(
            active=self.active_requests,
            source_rows=self.source_rows,
            anchors=self.anchors,
            padded_batch=padded_batch,
            acorr_ctx_alive=self.acorr_ctx_alive,
            acorr_seq_lens=self.acorr_seq_lens,
            acorr_query_start_loc=self.acorr_query_start_loc,
            acorr_positions=self.acorr_positions,
        )

    def _sample_step(self, step: int, hidden: torch.Tensor) -> torch.Tensor:
        if self.draft_logits is None:
            if self.use_local_argmax_reduction:
                return self.model.get_top_tokens(hidden)
            return greedy_argmax(self.model.compute_logits(hidden))
        batch = hidden.shape[0]
        pos = self.anchors[:batch] + step
        return gumbel_sample(
            self.model.compute_logits(hidden),
            self.idx_mapping[:batch],
            self.temperature,
            self.seeds,
            pos,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=self.draft_logits.values,
            logits_cache_col=self._step_cols[step],
            use_fp64=self.use_fp64_gumbel,
            logits_cache_row_mapping=self.draft_logits.row_mapping,
        )

    def _query_attention_state(
        self, desc: BatchExecutionDescriptor, seq_lens_cpu_upper_bound: torch.Tensor
    ) -> tuple[dict[str, Any] | None, dict[str, torch.Tensor]]:
        assert self._slot_mappings is not None
        assert self._acorr_slot_mappings is not None
        count = desc.num_tokens
        batch = count // self.num_query_per_req
        backbone_metadata = self._build_attn_metadata(
            num_reqs=batch,
            batch_desc=desc,
            query_start_loc_np=self.arange_np[: batch + 1] * self.num_query_per_req,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            step=self.num_query_per_req,
            causal=True,
            slot_mappings=self._slot_mappings[:, :count],
        )

        # Build separate 1-token-per-request metadata for attentive correction.
        acorr_qsl_cpu = torch.from_numpy(self.arange_np[: batch + 1])
        acorr_seq_lens_upper = seq_lens_cpu_upper_bound[:batch].clamp(
            min=1, max=self.max_model_len
        )
        acorr_block_tables = [x[:batch] for x in self.block_tables.input_block_tables]
        acorr_metadata = build_attn_metadata(
            attn_groups=self.acorr_attn_groups,
            num_reqs=batch,
            num_tokens=batch,
            query_start_loc_gpu=self.acorr_query_start_loc[: batch + 1],
            query_start_loc_cpu=acorr_qsl_cpu,
            max_query_len=1,
            seq_lens=self.acorr_seq_lens[:batch],
            dcp_local_seq_lens=None,
            max_seq_len=min(self.draft_max_seq_len, self.max_model_len),
            block_tables=acorr_block_tables,
            slot_mappings=self._acorr_slot_mappings[:, :batch],
            kv_cache_config=self.kv_cache_config,
            causal=True,
            seq_lens_cpu_upper_bound=acorr_seq_lens_upper,
            positions=self.acorr_positions[:batch],
            is_prefilling=self.acorr_is_prefilling[:batch],
        )

        merged_metadata: dict[str, Any] = {}
        if backbone_metadata is not None:
            merged_metadata.update(backbone_metadata)
        if acorr_metadata is not None:
            merged_metadata.update(acorr_metadata)

        slots = build_slot_mappings_by_layer(
            self._slot_mappings[:, :count], self.kv_cache_config
        )
        return merged_metadata, slots

    def _run_query_model(
        self,
        count: int,
        metadata: dict[str, Any] | None,
        slots: dict[str, torch.Tensor] | None,
        cg_mode: CUDAGraphMode,
    ) -> None:
        assert self.query_model is not None
        batch = count // self.num_query_per_req
        model_inputs = dict(
            input_ids=self.input_buffers.input_ids[:count],
            positions=self.input_buffers.positions[:count],
            target_hidden=self.target_hidden_states[:batch],
            active=self.active_requests[:batch],
            acorr_ctx_alive=self.acorr_ctx_alive[:batch],
        )
        with set_forward_context(
            metadata,
            self._draft_vllm_config,
            num_tokens=count,
            cudagraph_runtime_mode=cg_mode,
            batch_descriptor=BatchDescriptor(num_tokens=count),
            slot_mapping=slots,
            is_padding=self.input_buffers.is_padding[:count],
        ):
            if cg_mode == CUDAGraphMode.PIECEWISE:
                assert self.cudagraph_manager is not None
                self.cudagraph_manager.run_pw_graph(self.query_model, model_inputs)
            else:
                self.query_model(**model_inputs)

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        batch = input_batch.num_reqs
        query_width = self.num_query_per_req
        count = batch * query_width
        if count > self.max_num_tokens:
            raise ValueError("GLM-5.3 DFly query block exceeds max_num_batched_tokens")
        result = self.draft_tokens[:batch]
        if batch == 0 or num_speculative_tokens == 0:
            return result.fill_(-1)
        assert self.reuse is not None
        descriptor = BatchExecutionDescriptor(CUDAGraphMode.NONE, count, batch)
        if not dummy_run and self.cudagraph_manager is not None:
            descriptor = self.cudagraph_manager.dispatch(
                batch, count, uniform_token_count=query_width, num_active_loras=0
            )
        padded_count = descriptor.num_tokens
        assert padded_count % query_width == 0
        padded_batch = padded_count // query_width
        if not dummy_run and not self._storage_validated:
            self.reuse.validate_storage()
            self._storage_validated = True

        with_attn = not (dummy_run and skip_attn_for_dummy_run)
        if dummy_run:
            inputs, num_reqs = self._dummy_propose_inputs(), 0
        else:
            inputs = DFlyProposeInputs(
                query_start_loc=input_batch.query_start_loc,
                positions=input_batch.positions,
                idx_mapping=input_batch.idx_mapping,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                last_hidden_states=last_hidden_states,
                temperature=temperature,
                seeds=seeds,
            )
            num_reqs = batch
        self._prepare_query(inputs, num_reqs, padded_batch, write_slots=with_attn)

        metadata = None
        draft_slots = None
        if with_attn:
            upper_bound = torch.zeros(padded_batch, dtype=torch.int32, device="cpu")
            upper_bound[:batch].copy_(input_batch.seq_lens_cpu_upper_bound[:batch])
            self.draft_max_seq_len = min(
                int(upper_bound.max()) + query_width, self.max_model_len
            )
            metadata, draft_slots = self._query_attention_state(descriptor, upper_bound)

        if descriptor.cg_mode == CUDAGraphMode.FULL:
            assert self.cudagraph_manager is not None
            self.cudagraph_manager.run_fullgraph(descriptor)
        else:
            self._run_query_model(
                padded_count, metadata, draft_slots, descriptor.cg_mode
            )
        return result
