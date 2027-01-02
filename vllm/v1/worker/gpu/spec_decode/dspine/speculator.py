# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.models.qwen4_exp.common.qsa_indexer import _logical_to_physical_qsa_slots
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
    DFlash2Speculator,
    context_anchor_rows,
)
from vllm.v1.worker.gpu.spec_decode.dspine.config import DSpine2SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator


def check_dspine_lm_head(lm_head: nn.Module) -> None:
    """Both DSpine generations read token rows directly from the head."""
    if not isinstance(
        lm_head.quant_method,
        (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
    ):
        raise ValueError("DSpine needs an unquantized lm_head.")


class DSpineSpeculator(DFlash2Speculator):
    _speculator_name = "DSpine"
    _candidate_top_k_key = "transition_top_k"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        assert vllm_config.speculative_config is not None
        draft_config = vllm_config.speculative_config.draft_model_config.hf_config
        _maybe_override_dspine_config(draft_config)
        super().__init__(vllm_config, device)

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        model = super().load_draft_model(target_model, target_attn_layer_names)
        check_dspine_lm_head(model.lm_head)
        return model

    def _prepare_candidates(self, model_output, num_reqs):
        hidden_states, final_pre_injection = model_output
        num_sample = num_reqs * self.num_speculative_steps
        sample_indices = self.sample_indices[:num_sample]
        candidate_ids, _ = self.model.compute_candidates(
            self.to_head_dtype(hidden_states[sample_indices])
        )
        final_pre_injection = final_pre_injection[sample_indices].view(
            num_reqs, self.num_speculative_steps, -1
        )
        candidate_ids = candidate_ids.view(
            num_reqs, self.num_speculative_steps, self.top_k
        )
        anchor_token_ids = self.input_buffers.input_ids[
            : num_reqs * self.num_query_per_req : self.num_query_per_req
        ]
        scores = self.model.compute_transition_scores(
            candidate_ids, final_pre_injection, anchor_token_ids
        )
        return candidate_ids, scores


def _maybe_override_dspine_config(config: PreTrainedConfig) -> None:
    """Map the original DSpine checkpoint's settings to the `dflash_config`
    keys that Speculators checkpoints use (see `update_dspine`)."""
    draft = config.dflash_config
    bridge = draft.get("selected_prefix_code_bridge")
    if bridge is None:
        return
    expected = {
        "draft_block_causal": True,
        "selected_prefix_terminal": False,
        "selected_prefix_feature_writes": True,
        "selected_prefix_feature_write_mode": "independent",
        "selected_prefix_feature_layers": list(range(1, config.num_hidden_layers + 1)),
    }
    if (
        getattr(config, "is_causal", True) is False
        or any(draft.get(key) != value for key, value in expected.items())
        or draft.get("selected_prefix_feature_next_token_rows", False)
        or draft.get("selected_prefix_feature_reliability") is not None
    ):
        raise ValueError("DSpine requires independent causal writes at every layer.")
    second = getattr(config, "code_bridge_second_pass", {})
    refine = draft.get("selected_prefix_last_write_refine", {})
    if (
        second.get("mode") != "serial_table"
        or second.get("first_exact") != config.num_hidden_layers - 1
        or refine.get("kind") != "exact_sender"
        or second.get("head_topk") != refine.get("head_topk")
    ):
        raise ValueError(
            "DSpine requires matching serial last-write refinement settings."
        )
    draft.update(
        block_size=config.block_size,
        transfer_dim=bridge["code_size"],
        message_dim=bridge["rank"],
        transition_top_k=second["head_topk"],
        transfer_space_eps=bridge["eps"],
        causal=True,
        sample_from_anchor=False,
    )


# Qwen4 b8 reads the verified target prefix. DFlash2's context projections
# and transition sampler both assume a draft KV cache or a transition table.
_K_SEL = DSpine2SpeculatorConfig.k_sel
_W_LOC = DSpine2SpeculatorConfig.w_loc
_COMPRESS_RATIO = 4
_N_SPARSE = _K_SEL - _W_LOC
_QSA_COLS = _K_SEL // _COMPRESS_RATIO
_GDN_LAYERS = DSpine2SpeculatorConfig.gdn_layers
_AUX_LAYERS = DSpine2SpeculatorConfig.aux_layers
_AUX_INDICES = tuple(
    _AUX_LAYERS.index(i) for i in DSpine2SpeculatorConfig.feature_layers
)
_GDN_AUX_INDICES = tuple(_AUX_LAYERS.index(i) for i in _GDN_LAYERS)


def _full_vocab_weight(
    module: nn.Module, vocab_size: int, tp_group: Any
) -> torch.Tensor:
    """Reconstruct the logical vocabulary in the target's token order."""
    local = module.weight.detach()
    if local.dtype != torch.bfloat16:
        raise NotImplementedError("DSpine2 requires BF16 target vocabulary weights.")
    if tp_group.world_size == 1 or local.shape[0] >= vocab_size:
        return local[:vocab_size].contiguous()
    gathered = tp_group.all_gather(local.contiguous(), dim=0)
    get_mapping = getattr(module, "get_sharded_to_full_mapping", None)
    mapping = get_mapping() if get_mapping is not None else None
    if mapping is None:
        return gathered[:vocab_size].contiguous()
    indices = torch.tensor(mapping[:vocab_size], device=local.device, dtype=torch.long)
    return gathered.index_select(0, indices)


def qsa_page_indices(
    physical: torch.Tensor, valid: torch.Tensor, num_pages: int, page_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return safe gather indices and a broadcast mask for invalid KV rows."""
    page = physical // page_size
    invalid = ~valid
    invalid.logical_or_(page < 0).logical_or_(page >= num_pages)
    return page.clamp_(0, num_pages - 1), physical % page_size, invalid[..., None, None]


class DSpine2GraphManager(CudaGraphManager):
    """Capture the read-only b8 forward after the target commits its rows."""

    def capture_draft(self, worker: DSpine2Speculator) -> None:
        self.inputs: dict[int, dict[str, Any]] = {}

        from torch.utils._pytree import tree_map

        # Only one batch runs on the worker stream at a time. All capture
        # sizes can read views into the same persistent staging allocation.
        def allocate(n: int):
            hidden = worker._bnd[34].new_zeros((n, worker.hidden_size))
            index = torch.zeros(n, dtype=torch.int32, device=self.device)
            valid = torch.zeros(n, dtype=torch.bool, device=self.device)
            return dict(
                anc_tok=index.long(),
                anc_pos=index.long(),
                valid_prev=valid,
                h_prev=hidden,
                aux_prev=hidden.new_zeros((n, len(_AUX_INDICES), worker.hidden_size)),
                qsa_sel_positions={
                    lid: index.new_full((n, _K_SEL), -1)
                    for lid in worker._qsa_layer_ids
                },
                qsa_sel_counts={lid: index.clone() for lid in worker._qsa_layer_ids},
                gdn_state_slots={lid: index.clone() for lid in _GDN_LAYERS},
                gdn_bnd_x={
                    lid: buf.new_zeros((n, *buf.shape[1:]))
                    for lid, buf in worker._bnd.items()
                },
                gdn_bnd_valid=valid.new_zeros((n, 3)),
            )

        staging = None

        def prepare(desc: BatchExecutionDescriptor):
            nonlocal staging
            n = desc.num_reqs
            assert n is not None and 0 < n <= worker.max_num_reqs
            # FULL descriptors are captured largest first. Avoid allocating
            # for scheduler slots that are never eligible for replay.
            if staging is None:
                staging = allocate(n)
            assert n <= staging["anc_tok"].shape[0]
            args = tree_map(lambda t: t[:n], staging)
            self.inputs[n] = args
            pools = {lid: worker._gdn_layers[lid].kv_cache[1] for lid in _GDN_LAYERS}

            def forward(mode: CUDAGraphMode) -> None:
                # Allocate the reader's request and column indices in the graph
                # pool so they survive after the capture callback is released.
                reader = worker._make_qsa_kv_reader(n)
                out, _ = worker.model.forward_draft_step(
                    **args, qsa_kv_reader=reader, gdn_ssm_pools=pools
                )
                worker.draft_tokens[:n].copy_(out)

            return forward

        self.capture(prepare, "Capturing DSpine2 draft graphs")

    def release_graphs(self) -> None:
        super().release_graphs()
        self.inputs = {}

    def replay_draft(self, n: int, inputs: dict[str, Any]) -> bool:
        desc = self.dispatch(n, n, 1, 0)
        # Never let padded requests read a live target state or block table.
        if (
            desc.cg_mode != CUDAGraphMode.FULL
            or desc.num_reqs != n
            or n not in self.inputs
        ):
            return False
        for name, dst in self.inputs[n].items():
            src = inputs[name]
            if isinstance(dst, dict):
                for lid, tensor in dst.items():
                    tensor.copy_(src[lid])
            else:
                dst.copy_(src)
        self.run_fullgraph(desc)
        return True


class DSpine2Speculator(DraftModelSpeculator):
    """DSpine with Qwen4 target-state reads and a causal tail corrector."""

    _speculator_name = "DSpine2"
    graph_manager_cls = DSpine2GraphManager
    draft_graph: DSpine2GraphManager | None = None

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        self._qsa_layer_ids = DSpine2SpeculatorConfig.qsa_layers
        self._qsa_layers: dict[int, nn.Module] = {}
        self._gdn_layers: dict[int, nn.Module] = {}
        self._qsa_snapshots: dict[int, torch.Tensor] = {
            lid: torch.empty(
                (self.max_num_tokens, _QSA_COLS),
                dtype=torch.int32,
                device=device,
            )
            for lid in self._qsa_layer_ids
        }
        self._qsa_hooks: list[Any] = []
        self._kv_group_by_qsa_lid: dict[int, int] = {}

        # Invalid rows share a scratch slot, never a live request's history.
        max_reqs = self.max_num_reqs + 1
        self._bnd = {
            lid: torch.zeros(
                (max_reqs, 3, self.hidden_size), dtype=torch.bfloat16, device=device
            )
            for lid in _GDN_LAYERS
        }
        self._bnd_valid = torch.zeros((max_reqs, 3), dtype=torch.bool, device=device)

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        self._bnd_valid[req_index].zero_()
        for history in self._bnd.values():
            history[req_index].zero_()

    def reset_state(self) -> None:
        self._bnd_valid.zero_()
        for history in self._bnd.values():
            history.zero_()

    def _remove_qsa_hooks(self) -> None:
        for hook in self._qsa_hooks:
            hook.remove()
        self._qsa_hooks.clear()

    def shutdown(self) -> None:
        self.draft_graph = None
        self._remove_qsa_hooks()
        super().shutdown()

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        self.draft_graph = None
        self._remove_qsa_hooks()
        target_language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else getattr(target_model, "language_model", target_model)
        )
        decoder = getattr(target_language_model, "model", target_language_model)
        layers = getattr(decoder, "layers", None)
        if layers is None:
            raise ValueError("Qwen4 DSpine2 target does not expose decoder layers.")
        if tuple(getattr(decoder, "aux_hidden_state_layers", ())) != _AUX_LAYERS:
            raise ValueError(f"DSpine2 requires target capture layers {_AUX_LAYERS}.")
        if getattr(decoder, "_aux_hidden_state_source", None) != "hc_mix":
            raise ValueError("DSpine2 requires native hc_mix capture.")
        embed = getattr(decoder, "embed_tokens", None)
        if embed is None:
            embed = getattr(target_language_model, "embed_tokens", None)
        head = get_target_lm_head(target_model, target_language_model)
        if embed is None or head is None:
            raise ValueError("Qwen4 target must expose embed_tokens and lm_head.")
        check_dspine_lm_head(head)
        for ids, attr, modules in (
            (self._qsa_layer_ids, "self_attn", self._qsa_layers),
            (_GDN_LAYERS, "linear_attn", self._gdn_layers),
        ):
            for lid in ids:
                if lid >= len(layers) or getattr(layers[lid], attr, None) is None:
                    raise ValueError(f"Qwen4 layer {lid} must expose {attr}.")
                modules[lid] = getattr(layers[lid], attr)

        model = get_model(
            vllm_config=self.vllm_config,
            model_config=self.draft_model_config,
            load_config=get_draft_load_config(self.vllm_config),
        )
        tp = get_tp_group()
        model.bind_target_vocab_and_pack(
            _full_vocab_weight(embed, self.vocab_size, tp),
            _full_vocab_weight(head, self.vocab_size, tp),
            device=self.device,
            tp_rank=tp.rank_in_group,
            tp_size=tp.world_size,
        )
        for lid, attn in self._qsa_layers.items():
            self._register_qsa_hook(lid, attn)
        return model

    def _register_qsa_hook(self, lid: int, attn: nn.Module) -> None:
        snapshot = self._qsa_snapshots[lid]

        def _hook(
            module: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
            output: Any,
        ) -> None:
            del output
            buf = getattr(module, "topk_indices_buffer", None)
            if buf is None or buf.shape[1] < _QSA_COLS:
                raise RuntimeError("Missing QSA block selection buffer.")
            hidden = kwargs.get("hidden_states")
            if hidden is None and len(args) > 1:
                hidden = args[1]
            if not isinstance(hidden, torch.Tensor):
                raise RuntimeError("Missing QSA attention input.")
            rows = min(hidden.shape[0], snapshot.shape[0], buf.shape[0])
            if rows > 0:
                snapshot[:rows].copy_(buf[:rows, :_QSA_COLS])

        self._qsa_hooks.append(attn.register_forward_hook(_hook, with_kwargs=True))

    def set_attn(
        self,
        model_state: Any,
        kv_cache_config: Any,
        block_tables: Any,
        target_input_buffers: Any,
        target_attn_groups: Any,
        kernel_block_sizes: list[int],
    ) -> None:
        del kernel_block_sizes
        self.draft_graph = None
        self.model_state = model_state
        self.kv_cache_config = kv_cache_config
        self.block_tables = block_tables
        self.target_input_buffers = target_input_buffers
        self.target_attn_groups = target_attn_groups
        self.attn_groups = []
        self.attn_cg_support = None
        self.supports_decode_metadata_update = False
        # Indexer and main KV groups can both contain the same decoder layer.
        group_by_name = kv_cache_config.group_id_by_layer
        self._kv_group_by_qsa_lid = {}
        for lid, attn in self._qsa_layers.items():
            gid = group_by_name.get(attn.layer_name)
            if gid is None:
                raise ValueError(
                    f"Cannot locate the KV cache group for Qwen4 QSA layer {lid}."
                )
            self._kv_group_by_qsa_lid[lid] = gid

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        self.draft_graph = None
        if (
            cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            and self.speculative_config.enforce_eager is False
        ):
            self.draft_graph = self.graph_manager_cls(
                self.vllm_config,
                self.device,
                CUDAGraphMode.FULL_DECODE_ONLY,
                decode_query_lens={1: self.max_num_reqs},
            )

    def capture(self) -> None:
        if self.draft_graph is not None:
            self.draft_graph.capture_draft(self)

    def _gdn_state_slots(self, md: Any, committed: torch.Tensor) -> torch.Tensor:
        num_reqs = len(committed)
        spec = getattr(md, "spec_state_indices_tensor", None)
        other = getattr(md, "non_spec_state_indices_tensor", None)
        if spec is None or not spec.numel():
            if other is None or not other.numel():
                raise RuntimeError("No GDN state indices in target metadata.")
            slot = other[:num_reqs].to(self.device)
        else:
            col = (committed.long() - 1).clamp(0, spec.shape[1] - 1)
            if other is None or not other.numel():
                # The GDN builder can trim trailing padding from spec-only batches.
                spec = spec[:num_reqs]
                slot = spec.gather(1, col[: len(spec), None]).squeeze(1)
            else:
                mask = md.spec_sequence_masks[:num_reqs].bool()
                spec_row = (mask.long().cumsum(0) - 1).clamp_min(0)
                other_row = ((~mask).long().cumsum(0) - 1).clamp_min(0)
                slot = torch.where(mask, spec[spec_row, col], other[other_row])
        if slot.shape[0] < num_reqs:
            slot = torch.nn.functional.pad(slot, (0, num_reqs - slot.shape[0]))
        return slot.int().clamp_min(0).masked_fill(committed == 0, 0)

    def _normalize_qsa_positions(
        self, raw_groups: torch.Tensor, committed_len: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        columns = torch.arange(_K_SEL, device=raw_groups.device)
        tail_start = committed_len - _W_LOC
        # Expand Qwen4's selected groups, reserving the last 512 positions
        # for the contiguous window required by b8.
        cand = raw_groups.long().repeat_interleave(_COMPRESS_RATIO, dim=1)
        cand = cand * _COMPRESS_RATIO + columns % _COMPRESS_RATIO
        valid = (cand >= 0) & (cand < tail_start[:, None])
        # Keep the first sparse hits in selection order, then append the
        # contiguous tail immediately after the last valid sparse token.
        order = torch.where(valid, columns, _K_SEL).argsort(dim=1)
        long_out = cand.masked_fill(~valid, -1).gather(1, order)
        long_out[:, _N_SPARSE:] = -1
        n_sp = valid.sum(dim=1).clamp_max(_N_SPARSE)
        offsets = columns[:_W_LOC]
        long_out.scatter_(1, n_sp[:, None] + offsets, tail_start[:, None] + offsets)
        use_long = committed_len > _K_SEL
        short = torch.where(columns < committed_len[:, None], columns, -1)
        out = torch.where(use_long[:, None], long_out, short)
        cnt = torch.where(use_long, n_sp + _W_LOC, committed_len.clamp_min(0))
        return out.int(), cnt.int()

    def _make_qsa_kv_reader(self, num_reqs: int):
        reqs = torch.arange(num_reqs, device=self.device)[:, None]
        columns = torch.arange(_K_SEL, device=self.device)

        def _reader(
            lid: int, positions: torch.Tensor, counts: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            gid = self._kv_group_by_qsa_lid[lid]
            table = self.block_tables.input_block_tables[gid][:num_reqs]
            block_size = int(self.block_tables.block_sizes[gid])
            physical = _logical_to_physical_qsa_slots(
                table, reqs, positions, block_size
            )
            # Page zero is reserved. The shared mapper also returns -1 for padding.
            valid = physical >= block_size
            valid.logical_and_(columns[: positions.shape[1]] < counts[:, None])
            return self._read_qsa_rows(self._qsa_layers[lid], physical, valid)

        return _reader

    def _read_qsa_rows(
        self, attn: nn.Module, physical: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cache = attn.kv_cache
        if not isinstance(cache, torch.Tensor) or cache.dtype != torch.bfloat16:
            raise NotImplementedError("DSpine2 requires BF16 QSA KV on CUDA.")
        if (
            cache.ndim != 4
            or cache.shape[1] != attn.num_kv_heads
            or cache.shape[-1] != 2 * attn.head_dim
        ):
            raise ValueError("Expected QSA cache [pages, heads, tokens, K+V].")
        page, token, mask = qsa_page_indices(
            physical, valid, cache.shape[0], cache.shape[2]
        )
        rows = cache.transpose(1, 2)[page, token].masked_fill_(mask, 0)
        return rows[..., : attn.head_dim], rows[..., attn.head_dim :]

    def _profile_draft(self, n: int) -> torch.Tensor:
        # Profiling runs before KV binding. All zero inputs are read-only.
        hidden = torch.zeros(
            (n, self.hidden_size), device=self.device, dtype=torch.bfloat16
        )
        tokens = torch.zeros(n, device=self.device, dtype=torch.long)
        counts = tokens.int()
        positions = counts.new_full((n, _K_SEL), -1)
        boundary = hidden.new_zeros((n, 3, self.hidden_size))
        kv_shape = (
            n,
            _K_SEL,
            self.model.local_kv_heads,
            DSpine2SpeculatorConfig.qsa_head_dim,
        )
        out, _ = self.model.forward_draft_step(
            anc_tok=tokens,
            anc_pos=tokens + 1,
            valid_prev=tokens.bool(),
            h_prev=hidden,
            aux_prev=hidden.new_zeros((n, len(_AUX_INDICES), self.hidden_size)),
            qsa_sel_positions=dict.fromkeys(self._qsa_layer_ids, positions),
            qsa_sel_counts=dict.fromkeys(self._qsa_layer_ids, counts),
            qsa_kv_reader=lambda *_: (
                hidden.new_zeros(kv_shape),
                hidden.new_zeros(kv_shape),
            ),
            gdn_ssm_pools={},
            gdn_state_slots=dict.fromkeys(_GDN_LAYERS, counts),
            gdn_bnd_x=dict.fromkeys(_GDN_LAYERS, boundary),
            gdn_bnd_valid=tokens.bool()[:, None].expand(-1, 3),
        )
        return out

    def _update_gdn_history(
        self,
        state_idx: torch.Tensor,
        last_rows: torch.Tensor,
        committed: torch.Tensor,
        aux: list[torch.Tensor],
    ) -> None:
        # Shift by the number of verified tokens and retain only the last
        # three rows. Rejected draft rows never enter the next convolution.
        columns = torch.arange(3, device=self.device)
        shifted = committed[:, None] + columns
        from_new = shifted >= 3
        old = (state_idx[:, None], shifted.clamp_max(2))
        new_rows = (last_rows[:, None] + columns - 2).clamp_min(0)
        self._bnd_valid[state_idx] = from_new | self._bnd_valid[old]
        for lid, tap in zip(_GDN_LAYERS, _GDN_AUX_INDICES):
            history = self._bnd[lid]
            history[state_idx] = torch.where(
                from_new[..., None], aux[tap][new_rows].to(history.dtype), history[old]
            )

    def propose(
        self,
        input_batch: Any,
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
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: Any = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        if num_speculative_tokens not in (None, self.num_speculative_steps):
            raise ValueError(
                f"Qwen4 DSpine2 requires 7 proposals, got {num_speculative_tokens}."
            )
        if dummy_run and dp_sync_state is not None:
            num_reqs = min(num_reqs, dp_sync_state.num_reqs)
        if not num_reqs:
            return self.draft_tokens[:0]
        if dummy_run or is_profile or skip_attn_for_dummy_run:
            return self._profile_draft(num_reqs)

        hidden = self.hidden_size
        if aux_hidden_states is None or len(aux_hidden_states) != len(_AUX_LAYERS):
            raise RuntimeError(
                "Qwen4 DSpine2 requires exactly seven target auxiliary states, "
                f"got {None if aux_hidden_states is None else len(aux_hidden_states)}."
            )
        if (
            not torch.is_tensor(last_hidden_states)
            or last_hidden_states.shape[-1] != hidden
        ):
            raise RuntimeError(
                "Qwen4 DSpine2 requires target hidden states with width "
                f"{hidden}, got {getattr(last_hidden_states, 'shape', None)}."
            )

        idx = input_batch.idx_mapping[:num_reqs].long()
        state_idx = idx.masked_fill(idx < 0, self.max_num_reqs)
        last_rows, c_rows = context_anchor_rows(
            num_reqs, input_batch.query_start_loc, num_rejected
        )
        last_rows.clamp_max_(last_hidden_states.shape[0] - 1)
        committed_len = (
            input_batch.seq_lens[:num_reqs].long() - num_rejected[:num_reqs]
        ).clamp_min(0)
        c_rows.masked_fill_(idx < 0, 0)
        should_draft = (c_rows > 0) & (num_sampled[:num_reqs] > 0)

        qsa_positions, qsa_counts = {}, {}
        for lid in self._qsa_layer_ids:
            qsa_positions[lid], qsa_counts[lid] = self._normalize_qsa_positions(
                self._qsa_snapshots[lid][last_rows], committed_len
            )

        gdn_state_slots: dict[int, torch.Tensor] = {}
        gdn_ssm_pools: dict[int, torch.Tensor] = {}
        for lid in _GDN_LAYERS:
            gdn = self._gdn_layers[lid]
            md = attn_metadata.get(gdn.prefix)
            if md is None:
                raise RuntimeError(
                    f"Missing target GDN metadata for layer {lid} ({gdn.prefix})."
                )
            gdn_state_slots[lid] = self._gdn_state_slots(md, c_rows)
            cache = getattr(gdn, "kv_cache", None)
            if not isinstance(cache, (tuple, list)) or len(cache) < 2:
                raise RuntimeError(f"Missing GDN state pool for layer {lid}.")
            gdn_ssm_pools[lid] = cache[1]

        # Advance prefill history too, but only after validating both GDN layers.
        self._update_gdn_history(state_idx, last_rows, c_rows, aux_hidden_states)
        anc_tok = (
            last_sampled[idx.clamp_min(0)]
            .reshape(num_reqs)
            .long()
            .masked_fill(~should_draft, 0)
        )
        inputs = dict(
            anc_tok=anc_tok,
            anc_pos=committed_len,
            valid_prev=should_draft & (committed_len > 0),
            h_prev=last_hidden_states[last_rows].bfloat16(),
            aux_prev=torch.stack(
                [aux_hidden_states[i][last_rows] for i in _AUX_INDICES], dim=1
            ).bfloat16(),
            qsa_sel_positions=qsa_positions,
            qsa_sel_counts=qsa_counts,
            gdn_state_slots=gdn_state_slots,
            gdn_bnd_x={lid: history[state_idx] for lid, history in self._bnd.items()},
            gdn_bnd_valid=self._bnd_valid[state_idx],
        )
        if (
            self.draft_graph is not None
            and not input_batch.has_prefill
            and self.draft_graph.replay_draft(num_reqs, inputs)
        ):
            out = self.draft_tokens[:num_reqs]
        else:
            out, _ = self.model.forward_draft_step(
                **inputs,
                qsa_kv_reader=self._make_qsa_kv_reader(num_reqs),
                gdn_ssm_pools=gdn_ssm_pools,
            )
        return out.masked_fill(~should_draft[:, None], -1)
