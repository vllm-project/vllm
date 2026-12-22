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
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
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


class DSpine2Speculator(DraftModelSpeculator):
    """DSpine with Qwen4 target-state reads and a causal tail corrector."""

    _speculator_name = "DSpine2"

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
        self._remove_qsa_hooks()
        super().shutdown()

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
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
        self.model_state = model_state
        self.kv_cache_config = kv_cache_config
        self.block_tables = block_tables
        self.target_input_buffers = target_input_buffers
        self.target_attn_groups = target_attn_groups
        self.attn_groups = []
        self.attn_cg_support = None
        self.supports_decode_metadata_update = False
        # Indexer and main KV groups can both contain the same decoder layer.
        group_by_name = {
            name: gid
            for gid, group in enumerate(kv_cache_config.kv_cache_groups)
            for name in group.layer_names
        }
        self._kv_group_by_qsa_lid = {}
        for lid, attn in self._qsa_layers.items():
            gid = group_by_name.get(attn.layer_name)
            if gid is None:
                raise ValueError(
                    f"Cannot locate the KV cache group for Qwen4 QSA layer {lid}."
                )
            self._kv_group_by_qsa_lid[lid] = gid

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        if cudagraph_mode != CUDAGraphMode.NONE:
            raise NotImplementedError(
                "Qwen4 DSpine2 first version supports eager execution only; "
                f"got cudagraph_mode={cudagraph_mode}."
            )

    def capture(self) -> None:
        return

    def _gdn_state_slots(
        self,
        md: Any,
        c: torch.Tensor,
        commit_row: torch.Tensor,
        num_reqs: int,
    ) -> torch.Tensor:
        device = self.device
        spec_state = getattr(md, "spec_state_indices_tensor", None)
        non_spec_state = getattr(md, "non_spec_state_indices_tensor", None)
        if spec_state is None or spec_state.numel() == 0:
            if non_spec_state is None:
                raise RuntimeError("No GDN state indices in target metadata.")
            slot = non_spec_state[:num_reqs].to(device=device, dtype=torch.int32)
        else:
            col = (c.long() - 1).clamp(0, spec_state.shape[1] - 1)
            if non_spec_state is None or non_spec_state.numel() == 0:
                slot = spec_state[:num_reqs].gather(1, col[:, None]).squeeze(1)
            else:
                mask = md.spec_sequence_masks[:num_reqs].bool()
                spec_row = mask.long().cumsum(0) - 1
                other_row = (~mask).long().cumsum(0) - 1
                slot = torch.where(
                    mask,
                    spec_state[spec_row.clamp_min(0), col],
                    non_spec_state[other_row.clamp_min(0)],
                )
            slot = slot.int()
        return torch.where((slot > 0) & commit_row, slot, 0)

    def _normalize_qsa_positions(
        self, raw_groups: torch.Tensor, committed_len: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = raw_groups.device
        batch = raw_groups.shape[0]
        k_arange = torch.arange(_K_SEL, device=device)
        short = k_arange[None].expand(batch, -1)
        short = torch.where(short < committed_len[:, None], short, -1)
        short_cnt = committed_len.clamp(0, _K_SEL)

        tail_start = committed_len - _W_LOC
        sub = torch.arange(_COMPRESS_RATIO, device=device)
        groups = raw_groups.long()
        cand = (groups[..., None] * _COMPRESS_RATIO + sub[None, None]).reshape(
            batch, _K_SEL
        )
        valid = (cand >= 0) & (cand < tail_start[:, None])
        # Keep the first sparse hits in selection order, then append the
        # contiguous tail immediately after the last valid sparse token.
        order = torch.where(valid, k_arange, _K_SEL).argsort(dim=1)
        long_out = cand.masked_fill(~valid, -1).gather(1, order)
        long_out[:, _N_SPARSE:] = -1
        n_sp = valid.sum(dim=1).clamp_max(_N_SPARSE)
        offsets = k_arange[:_W_LOC]
        long_out.scatter_(1, n_sp[:, None] + offsets, tail_start[:, None] + offsets)
        long_cnt = n_sp + _W_LOC
        use_long = committed_len > _K_SEL
        out = torch.where(use_long[:, None], long_out, short)
        cnt = torch.where(use_long, long_cnt, short_cnt)
        return out.to(torch.int32), cnt.to(torch.int32)

    def _make_qsa_kv_reader(self, num_reqs: int):
        def _reader(
            lid: int, positions: torch.Tensor, counts: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            gid = self._kv_group_by_qsa_lid[lid]
            table = self.block_tables.input_block_tables[gid][:num_reqs]
            block_size = int(self.block_tables.block_sizes[gid])
            reqs = torch.arange(num_reqs, device=positions.device)[:, None]
            physical = _logical_to_physical_qsa_slots(
                table, reqs, positions, block_size
            )
            # Page zero is reserved. The shared mapper also returns -1 for padding.
            columns = torch.arange(positions.shape[1], device=positions.device)
            valid = (physical >= block_size) & (columns < counts[:, None])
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
        page_size = cache.shape[2]
        page = physical // page_size
        valid = valid & (page >= 0) & (page < cache.shape[0])
        rows = cache.transpose(1, 2)[
            page.clamp(0, cache.shape[0] - 1), physical % page_size
        ]
        rows.masked_fill_(~valid[..., None, None], 0)
        return rows[..., : attn.head_dim], rows[..., attn.head_dim :]

    def _dummy_qsa_kv_reader(self, num_reqs: int):
        shape = (
            num_reqs,
            _K_SEL,
            self.model.local_kv_heads,
            DSpine2SpeculatorConfig.qsa_head_dim,
        )

        def _reader(lid: int, positions: torch.Tensor, counts: torch.Tensor):
            del lid, positions, counts
            return (
                torch.zeros(shape, dtype=torch.bfloat16, device=self.device),
                torch.zeros(shape, dtype=torch.bfloat16, device=self.device),
            )

        return _reader

    def _update_gdn_history(
        self,
        state_idx: torch.Tensor,
        last_rows: torch.Tensor,
        committed: torch.Tensor,
        aux: list[torch.Tensor],
    ) -> None:
        # Relative to the first committed row, negative offsets refer to
        # the previous chunk's three most recent convolution inputs.
        columns = torch.arange(3, device=self.device)
        offsets = committed[:, None] + columns - 3
        from_new = offsets >= 0
        old_cols = (offsets + 3).clamp_max(2).long()
        new_rows = (last_rows[:, None] + columns - 2).clamp_min(0)
        valid = self._bnd_valid[state_idx].gather(1, old_cols)
        self._bnd_valid[state_idx] = from_new | valid
        for lid, tap in zip(_GDN_LAYERS, _GDN_AUX_INDICES):
            history = self._bnd[lid]
            old = history[state_idx].gather(
                1, old_cols[..., None].expand(-1, -1, self.hidden_size)
            )
            history[state_idx] = torch.where(
                from_new[..., None], aux[tap][new_rows].to(history.dtype), old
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
        del slot_mappings, next_prefill_tokens, temperature, seeds
        del dp_sync_state, mm_inputs
        num_reqs = input_batch.num_reqs
        if num_speculative_tokens not in (None, self.num_speculative_steps):
            raise ValueError(
                f"Qwen4 DSpine2 requires 7 proposals, got {num_speculative_tokens}."
            )
        if num_reqs == 0:
            return torch.empty(
                (0, self.num_speculative_steps),
                dtype=torch.int64,
                device=self.device,
            )

        hidden = self.hidden_size
        if dummy_run or is_profile or skip_attn_for_dummy_run:
            c = num_reqs
            qsa_pos = {
                lid: torch.full((c, _K_SEL), -1, dtype=torch.int32, device=self.device)
                for lid in self._qsa_layer_ids
            }
            qsa_cnt = {
                lid: torch.zeros(c, dtype=torch.int32, device=self.device)
                for lid in self._qsa_layer_ids
            }
            zeros_h = torch.zeros((c, hidden), dtype=torch.bfloat16, device=self.device)
            zeros_bnd = torch.zeros(
                (c, 3, hidden), dtype=torch.bfloat16, device=self.device
            )
            out, _ = self.model.forward_draft_step(
                anc_tok=torch.zeros(c, dtype=torch.int64, device=self.device),
                anc_pos=torch.ones(c, dtype=torch.int64, device=self.device),
                valid_prev=torch.zeros(c, dtype=torch.bool, device=self.device),
                h_prev=zeros_h,
                aux_prev=torch.zeros(
                    (c, 5, hidden), dtype=torch.bfloat16, device=self.device
                ),
                qsa_sel_positions=qsa_pos,
                qsa_sel_counts=qsa_cnt,
                qsa_kv_reader=self._dummy_qsa_kv_reader(c),
                gdn_ssm_pools={},
                gdn_state_slots={
                    lid: torch.zeros(c, dtype=torch.int32, device=self.device)
                    for lid in _GDN_LAYERS
                },
                gdn_bnd_x={lid: zeros_bnd for lid in _GDN_LAYERS},
                gdn_bnd_valid=torch.zeros((c, 3), dtype=torch.bool, device=self.device),
            )
            return out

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
        qsl = input_batch.query_start_loc
        q_lens = (qsl[1 : num_reqs + 1] - qsl[:num_reqs]).int()
        rejected = num_rejected[:num_reqs].int()
        c_rows = (q_lens - rejected).clamp_min(0)
        committed_len = (
            input_batch.seq_lens[:num_reqs].long() - rejected.long()
        ).clamp_min(0)
        last_rows = (qsl[1 : num_reqs + 1] - rejected - 1).clamp(
            0, last_hidden_states.shape[0] - 1
        )
        commit_row = (idx >= 0) & (c_rows > 0)
        should_draft = commit_row & (num_sampled[:num_reqs] > 0)

        # Every drafting row has a committed feature in this batch. Only
        # GDN convolution history has to survive across batches.
        self._update_gdn_history(
            state_idx, last_rows, c_rows.masked_fill(~commit_row, 0), aux_hidden_states
        )
        # Normalize each QSA layer's selected compressed groups to logical positions.
        qsa_positions: dict[int, torch.Tensor] = {}
        qsa_counts: dict[int, torch.Tensor] = {}
        for lid in self._qsa_layer_ids:
            raw = self._qsa_snapshots[lid][last_rows]
            pos, cnt = self._normalize_qsa_positions(raw, committed_len)
            qsa_positions[lid] = pos
            qsa_counts[lid] = cnt

        gdn_state_slots: dict[int, torch.Tensor] = {}
        gdn_ssm_pools: dict[int, torch.Tensor] = {}
        for lid in _GDN_LAYERS:
            gdn = self._gdn_layers[lid]
            md = attn_metadata.get(getattr(gdn, "prefix", None))
            if md is None:
                raise RuntimeError(
                    f"Missing target GDN metadata for layer {lid} "
                    f"(prefix={getattr(gdn, 'prefix', None)!r})."
                )
            gdn_state_slots[lid] = self._gdn_state_slots(
                md, c_rows, commit_row, num_reqs
            )
            cache = getattr(gdn, "kv_cache", None)
            if not (isinstance(cache, (tuple, list)) and len(cache) > 1):
                raise RuntimeError(
                    f"Qwen4 GDN layer {lid} does not expose a bound SSM state pool."
                )
            gdn_ssm_pools[lid] = cache[1]

        anc_tok = (
            last_sampled[idx.clamp_min(0)]
            .reshape(num_reqs)
            .long()
            .masked_fill(~should_draft, 0)
        )
        out, _ = self.model.forward_draft_step(
            anc_tok=anc_tok,
            anc_pos=committed_len,
            valid_prev=should_draft & (committed_len > 0),
            h_prev=last_hidden_states[last_rows].bfloat16(),
            aux_prev=torch.stack(
                [aux_hidden_states[i][last_rows] for i in _AUX_INDICES], dim=1
            ).bfloat16(),
            qsa_sel_positions=qsa_positions,
            qsa_sel_counts=qsa_counts,
            qsa_kv_reader=self._make_qsa_kv_reader(num_reqs),
            gdn_ssm_pools=gdn_ssm_pools,
            gdn_state_slots=gdn_state_slots,
            gdn_bnd_x={lid: history[state_idx] for lid, history in self._bnd.items()},
            gdn_bnd_valid=self._bnd_valid[state_idx],
        )
        return out.masked_fill(~should_draft[:, None], -1)
