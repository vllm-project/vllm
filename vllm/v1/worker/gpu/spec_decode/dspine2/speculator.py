# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.worker.gpu.spec_decode.dspine2.config import (
    DSpine2SpeculatorConfig,
    parse_dspine2_config,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

_K_SEL = 2048
_W_LOC = 512
_COMPRESS_RATIO = 4
_N_SPARSE = _K_SEL - _W_LOC
_QSA_COLS = 512
_GDN_LAYERS = (34, 38)
_AUX_INDICES = (0, 1, 2, 3, 5)
_GDN_AUX_INDICES = (4, 6)


def _full_vocab_weight(
    module: nn.Module | None,
    weight: torch.Tensor,
    *,
    vocab_size: int,
    device: torch.device,
    tp_size: int,
    tp_group: Any,
) -> torch.Tensor:
    """Reconstruct the logical BF16 vocabulary matrix across TP ranks."""
    if weight.dtype != torch.bfloat16:
        raise NotImplementedError(
            "DSpine2 first version requires a BF16 target vocabulary matrix, "
            f"got {weight.dtype}."
        )
    local = weight.detach().to(device=device, dtype=torch.bfloat16).contiguous()
    if tp_size == 1 or local.shape[0] >= vocab_size:
        return local[:vocab_size].contiguous()
    part_rows = local.shape[0]
    gathered = tp_group.all_gather(local, dim=0).view(
        tp_size, part_rows, local.shape[1]
    )
    if (
        module is not None
        and hasattr(module, "_get_indices")
        and hasattr(module, "num_embeddings_padded")
    ):
        full = torch.zeros(
            (vocab_size, local.shape[1]), device=device, dtype=torch.bfloat16
        )
        num_emb_pad = int(module.num_embeddings_padded)
        org_pad = int(getattr(module, "org_vocab_size_padded", num_emb_pad))
        num_emb = int(getattr(module, "num_embeddings", vocab_size))
        org_vocab = int(getattr(module, "org_vocab_size", vocab_size))
        org_pad_per_rank = org_pad // tp_size
        for rank in range(tp_size):
            si = module._get_indices(
                num_emb_pad, org_pad, num_emb, org_vocab, rank, tp_size
            )
            start = int(si.org_vocab_start_index)
            end = min(int(si.org_vocab_end_index), vocab_size)
            if end > start:
                full[start:end].copy_(gathered[rank, : end - start])
            add_start = int(si.added_vocab_start_index)
            add_end = min(int(si.added_vocab_end_index), vocab_size)
            if add_end > add_start:
                offset = org_pad_per_rank + (
                    add_start - int(si.added_vocab_start_index)
                )
                full[add_start:add_end].copy_(
                    gathered[rank, offset : offset + (add_end - add_start)]
                )
        return full
    return gathered.reshape(-1, local.shape[1])[:vocab_size].contiguous()


class DSpine2Speculator(DraftModelSpeculator):
    """Eager BF16/greedy DSpine2 speculator with read-only target state readers."""

    _speculator_name = "DSpine2"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        assert self.speculative_config is not None
        if not isinstance(
            self.speculative_config.speculator_config, DSpine2SpeculatorConfig
        ):
            raise TypeError("DSpine2Speculator requires DSpine2SpeculatorConfig.")
        self.cfg = parse_dspine2_config(self.draft_model_config.hf_config)
        self.num_query_per_req = 1
        self.supports_mm_inputs = False
        self._qsa_layer_ids = tuple(self.cfg["qsa_target_layers"])
        self._gdn_layer_ids = _GDN_LAYERS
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

        hidden = int(self.cfg["hidden_size"])
        # One extra slot is reserved for invalid rows so scatter updates can
        # never race with a real request in slot 0.
        max_reqs = self.max_num_reqs + 1
        self._h_prev = torch.zeros(
            (max_reqs, hidden), dtype=torch.bfloat16, device=device
        )
        self._aux_prev = torch.zeros(
            (max_reqs, 5, hidden), dtype=torch.bfloat16, device=device
        )
        self._bnd = {
            lid: torch.zeros((max_reqs, 3, hidden), dtype=torch.bfloat16, device=device)
            for lid in _GDN_LAYERS
        }
        self._bnd_valid = torch.zeros((max_reqs, 3), dtype=torch.bool, device=device)

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        del new_req_data
        self._h_prev[req_index].zero_()
        self._aux_prev[req_index].zero_()
        for lid in _GDN_LAYERS:
            self._bnd[lid][req_index].zero_()
        self._bnd_valid[req_index].zero_()

    def reset_state(self) -> None:
        self._h_prev.zero_()
        self._aux_prev.zero_()
        self._bnd_valid.zero_()
        for lid in _GDN_LAYERS:
            self._bnd[lid].zero_()

    def shutdown(self) -> None:
        for hook in self._qsa_hooks:
            hook.remove()
        self._qsa_hooks.clear()
        super().shutdown()

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        del target_attn_layer_names
        for hook in self._qsa_hooks:
            hook.remove()
        self._qsa_hooks.clear()
        draft_model = get_model(
            vllm_config=self.vllm_config,
            model_config=self.draft_model_config,
            load_config=get_draft_load_config(self.vllm_config),
        )
        target_language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else getattr(target_model, "language_model", target_model)
        )
        decoder = getattr(target_language_model, "model", target_language_model)
        layers = getattr(decoder, "layers", None)
        if layers is None:
            raise ValueError("Qwen4 DSpine2 target does not expose decoder layers.")
        for lid in self._qsa_layer_ids:
            if lid >= len(layers):
                raise ValueError(f"Qwen4 target has no QSA layer {lid}.")
            attn = getattr(layers[lid], "self_attn", None)
            if attn is None:
                raise ValueError(f"Qwen4 target layer {lid} has no QSA attention.")
            self._qsa_layers[lid] = attn
            self._register_qsa_hook(lid, attn)
        for lid in self._gdn_layer_ids:
            if lid >= len(layers):
                raise ValueError(f"Qwen4 target has no GDN layer {lid}.")
            gdn = getattr(layers[lid], "linear_attn", None)
            if gdn is None:
                raise ValueError(f"Qwen4 target layer {lid} has no GDN attention.")
            self._gdn_layers[lid] = gdn

        aux_layers = tuple(getattr(decoder, "aux_hidden_state_layers", ()))
        if aux_layers != tuple(self.cfg["aux_layers"]):
            raise ValueError(
                "Qwen4 DSpine2 aux capture layers do not match the checkpoint: "
                f"expected {self.cfg['aux_layers']}, got {aux_layers}."
            )
        if getattr(decoder, "_aux_hidden_state_source", None) != "hc_mix":
            raise ValueError(
                "Qwen4 DSpine2 requires the target's native hc_mix aux capture."
            )

        embed_module = getattr(
            getattr(target_language_model, "model", None), "embed_tokens", None
        )
        if embed_module is None:
            embed_module = getattr(target_language_model, "embed_tokens", None)
        head_module = getattr(target_language_model, "lm_head", None)
        if embed_module is None or head_module is None:
            raise ValueError("Qwen4 target must expose embed_tokens and lm_head.")

        tp_group = get_tp_group()
        tp_size = tp_group.world_size
        tp_rank = tp_group.rank_in_group
        embed_weight = _full_vocab_weight(
            embed_module,
            embed_module.weight,
            vocab_size=int(self.cfg["vocab_size"]),
            device=self.device,
            tp_size=tp_size,
            tp_group=tp_group,
        )
        head_weight = _full_vocab_weight(
            head_module,
            head_module.weight,
            vocab_size=int(self.cfg["vocab_size"]),
            device=self.device,
            tp_size=tp_size,
            tp_group=tp_group,
        )
        draft_model.bind_target_vocab_and_pack(
            embed_weight,
            head_weight,
            device=self.device,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        return draft_model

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
        self.draft_attn_layer_names = set()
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
        raw_valid = (
            groups[..., None].expand(-1, -1, _COMPRESS_RATIO).reshape(batch, _K_SEL)
            >= 0
        )
        valid = raw_valid & (cand >= 0) & (cand < tail_start[:, None])
        rank = valid.cumsum(dim=1) - 1
        keep = valid & (rank < _N_SPARSE)
        keys = torch.where(keep, rank, _N_SPARSE + k_arange[None])
        _, order = keys.sort(dim=1)
        compact = torch.where(keep, cand, -1).gather(1, order)
        n_sp = valid.sum(dim=1).clamp_max(_N_SPARSE)
        sparse = torch.where(
            torch.arange(_N_SPARSE, device=device)[None] < n_sp[:, None],
            compact[:, :_N_SPARSE],
            -1,
        )
        long_out = torch.full((batch, _K_SEL), -1, dtype=torch.int64, device=device)
        long_out[:, :_N_SPARSE] = sparse
        tail = tail_start[:, None] + torch.arange(_W_LOC, device=device)[None]
        dest = n_sp[:, None] + torch.arange(_W_LOC, device=device)[None]
        long_out.scatter_(1, dest, tail)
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
            pos = positions.long().clamp_min(0)
            block_idx = pos // block_size
            block_ids = table.gather(1, block_idx.clamp_max(table.shape[1] - 1)).long()
            valid = (positions >= 0) & (block_idx < table.shape[1]) & (block_ids > 0)
            valid &= (
                torch.arange(pos.shape[1], device=pos.device)[None] < counts[:, None]
            )
            physical = block_ids * block_size + pos % block_size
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
        local_kv_heads = getattr(
            self.model,
            "local_kv_heads",
            int(self.cfg["qsa_num_kv_heads"]) // get_tp_group().world_size,
        )
        shape = (
            num_reqs,
            _K_SEL,
            max(1, local_kv_heads),
            256,
        )

        def _reader(lid: int, positions: torch.Tensor, counts: torch.Tensor):
            del lid, positions, counts
            return (
                torch.zeros(shape, dtype=torch.bfloat16, device=self.device),
                torch.zeros(shape, dtype=torch.bfloat16, device=self.device),
            )

        return _reader

    def _run_draft(
        self,
        *,
        num_reqs: int,
        anc_tok: torch.Tensor,
        anc_pos: torch.Tensor,
        valid_prev: torch.Tensor,
        h_prev: torch.Tensor,
        aux_prev: torch.Tensor,
        qsa_positions: dict[int, torch.Tensor],
        qsa_counts: dict[int, torch.Tensor],
        qsa_kv_reader: Any,
        gdn_ssm_pools: dict[int, torch.Tensor],
        gdn_state_slots: dict[int, torch.Tensor],
        gdn_bnd_x: dict[int, torch.Tensor],
        gdn_bnd_valid: torch.Tensor,
    ) -> torch.Tensor:
        del num_reqs
        tokens, _ = self.model.forward_draft_step(
            anc_tok=anc_tok,
            anc_pos=anc_pos,
            valid_prev=valid_prev,
            h_prev=h_prev,
            aux_prev=aux_prev,
            qsa_sel_positions=qsa_positions,
            qsa_sel_counts=qsa_counts,
            qsa_kv_reader=qsa_kv_reader,
            gdn_ssm_pools=gdn_ssm_pools,
            gdn_state_slots=gdn_state_slots,
            gdn_bnd_x=gdn_bnd_x,
            gdn_bnd_valid=gdn_bnd_valid,
        )
        return tokens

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
        if num_speculative_tokens is not None and num_speculative_tokens != 7:
            raise ValueError(
                f"Qwen4 DSpine2 requires 7 proposals, got {num_speculative_tokens}."
            )
        if num_reqs == 0:
            return torch.empty(
                (0, self.num_speculative_steps),
                dtype=torch.int64,
                device=self.device,
            )

        hidden = int(self.cfg["hidden_size"])
        if dummy_run or is_profile or skip_attn_for_dummy_run:
            c = max(1, num_reqs)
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
            out = self._run_draft(
                num_reqs=c,
                anc_tok=torch.zeros(c, dtype=torch.int64, device=self.device),
                anc_pos=torch.ones(c, dtype=torch.int64, device=self.device),
                valid_prev=torch.zeros(c, dtype=torch.bool, device=self.device),
                h_prev=zeros_h,
                aux_prev=torch.zeros(
                    (c, 5, hidden), dtype=torch.bfloat16, device=self.device
                ),
                qsa_positions=qsa_pos,
                qsa_counts=qsa_cnt,
                qsa_kv_reader=self._dummy_qsa_kv_reader(c),
                gdn_ssm_pools={},
                gdn_state_slots={
                    lid: torch.zeros(c, dtype=torch.int32, device=self.device)
                    for lid in self._gdn_layer_ids
                },
                gdn_bnd_x={lid: zeros_bnd for lid in self._gdn_layer_ids},
                gdn_bnd_valid=torch.zeros((c, 3), dtype=torch.bool, device=self.device),
            )
            return out

        if aux_hidden_states is None or len(aux_hidden_states) != 7:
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
        safe_idx = idx.clamp_min(0)
        state_idx = torch.where(
            idx >= 0,
            idx,
            torch.full_like(idx, self.max_num_reqs),
        )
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
        sampled_row = num_sampled[:num_reqs] > 0
        should_draft = commit_row & sampled_row

        aux5 = torch.stack(
            [aux_hidden_states[i][last_rows] for i in _AUX_INDICES], dim=1
        )
        gdn_x = {
            34: aux_hidden_states[_GDN_AUX_INDICES[0]],
            38: aux_hidden_states[_GDN_AUX_INDICES[1]],
        }

        # Commit the last accepted row's target features.
        old_h = self._h_prev[state_idx]
        new_h = torch.where(commit_row[:, None], last_hidden_states[last_rows], old_h)
        self._h_prev[state_idx] = new_h
        old_aux = self._aux_prev[state_idx]
        new_aux = torch.where(commit_row[:, None, None], aux5, old_aux)
        self._aux_prev[state_idx] = new_aux

        old_valid = self._bnd_valid[state_idx]
        for lid in _GDN_LAYERS:
            old_bnd = self._bnd[lid][state_idx]
            x = gdn_x[lid]
            rev_vals: list[torch.Tensor] = []
            rev_valid: list[torch.Tensor] = []
            for k in (0, 1, 2):
                from_new = k < c_rows
                new_row = (last_rows - k).clamp(0, x.shape[0] - 1)
                new_val = x[new_row]
                old_col = (2 - k + c_rows).clamp(0, 2).long()
                old_val = old_bnd.gather(
                    1, old_col[:, None, None].expand(-1, 1, hidden)
                ).squeeze(1)
                old_bit = old_valid.gather(1, old_col[:, None]).squeeze(1)
                rev_vals.append(torch.where(from_new[:, None], new_val, old_val))
                rev_valid.append(torch.where(from_new, True, old_bit))
            new_bnd = torch.stack(list(reversed(rev_vals)), dim=1)
            new_bvalid = torch.stack(list(reversed(rev_valid)), dim=1)
            self._bnd[lid][state_idx] = torch.where(
                commit_row[:, None, None], new_bnd, old_bnd
            )
        self._bnd_valid[state_idx] = torch.where(
            commit_row[:, None], new_bvalid, old_valid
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

        h_prev_batch = self._h_prev[state_idx]
        aux_prev_batch = self._aux_prev[state_idx]
        bnd_batch = {lid: self._bnd[lid][state_idx] for lid in _GDN_LAYERS}
        bnd_valid_batch = self._bnd_valid[state_idx]
        anc_tok = (
            last_sampled[safe_idx]
            .reshape(num_reqs)
            .long()
            .masked_fill(~should_draft, 0)
        )
        anc_pos = committed_len.long()
        valid_prev = should_draft & (committed_len > 0)

        out = self._run_draft(
            num_reqs=num_reqs,
            anc_tok=anc_tok,
            anc_pos=anc_pos,
            valid_prev=valid_prev,
            h_prev=h_prev_batch,
            aux_prev=aux_prev_batch,
            qsa_positions=qsa_positions,
            qsa_counts=qsa_counts,
            qsa_kv_reader=self._make_qsa_kv_reader(num_reqs),
            gdn_ssm_pools=gdn_ssm_pools,
            gdn_state_slots=gdn_state_slots,
            gdn_bnd_x=bnd_batch,
            gdn_bnd_valid=bnd_valid_batch,
        )
        return out.masked_fill(~should_draft[:, None], -1)
