# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-runner state for Qwen4Exp PLE inputs."""

import os
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.spec_decode.tree import active_tree
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup

from .ngram_embedding import (
    Qwen4ExpNGramEmbedding,
    Qwen4ExpPLEHostStagedEmbedding,
    stage_host_rows,
)
from .ple_tree import attach_tree_block_tables

logger = init_logger(__name__)


class Qwen4ExpModelState(MambaHybridModelState):
    """Add rollback-safe PLE n-gram context to the model inputs."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self._record_gdn = os.environ.get("Q38_TREE_GDN_RECORD") == "1"
        self._commit_gdn_on_side_stream = (
            os.environ.get("Q38_TREE_GDN_RECORD_SIDE") == "1"
        )
        self._gdn_commit_pending = None
        config = self.model_config.hf_text_config
        self.uses_ngram_embedding = bool(config.ple_layer_ids)
        if not self.uses_ngram_embedding:
            self.ngram_context_len = 0
            self.ngram_eos_token_id = 0
            return

        self.ngram_context_len = int(config.ngram_size) - 1
        if self.ngram_context_len <= 0:
            raise ValueError("N-gram embedding requires context length >= 1.")
        self.ngram_eos_token_id = int(config.eos_token_id)
        # PLE runs inside captured regions, so these buffers keep a fixed shape
        # and address as the active request count changes between replays.
        self.ngram_context = torch.full(
            (self.max_num_reqs, self.ngram_context_len),
            self.ngram_eos_token_id,
            dtype=torch.int32,
            device=self.device,
        )
        self.ngram_context_offsets = torch.arange(
            -self.ngram_context_len,
            0,
            dtype=torch.int64,
            device=self.device,
        )
        self.ple_query_start_loc = torch.zeros(
            self.max_num_reqs + 1,
            dtype=torch.int32,
            device=self.device,
        )
        self.host_staged_modules = [
            (module, module.ngram_embedding)
            for module in model.modules()
            if isinstance(module, Qwen4ExpNGramEmbedding)
            and isinstance(module.ngram_embedding, Qwen4ExpPLEHostStagedEmbedding)
        ]

        spec = vllm_config.speculative_config
        if (
            self.host_staged_modules
            and spec is not None
            and spec.speculative_token_tree
        ):
            raise ValueError(
                "Qwen4Exp tree verification requires GPU-resident PLE embeddings."
            )

    def wait_for_tree_commit(self) -> None:
        if self._gdn_commit_pending is not None:
            torch.cuda.current_stream().wait_event(self._gdn_commit_pending)
            self._gdn_commit_pending = None

    def commit_tree_path(
        self, input_batch, num_sampled, attn_metadata, tree, path
    ) -> None:
        """q38 round 19: after a tree verify, move the target QSA layers' cache rows of
        accepted nodes that are not at their canonical position (node != depth) there
        (main K/V, indexer raw-key ring row, closing node's compressed key); a no-op
        when the accepted path is a prefix of the top-1 chain. Must run before the next
        target forward.
        """
        from vllm.models.qwen4_exp.nvidia.ops.qsa_tree import (
            _layer_tensors,
            qsa_tree_compact,
        )

        if getattr(self, "_qsa_layers", None) is None:
            self._qsa_layers = [
                m
                for m in self.model.modules()
                if type(m).__name__ == "Qwen4ExpQSAAttention"
            ]
            found = len(_layer_tensors(self._qsa_layers, attn_metadata)[0][0])
            names = [getattr(m, "layer_name", "?") for m in self._qsa_layers[:2]]
            keys = (
                [k for k in attn_metadata if "attn" in k][:3]
                if isinstance(attn_metadata, dict)
                else []
            )
            logger.info(
                "q38 tree: QSA compaction over %d of %d QSA layers (layer names %s, "
                "metadata keys %s)",
                found,
                len(self._qsa_layers),
                names,
                keys,
            )
            if found == 0:
                raise RuntimeError(
                    "q38 tree: no target QSA layer matched the verify metadata; cache "
                    "compaction "
                    "would be skipped silently"
                )
        n = input_batch.num_reqs
        d = tree.max_depth
        a = (num_sampled[:n] - 1).clamp(min=0)
        acc = (
            torch.where(
                torch.arange(d, device=self.device)[None, :] < a[:, None],
                path[:n, 1:],
                -1,
            )
            .to(torch.int32)
            .contiguous()
        )
        qsa_tree_compact(self._qsa_layers, attn_metadata, tree, acc)
        if self._record_gdn:
            self._commit_gdn(num_sampled, attn_metadata, path)

    def _commit_gdn(self, num_sampled, attn_metadata, path) -> None:
        """q38 round 19 lever 4 (Q38_TREE_GDN_RECORD=1): the target GDN layers recorded
        (u, k, decay) per tree node instead of storing every node's state; fold each
        tree request's accepted path into its source state, stored in the last accepted
        node's column (where the next step starts). The GDN layers form several KV-cache
        groups with their own state slots and metadata: one commit launch per group.
        Must run before the next target forward.
        """
        from vllm.q38_gdn_mtp import gdn_tree_commit

        if isinstance(attn_metadata, Sequence) and not isinstance(
            attn_metadata, Mapping
        ):
            attn_metadata = attn_metadata[0]
        layers = getattr(self, "_q38_rec_layers", None)
        if layers is None:
            # the target's GDN layers that recorded (their buffers exist after the first
            # verify)
            layers = self._q38_rec_layers = [
                m
                for m in self.model.modules()
                if getattr(m, "_q38_rec", None) is not None
            ]
        groups = {}
        for m in layers:
            md = attn_metadata.get(m.prefix)
            if (
                md is None
                or not md.num_spec_decodes
                or md.spec_state_indices_tensor is None
            ):
                continue
            groups.setdefault(id(md), (md, []))[1].append(m)
        if not self._commit_gdn_on_side_stream:
            for md, ms in groups.values():
                n = md.num_spec_decodes
                gdn_tree_commit(
                    [m.kv_cache[1] for m in ms],
                    [m._q38_rec for m in ms],
                    md.spec_query_start_loc[: n + 1],
                    md.spec_state_indices_tensor[:n],
                    md.num_accepted_tokens[:n],
                    path,
                    num_sampled,
                    n,
                )
            return
        # side stream: the drafter never touches GDN state; the inputs are packed first
        # because the next step's input preparation rewrites the metadata buffers
        # (tree_path is rewritten only by the next sampling)
        bufs = getattr(self, "_gdn_commit_bufs", None)
        if bufs is None:
            bufs = self._gdn_commit_bufs = dict(
                stream=torch.cuda.Stream(self.device),
                event=torch.cuda.Event(),
                groups=[],
                ns=torch.zeros(
                    self.max_num_reqs, dtype=torch.int32, device=self.device
                ),
            )
        i32 = dict(dtype=torch.int32, device=self.device)
        while len(bufs["groups"]) < len(groups):
            v = next(iter(groups.values()))[0].spec_state_indices_tensor.shape[1]
            bufs["groups"].append(
                dict(
                    qsl=torch.zeros(self.max_num_reqs + 1, **i32),
                    idx=torch.zeros(self.max_num_reqs, v, **i32),
                    acc=torch.zeros(self.max_num_reqs, **i32),
                )
            )
        work = []
        for b, (md, ms) in zip(bufs["groups"], groups.values()):
            n = md.num_spec_decodes
            b["qsl"][: n + 1].copy_(md.spec_query_start_loc[: n + 1])
            b["idx"][:n].copy_(md.spec_state_indices_tensor[:n])
            b["acc"][:n].copy_(md.num_accepted_tokens[:n])
            work.append((b, ms, n))
        n_all = max((n for _, _, n in work), default=0)
        bufs["ns"][:n_all].copy_(num_sampled[:n_all])
        side = bufs["stream"]
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for b, ms, n in work:
                gdn_tree_commit(
                    [m.kv_cache[1] for m in ms],
                    [m._q38_rec for m in ms],
                    b["qsl"][: n + 1],
                    b["idx"][:n],
                    b["acc"][:n],
                    path,
                    bufs["ns"],
                    n,
                )
            bufs["event"].record(side)
        self._gdn_commit_pending = bufs["event"]

    def _prepare_ngram_context(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        context = self.ngram_context
        context.fill_(self.ngram_eos_token_id)
        if num_reqs == 0:
            return context

        request_indices = input_batch.idx_mapping[:num_reqs].long()
        context_end = req_states.num_computed_tokens.gpu[request_indices].long()
        token_indices = context_end.unsqueeze(1) + self.ngram_context_offsets
        valid_tokens = token_indices >= 0
        token_indices.clamp_min_(0)
        context_tokens = req_states.all_token_ids.gpu[
            request_indices.unsqueeze(1), token_indices
        ]
        context[:num_reqs].copy_(
            torch.where(
                valid_tokens,
                context_tokens,
                context_tokens.new_full((), self.ngram_eos_token_id),
            )
        )
        return context

    def prepare_inputs(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if not self.uses_ngram_embedding:
            return model_inputs

        num_reqs_padded = input_batch.num_reqs_after_padding
        query_start_loc = self.ple_query_start_loc
        query_start_loc[: num_reqs_padded + 1].copy_(input_batch.query_start_loc)
        # Represent unused capacity as trailing zero-length requests.
        query_start_loc[num_reqs_padded + 1 :].copy_(input_batch.query_start_loc[-1])
        ngram_context = self._prepare_ngram_context(input_batch, req_states)
        if self.host_staged_modules:
            stage_host_rows(
                self.host_staged_modules,
                input_batch.input_ids,
                query_start_loc,
                ngram_context,
            )
        model_inputs.update(
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
        )
        return model_inputs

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
        spec_tree = active_tree()
        if (
            spec_tree is not None
            and self.uses_ngram_embedding
            and not self.cache_config.enable_prefix_caching
            and not self.cache_config.use_replayssm
        ):
            # Tree speculative decoding keeps one PLE state slot per draft node
            # (ple_tree.py); the PLE metadata builder only keeps column 0.
            attach_tree_block_tables(attn_metadata, attn_groups, block_tables)
            if not getattr(spec_tree, "is_dynamic", False):
                # Build the static tree's device tables before any CUDA graph
                # capture (a dynamic tree's topology is the runner's
                # batch_topology() buffers).
                spec_tree.tensors(self.device)
        return attn_metadata

    def prepare_dummy_inputs(
        self,
        num_reqs: int,
        num_tokens: int,
    ) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if not self.uses_ngram_embedding:
            return model_inputs

        query_start_loc = self.ple_query_start_loc
        query_start_loc[0] = 0
        tokens_per_req, num_extra_tokens = divmod(num_tokens, num_reqs)
        query_lens = torch.full(
            (num_reqs,),
            tokens_per_req,
            dtype=query_start_loc.dtype,
            device=query_start_loc.device,
        )
        if num_extra_tokens > 0:
            query_lens[-num_extra_tokens:] += 1
        torch.cumsum(query_lens, dim=0, out=query_start_loc[1 : num_reqs + 1])
        query_start_loc[num_reqs + 1 :].fill_(num_tokens)

        ngram_context = self.ngram_context
        ngram_context.fill_(self.ngram_eos_token_id)
        model_inputs.update(
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
        )
        return model_inputs


__all__ = ["Qwen4ExpModelState"]
