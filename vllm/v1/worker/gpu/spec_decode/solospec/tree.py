# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SoloSpec with a LiteTree tree head: the drafts of a step form a draft tree.

The adapter folder ships the head: its weights in `tree_head/model.safetensors`
and its config in the `litetree_*` keys of `solospec_config.json`
(`litetree_enabled` turns it on). The head is the draft head of SoloSpec. It
reads the hidden states and logits of the draft rows and arranges the pending
token and the `K` drafts as a tree of `1 + K` nodes: the drafts go to
`draft_tokens` in node order, and the parent of each node goes to the
`TreeState` that the target's model state verifies (`tree_utils/`). The target
verifies the tree in one forward pass and accepts a path by sample-and-match.
The head's Markov tables are rebuilt when a request finishes its prefill and
updated after every verified tree (`litetree/head.py`).

The draft pass runs the target's own layers, which here also verify trees.
They take their tree path while `TreeState.active` holds the last verify
step's value, so the draft pass clears it: a draft block is no tree. After a
tree step, the carry reads the first-child chain below the node where
acceptance stopped (`SoloSpecCarry.tree_block_rows`).
"""

from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.spec_decode.litetree.head import TreeHead
from vllm.v1.worker.gpu.spec_decode.litetree.speculator import check_requirements
from vllm.v1.worker.gpu.spec_decode.solospec.config import (
    SETTINGS_FILE,
    SoloSpecTreeSpeculatorConfig,
)
from vllm.v1.worker.gpu.spec_decode.solospec.speculator import SoloSpecSpeculator
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import TreeState
from vllm.v1.worker.utils import AttentionGroup

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.states import RequestState

# Tokens per call of the target's embedding when the head's tables are built.
_EMBEDDING_CHUNK = 16384


class SoloSpecTreeSpeculator(SoloSpecSpeculator):
    """SoloSpec whose tree head arranges the drafts of the one request as a
    draft tree (see the module docstring)."""

    def __init__(
        self, vllm_config: VllmConfig, device: torch.device, req_states: "RequestState"
    ):
        """Checks the server's shape for tree steps, then puts the tree head in
        the draft-head slot."""
        # Before any weights load.
        try:
            check_requirements(vllm_config)
        except ValueError as error:
            config = vllm_config.speculative_config.speculator_config  # type: ignore[union-attr]
            assert isinstance(config, SoloSpecTreeSpeculatorConfig)
            raise ValueError(
                f"SoloSpec drafts trees because {SETTINGS_FILE} in "
                f"{config.adapter_dir} sets litetree_enabled. {error}"
            ) from error
        super().__init__(vllm_config, device)
        self.req_states = req_states
        self.head: TreeHead | None = None
        self.tree: TreeState | None = None
        # The parent of each node: the target's tree once set_attn binds it.
        self._parent = torch.zeros(
            self.num_query_per_req, dtype=torch.int32, device=device
        )
        self.draft_head_slot.fill(self._draft_tree)

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        """Builds the draft pass, then loads the adapter folder's tree head.
        The head's token tables take each token's embedding from the target's
        embedding entry point, so a quantized embedding works too."""
        # The head network belongs to the target's model folder.
        from vllm.models.nemotron_h.nvidia.tree_head import TreeHeadNetwork

        model = super().load_draft_model(target_model, target_attn_layer_names)
        config = self.vllm_config.speculative_config.speculator_config  # type: ignore[union-attr]
        assert isinstance(config, SoloSpecTreeSpeculatorConfig)
        vocab_size = self.vllm_config.model_config.get_vocab_size()
        embedding = torch.empty(
            vocab_size, self.hidden_size, dtype=torch.bfloat16, device=self.device
        )
        with torch.no_grad():
            for start in range(0, vocab_size, _EMBEDDING_CHUNK):
                ids = torch.arange(
                    start, min(start + _EMBEDDING_CHUNK, vocab_size), device=self.device
                )
                embedding[start : start + ids.numel()] = self.embed_tokens(ids)
        # At load: before memory profiling and before any graph capture.
        network = TreeHeadNetwork.from_checkpoint(
            self.adapter_dir,
            None,
            config.tree_head_config,
            embedding,
            self.hidden_size,
            self.device,
        )
        self.head = TreeHead(network, self.device)
        return model

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
        kernel_block_sizes: list[int],
    ) -> None:
        """Binds the tree of the target's model state: the head writes the
        parents of its trees into it, and it reports every verified tree."""
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes,
        )
        tree_verify = getattr(model_state, "tree_verify", None)
        if tree_verify is None:
            raise ValueError(
                "SoloSpec with a tree head requires a target model whose model "
                f"state verifies draft trees ({type(model_state).__name__} has no "
                "tree_verify)."
            )
        self.tree = tree = tree_verify.tree
        self._parent = tree.parent[0]
        tree.on_accept = self._on_accept

    def shutdown(self) -> None:
        """Disconnects the tree, which the target's layers keep, from the
        speculator."""
        if self.tree is not None:
            self.tree.on_accept = None
        self.tree = self.head = None
        super().shutdown()

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        """The draft pass with the target's tree layers off: a draft block is
        no tree. The CUDA graph captures this function."""
        tree = self.tree
        active = tree is not None and tree.active
        if tree is not None:
            tree.active = False
        try:
            super()._generate_draft(
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                cudagraph_runtime_mode,
            )
        finally:
            if tree is not None:
                tree.active = active

    def _draft_tree(self, hidden_rows: torch.Tensor, num_reqs: int) -> None:
        """The draft head: builds the next tree of the one request from its
        draft rows. The node tokens go to `draft_tokens`, the parents to the
        target's tree."""
        assert self.head is not None
        num_drafts = self.num_speculative_steps
        rows = hidden_rows[:num_drafts]
        self.head.draft(
            rows,
            self.compute_draft_logits(rows, 0),
            self.input_buffers.input_ids[:1],
            self.seeds,
            self.temperature,
            # The head keys the sampler's noise at each draft by the position
            # before it, `sample_pos - 1`, as the chain does.
            self.sample_pos[:num_drafts],
            self.sample_idx_mapping[:num_drafts],
            self.use_fp64_gumbel,
            self._parent,
            self.draft_tokens[0],
        )

    def _on_accept(
        self, logits: torch.Tensor, node_tokens: torch.Tensor, sampled: torch.Tensor
    ) -> None:
        """Folds a verified tree into the head's Markov tables: the target's
        `logits` of the nodes, the node tokens and the sampled tokens."""
        tree = self.tree
        assert tree is not None and self.head is not None
        self.head.update(
            logits,
            node_tokens,
            tree.accepted_path[0],
            tree.num_accepted_drafts,
            sampled,
        )

    def _carry_block_rows(
        self, input_batch: InputBatch, num_reqs: int, num_rejected: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """After a tree step, the carry of the first-child chain below the node
        where acceptance stopped; after any other step, the chain's carry."""
        tree = self.tree
        # A step with prefill rows is verified as a chain.
        if tree is None or not tree.active or input_batch.has_prefill:
            return super()._carry_block_rows(input_batch, num_reqs, num_rejected)
        assert self.carry is not None
        return self.carry.tree_block_rows(
            input_batch.cu_num_logits[: num_reqs + 1],
            tree.parent[:num_reqs],
            tree.accepted_path[:num_reqs],
            tree.num_accepted_drafts[:num_reqs],
        )

    def _start_request(self, input_batch: InputBatch) -> None:
        """Rebuilds the head's Markov tables from the prompt and the first
        sampled token of the request."""
        assert self.head is not None
        req_idx = int(input_batch.idx_mapping_np[0])
        prefill_len = int(input_batch.prefill_len_np[0])
        tokens = torch.empty(prefill_len + 1, dtype=torch.int64, device=self.device)
        tokens[:prefill_len].copy_(
            self.req_states.all_token_ids.gpu[req_idx, :prefill_len]
        )
        tokens[prefill_len:].copy_(self.req_states.last_sampled_tokens[req_idx])
        self.head.start_request(tokens)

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
        """Proposes the next draft tree, after the Markov tables of a request
        that ends its prefill in this step are rebuilt."""
        # A request starts decoding with the draft of its final prefill chunk;
        # one that needs no drafts (num_speculative_tokens 0) gets no tables.
        if (
            not dummy_run
            and num_speculative_tokens != 0
            and input_batch.is_prefilling_np[0]
            and input_batch.num_computed_prefill_tokens_np[0]
            + input_batch.num_scheduled_tokens[0]
            >= input_batch.prefill_len_np[0]
        ):
            self._start_request(input_batch)
        return super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state=dp_sync_state,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens,
        )
