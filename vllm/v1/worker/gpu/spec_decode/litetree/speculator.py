# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LiteTree speculator: a LiLiCorr drafter that proposes a draft tree."""

from dataclasses import replace
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.logits_processor.loader import LOGITSPROCS_GROUP
from vllm.v1.worker.gpu.spec_decode.lilicorr.speculator import LiLiCorrSpeculator
from vllm.v1.worker.gpu.spec_decode.litetree.head import TreeHead
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import TreeState
from vllm.v1.worker.gpu.spec_decode.tree_utils.verify_state import TreeVerifyMixin
from vllm.v1.worker.utils import AttentionGroup

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.states import RequestState


def check_requirements(vllm_config: VllmConfig) -> None:
    """Raise `ValueError` unless the server has the shape tree steps are
    validated in. The tree layers check what their kernels need."""
    model_config = vllm_config.model_config
    compilation_config = vllm_config.compilation_config
    parallel_config = vllm_config.parallel_config
    requirements = {
        # The tree buffers and the head's Markov tables are those of one request.
        "--max-num-seqs 1": vllm_config.scheduler_config.max_num_seqs == 1,
        # PIECEWISE graphs must leave the attention and Mamba ops as Python
        # calls, which read `TreeState.active`.
        "the attention ops among compilation_config.splitting_ops": (
            not compilation_config.splitting_ops
            or compilation_config.splitting_ops_contain_attention()
        ),
        # A logits processor sees the rows of a step as a chain.
        "no custom logits processors (--logits-processors, installed plugins)": (
            not model_config.logits_processors
            and not entry_points(group=LOGITSPROCS_GROUP)
        ),
        # Tree steps return no sampling masks.
        "no sampling-mask output (return_sampling_mask)": (
            not model_config.return_sampling_mask
        ),
        # The capture of an auxiliary output (routed experts, hidden states)
        # takes the accepted rows to be the first rows.
        "no auxiliary outputs (--enable-return-routed-experts, --aux-output-config)": (
            not vllm_config.aux_output_config.enabled
        ),
        # A connector that stores rows before the commit gets them in node
        # order; not validated.
        "no KV connector (kv_transfer_config)": (
            vllm_config.kv_transfer_config is None
        ),
        "tensor, pipeline, data and context parallel sizes of 1": (
            parallel_config.tensor_parallel_size
            == parallel_config.pipeline_parallel_size
            == parallel_config.data_parallel_size
            == parallel_config.decode_context_parallel_size
            == parallel_config.prefill_context_parallel_size
            == 1
        ),
    }
    if unmet := [name for name, met in requirements.items() if not met]:
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        raise ValueError(
            f"LiteTree requires {'; '.join(unmet)}. The draft model "
            f"{speculative_config.draft_model_config.model!r} turns LiteTree on: "
            "its dflash_config sets 'litetree_enabled'."
        )


class LiteTreeSpeculator(LiLiCorrSpeculator):
    """LiLiCorr drafter whose candidates are arranged into a draft tree.

    A `LiLiCorrSpeculator` because the drafter, its inputs and its loading
    are LiLiCorr's; only the proposal differs. The tree head arranges the
    pending token and the `num_speculative_tokens` draft tokens as a tree:
    the draft tokens are the nodes from 1 on in node order, and the parents
    go to `spec_tree_parents`, along which the runner verifies the tree. The
    accepted path is committed in `commit_spec_tree`, by the model state of
    the target. The head's Markov tables are rebuilt when a request finishes
    its prefill and updated after every verified tree.
    """

    _speculator_name = "LiteTree"

    def __init__(
        self, vllm_config: VllmConfig, device: torch.device, req_states: "RequestState"
    ):
        """Check the server's shape, then build the drafter's and the tree's buffers."""
        # Before any weights load.
        check_requirements(vllm_config)
        super().__init__(vllm_config, device)
        self.req_states = req_states
        # LiLiCorr stages the rejected counts for its anchor; the tree head
        # reads no anchor, so the per-step copy is dropped.
        self._num_rejected = None
        self.tree: TreeState | None = None
        # The root and one node per draft token.
        num_nodes = self.num_speculative_steps + 1
        # Verify rows that hold the accepted path; the chain at rest.
        self._chain_rows = torch.arange(num_nodes, dtype=torch.int32, device=device)
        self._accepted_rows = self._chain_rows.clone()
        # Parent of every verify row, per request-state slot: the chain until
        # a tree is proposed. The runner takes the table once the draft model
        # is loaded and verifies along it, so it is written in place only.
        self.spec_tree_parents = (self._chain_rows - 1).repeat(self.max_num_reqs, 1)
        # The row of the one request: the tree head writes the parents of the
        # proposed tree into it inside the drafter's CUDA graph.
        self._parent = self.spec_tree_parents[0]
        # A tree was verified in this step and `propose` has not run yet.
        self._tree_verified = False
        # Chain positions of the target's rows, for the drafter's inputs after
        # a verified tree, and the offsets of the verify rows from the root.
        self._chain_positions = torch.zeros(
            self.max_num_tokens, dtype=torch.int64, device=device
        )
        self._row_offsets = torch.arange(num_nodes, dtype=torch.int64, device=device)

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        """Load the LiLiCorr drafter, then the tree head that its checkpoint ships."""
        # The head network belongs to the target's model folder.
        from vllm.models.nemotron_h.nvidia.tree_head import (
            TreeHeadConfig,
            TreeHeadNetwork,
        )

        model = super().load_draft_model(target_model, target_attn_layer_names)
        embedding = self.target_embeddings
        if model.lm_head.num_embeddings != embedding.num_embeddings:
            raise ValueError(
                "LiteTree requires a draft LM head over the target vocabulary, got "
                f"{model.lm_head.num_embeddings} and {embedding.num_embeddings} tokens"
            )
        # The tree head ships with the drafter: the draft model's
        # `dflash_config` declares its hyper-parameters, and its weights are
        # a file of the draft checkpoint.
        head_config = TreeHeadConfig.from_draft_config(
            self.draft_model_config.hf_config.dflash_config
        )
        # At load: before memory profiling and before any graph capture.
        # Packed weights store blocks, not the rows used by the tree head.
        weight = getattr(embedding, "weight", None)
        if weight is not None and weight.dtype == torch.bfloat16:
            rows = weight[: embedding.num_embeddings]
        else:
            rows = embedding(torch.arange(embedding.num_embeddings, device=self.device))
        network = TreeHeadNetwork.from_checkpoint(
            self.draft_model_config.model,
            self.draft_model_config.revision,
            head_config,
            rows,
            self.hidden_size,
            self.device,
        )
        if network.num_drafts != self.num_speculative_steps:
            raise ValueError(
                f"LiteTree requires num_speculative_tokens={network.num_drafts}, "
                "the draft rows of the head network (one per tree depth), got "
                f"{self.num_speculative_steps}"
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
        """Bind the `TreeState` of the target's model state, which holds what
        a verified tree leaves for the head, and hand that model state the
        parents table."""
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes,
        )
        if not isinstance(model_state, TreeVerifyMixin):
            raise ValueError(
                "LiteTree requires a target model whose model state verifies "
                f"draft trees ({type(model_state).__name__} is no TreeVerifyMixin)"
            )
        self.tree = model_state.tree
        assert self.spec_tree_parents is not None
        model_state.bind_tree_parents(self.spec_tree_parents)

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        """Run the drafter and build the next draft tree from its mask-slot rows."""
        last_hidden_states = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        # One request: its mask slots are the first sample rows.
        hidden_states = last_hidden_states[
            self.sample_indices[: self.num_speculative_steps]
        ]
        logits = self.model.candidate_logits_processor(
            self.model.lm_head, self.to_head_dtype(hidden_states)
        )
        self.head.draft(
            hidden_states,
            logits,
            self.input_buffers.input_ids[:1],
            self.seeds,
            self.temperature,
            self.sample_pos,
            self.sample_idx_mapping,
            self.use_fp64_gumbel,
            self._parent,
            self.draft_tokens[0],
        )

    def prepare_context_anchor(
        self,
        num_reqs: int,
        query_start_loc: torch.Tensor,
        num_rejected: torch.Tensor | None,
    ) -> None:
        """Bring the hidden rows of the accepted path to the front; no anchor is set."""
        # A point inside the drafter's CUDA graph between the store of
        # the verify rows' hidden states and the write of their context K/V.
        self._gather_accepted_rows()

    def _precompute_context_kv(
        self, start: int, end: int, dummy_run: bool = False
    ) -> None:
        """Write the context K/V of the hidden rows from `start` to `end`, the
        rows of the accepted path first."""
        if start == 0:
            # A propose without drafts writes the context K/V of its rows and
            # calls no `prepare_context_anchor`. After that hook the accepted
            # rows are the chain again, and this moves nothing.
            self._gather_accepted_rows()
        super()._precompute_context_kv(start, end, dummy_run)

    def _gather_accepted_rows(self) -> None:
        """Move the hidden rows of the accepted path to the front, where the
        context K/V write expects the accepted rows; once per verified tree."""
        rows = self.hidden_states[: self.num_speculative_steps + 1]
        rows.copy_(rows.index_select(0, self._accepted_rows))
        self._accepted_rows.copy_(self._chain_rows)

    def commit_spec_tree(
        self, input_batch: InputBatch, num_sampled: torch.Tensor
    ) -> None:
        """Commit the accepted path of the tree that this step verified, if
        any, through the target's model state: it moves the caches of the
        path into chain order and leaves in the tree state what
        `prepare_propose` reads."""
        model_state = self.model_state
        # `set_attn` refused any other model state.
        assert isinstance(model_state, TreeVerifyMixin)
        # The model state kept `input_batch` when it recorded a tree step and
        # reads the accepted path from it. It keeps no batch of any other
        # step, whose path is a chain or None, and then commits nothing.
        tree_batch = model_state._tree_batch
        # A path left in another batch than the kept one would not be seen.
        assert tree_batch is None or tree_batch is input_batch
        model_state.commit_tree_step(num_sampled)

    def prepare_propose(
        self,
        input_batch: InputBatch,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        sampler: "Sampler",
    ) -> None:
        """Take the tree that this step verified, if any, from the model
        state: update the head's Markov tables and note the rows of the
        accepted path."""
        super().prepare_propose(input_batch, num_sampled, num_rejected, sampler)
        tree = self.tree
        assert tree is not None
        # The model state leaves the target's logits of the N nodes when it
        # has committed the accepted path of a tree.
        logits, tree.logits = tree.logits, None
        self._tree_verified = logits is not None
        if logits is None:
            return
        # The token that the target sampled after the last accepted node.
        req_idx = int(input_batch.idx_mapping_np[0])
        bonus = self.req_states.last_sampled_tokens[req_idx]
        accepted_path = tree.accepted_path[0]
        self.head.update(
            logits, tree.node_tokens, accepted_path, tree.num_accepted_drafts, bonus
        )
        self._accepted_rows.copy_(accepted_path)

    def _start_request(self, input_batch: InputBatch) -> None:
        """Rebuild the head's Markov tables from the prompt and the first
        sampled token of the request."""
        req_states = self.req_states
        req_idx = int(input_batch.idx_mapping_np[0])
        prefill_len = int(input_batch.prefill_len_np[0])
        tokens = torch.empty(prefill_len + 1, dtype=torch.int64, device=self.device)
        tokens[:prefill_len].copy_(req_states.all_token_ids.gpu[req_idx, :prefill_len])
        tokens[prefill_len:].copy_(req_states.last_sampled_tokens[req_idx])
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
        """Propose the next draft tree, after the Markov tables of a request
        that ends its prefill in this step are rebuilt. After a verified tree
        the drafter gets the target's rows at their chain positions."""
        # A request starts decoding with the draft of its final prefill chunk:
        # its Markov tables are rebuilt right before that draft.
        if (
            not dummy_run
            and input_batch.is_prefilling_np[0]
            and input_batch.num_computed_prefill_tokens_np[0]
            + input_batch.num_scheduled_tokens[0]
            >= input_batch.prefill_len_np[0]
        ):
            self._start_request(input_batch)
        if self._tree_verified and not dummy_run:
            self._tree_verified = False
            # The runner moved the verify rows to their depth positions for
            # the target. The drafter's context is the accepted path in chain
            # order, row k at the root's position + k: it gets a copy of the
            # batch with those positions, and the runner's batch is kept.
            positions = self._chain_positions[: input_batch.positions.shape[0]]
            positions.copy_(input_batch.positions)
            num_nodes = self._row_offsets.shape[0]
            positions[:num_nodes] = positions[0] + self._row_offsets
            input_batch = replace(input_batch, positions=positions)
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
