# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LiteTree speculator: a LiLiCorr drafter that proposes a draft tree."""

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
from vllm.v1.worker.gpu.spec_decode.litetree.head import (
    TreeHead,
    build_tree,
    correlator_tree_scores,
)
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import TreeState
from vllm.v1.worker.gpu.spec_decode.tree_utils.verify_state import TreeVerifyMixin
from vllm.v1.worker.utils import AttentionGroup

if TYPE_CHECKING:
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
        # Routed-expert capture takes the accepted rows to be the first rows.
        "no routed-expert output (--enable-return-routed-experts)": (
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
    go to the `TreeState` of the target's model state. The head's Markov
    tables are rebuilt when a request finishes its prefill and updated after
    every verified tree. With `litetree_scorer: "correlator"` the drafter's
    own correlator scores the tree in place of a tree head.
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
        # "network": a trained tree head scores the candidates; "correlator":
        # the LiLiCorr correlator's transition scores do, with no tree head.
        dflash_config = self.draft_model_config.hf_config.dflash_config
        self.scorer: str = dflash_config.get("litetree_scorer", "network")
        self.head: TreeHead | None = None
        if self.scorer == "network":
            # LiLiCorr stages the rejected counts for its anchor; the tree
            # head reads no anchor, so the per-step copy is dropped.
            self._num_rejected = None
        self.tree: TreeState | None = None
        # The root and one node per draft token.
        num_nodes = self.num_speculative_steps + 1
        # Parent of every node of the proposed tree: the row of the shared
        # tree once the model state hands it over.
        self._parent = torch.zeros(num_nodes, dtype=torch.int32, device=device)
        # Verify rows that hold the accepted path; the chain at rest.
        self._chain_rows = torch.arange(num_nodes, dtype=torch.int32, device=device)
        self._accepted_rows = self._chain_rows.clone()

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        """Load the LiLiCorr drafter, then the tree head that its checkpoint
        ships unless the correlator scores the tree."""
        model = super().load_draft_model(target_model, target_attn_layer_names)
        if self.scorer == "correlator":
            return model
        # The head network belongs to the target's model folder.
        from vllm.models.nemotron_h.nvidia.tree_head import (
            TreeHeadConfig,
            TreeHeadNetwork,
        )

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
        network = TreeHeadNetwork.from_checkpoint(
            self.draft_model_config.model,
            self.draft_model_config.revision,
            head_config,
            embedding.weight[: embedding.num_embeddings],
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
        """Bind the `TreeState` of the target's model state: the parents of a
        proposed tree are written into it, and it reports every verified tree."""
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
        self.tree = tree = model_state.tree
        self._parent = tree.parent[0]
        tree.on_accept = self.on_accept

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
        if self.head is None:
            # The correlator's candidates and transition logits of one request.
            ids, transitions = self._prepare_candidates(last_hidden_states, 1)
            build_tree(
                correlator_tree_scores(transitions[0]),
                ids[0],
                self._parent,
                self.draft_tokens[0],
            )
            return
        # One request: its mask slots are the first sample rows.
        hidden_states = last_hidden_states[
            self.sample_indices[: self.num_speculative_steps]
        ]
        logits = self.model.candidate_logits_processor(
            self.model.lm_head, hidden_states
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
        """Bring the hidden rows of the accepted path to the front; the
        correlator then takes the last of them as its anchor."""
        # A point inside the drafter's CUDA graph between the store of
        # the verify rows' hidden states and the write of their context K/V.
        self._gather_accepted_rows()
        if self.scorer == "correlator":
            super().prepare_context_anchor(num_reqs, query_start_loc, num_rejected)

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

    def on_accept(
        self, logits: torch.Tensor, node_tokens: torch.Tensor, sampled: torch.Tensor
    ) -> None:
        """Take a verified tree from the acceptor: the target's `logits` of
        the N nodes, the node tokens and the sampled tokens, int64 [1, N]."""
        tree = self.tree
        assert tree is not None
        accepted_path = tree.accepted_path[0]
        if self.head is not None:
            self.head.update(
                logits, node_tokens, accepted_path, tree.num_accepted_drafts, sampled
            )
        self._accepted_rows.copy_(accepted_path)

    def _start_request(self, input_batch: InputBatch) -> None:
        """Rebuild the head's Markov tables from the prompt and the first
        sampled token of the request."""
        assert self.head is not None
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
        that ends its prefill in this step are rebuilt."""
        # A request starts decoding with the draft of its final prefill chunk:
        # its Markov tables are rebuilt right before that draft.
        if (
            self.head is not None
            and not dummy_run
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
