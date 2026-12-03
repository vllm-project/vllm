# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TreeFlash speculator: a LiLiCorr drafter that proposes a draft tree. The
tree-head setup below is shared with the SoloSpec drafter."""

from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from vllm.config import SpeculativeConfig, VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.speculative import HEADLESS_TREE_HEAD
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.sample.logits_processor.loader import LOGITSPROCS_GROUP
from vllm.v1.worker.gpu.spec_decode.lilicorr.speculator import LiLiCorrSpeculator
from vllm.v1.worker.gpu.spec_decode.treeflash.head import TreeHead
from vllm.v1.worker.gpu.spec_decode.treeflash.headless import HeadlessTreeHead
from vllm.v1.worker.gpu.spec_decode.treeflash.tree import OnAccept, TreeState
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
        raise ValueError(f"tree_head requires {'; '.join(unmet)}")


def load_tree_head(
    speculative_config: SpeculativeConfig,
    embedding: VocabParallelEmbedding,
    hidden_size: int,
    device: torch.device,
) -> TreeHead:
    """The head of `speculative_config.tree_head` for the target's token
    `embedding`, `hidden_size`-wide drafter rows and `num_speculative_tokens`
    draft rows per step. Call it at load: before memory profiling and before
    any graph capture."""
    checkpoint = speculative_config.tree_head
    assert checkpoint is not None
    if checkpoint == HEADLESS_TREE_HEAD:
        return HeadlessTreeHead(
            embedding.num_embeddings,
            speculative_config.num_speculative_tokens,
            device,
        )
    # The head network belongs to the target's model folder.
    from vllm.models.nemotron_h.nvidia.tree_head import TreeHeadNetwork

    network = TreeHeadNetwork.from_checkpoint(
        checkpoint,
        embedding.weight[: embedding.num_embeddings],
        hidden_size,
        device,
        speculative_config.num_speculative_tokens,
        speculative_config.tree_hedge_weight,
    )
    return TreeHead(network, device)


def bind_tree(model_state: ModelState, on_accept: OnAccept) -> TreeState:
    """The tree that the target's model state verifies, into whose `parent`
    the drafter writes its trees; `on_accept` gets every verified tree."""
    tree_verify = getattr(model_state, "tree_verify", None)
    if tree_verify is None:
        raise ValueError(
            "tree_head requires a target model whose model state verifies "
            f"draft trees ({type(model_state).__name__} has no tree_verify)"
        )
    tree = tree_verify.tree
    tree.on_accept = on_accept
    return tree


def maybe_start_request(
    head: TreeHead, req_states: "RequestState", input_batch: InputBatch
) -> None:
    """A request starts decoding with the draft of its final prefill chunk:
    rebuild the head's Markov tables right before that draft, from the
    request's prompt and first sampled token."""
    if not (
        input_batch.is_prefilling_np[0]
        and input_batch.num_computed_prefill_tokens_np[0]
        + input_batch.num_scheduled_tokens[0]
        >= input_batch.prefill_len_np[0]
    ):
        return
    req_idx = int(input_batch.idx_mapping_np[0])
    prefill_len = int(input_batch.prefill_len_np[0])
    last_sampled = req_states.last_sampled_tokens[req_idx]
    tokens = torch.empty(prefill_len + 1, dtype=torch.int64, device=last_sampled.device)
    tokens[:prefill_len].copy_(req_states.all_token_ids.gpu[req_idx, :prefill_len])
    tokens[prefill_len:].copy_(last_sampled)
    head.start_request(tokens)


class TreeFlashSpeculator(LiLiCorrSpeculator):
    """LiLiCorr drafter whose candidates are arranged into a draft tree.

    A `LiLiCorrSpeculator` because the drafter, its inputs and its loading
    are LiLiCorr's; only the proposal differs. The tree head arranges the
    pending token and K = `num_speculative_tokens` draft tokens as a tree: the
    draft tokens are the nodes 1..K in node order, and the parents go to the
    `TreeState` of the target's model state. The head's Markov tables are
    rebuilt when a request finishes its prefill and updated after every
    verified tree.
    """

    _speculator_name = "TreeFlash"

    def __init__(
        self, vllm_config: VllmConfig, device: torch.device, req_states: "RequestState"
    ):
        # Before any weights load.
        check_requirements(vllm_config)
        super().__init__(vllm_config, device)
        self.req_states = req_states
        # LiLiCorr stages the rejected counts for its anchor; the tree head
        # reads no anchor, so the per-step copy is dropped.
        self._num_rejected = None
        self.tree: TreeState | None = None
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
        model = super().load_draft_model(target_model, target_attn_layer_names)
        embedding = self.target_embeddings
        if model.lm_head.num_embeddings != embedding.num_embeddings:
            raise ValueError(
                "tree_head requires a draft LM head over the target vocabulary, got "
                f"{model.lm_head.num_embeddings} and {embedding.num_embeddings} tokens"
            )
        self.head = load_tree_head(
            self.speculative_config, embedding, self.hidden_size, self.device
        )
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
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes,
        )
        self.tree = tree = bind_tree(model_state, self.on_accept)
        self._parent = tree.parent[0]

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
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
        # The one point inside the drafter's CUDA graph between the store of
        # the verify rows' hidden states and the write of their context K/V.
        self._gather_accepted_rows()

    def _gather_accepted_rows(self) -> None:
        """Move the hidden rows of the accepted path to the front, where the
        context K/V write expects the accepted rows; once per verified tree."""
        rows = self.hidden_states[: len(self._chain_rows)]
        rows.copy_(rows.index_select(0, self._accepted_rows))
        self._accepted_rows.copy_(self._chain_rows)

    def on_accept(
        self, logits: torch.Tensor, node_tokens: torch.Tensor, sampled: torch.Tensor
    ) -> None:
        """Take a verified tree from the acceptor: the target's `logits` of
        the N nodes, the node tokens and the sampled tokens, int64 [1, N]."""
        tree = self.tree
        assert tree is not None
        path = tree.path[0]
        self.head.update(logits, node_tokens, path, tree.count, sampled)
        self._accepted_rows.copy_(path)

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
        if not dummy_run:
            maybe_start_request(self.head, self.req_states, input_batch)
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
