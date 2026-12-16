# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tree verification as a mixin of the model state of a Mamba2 hybrid, used
the way `PrefixLMMixin` is: listed before the model state it extends.

Nothing here depends on what proposed the tree, but a tree layer of the target
is taken to be either a Mamba2 layer or attention over a paged key/value
cache.
"""

from typing import Any

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.spec_decode.tree_utils.commit import (
    KeyValueCommit,
    MambaCommit,
)
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import (
    TreeState,
    TreeVerifyLayer,
)
from vllm.v1.worker.utils import AttentionGroup, get_uniform_decode_token_count

logger = init_logger(__name__)


class TreeVerifyMixin(DefaultModelState):
    """Model-state mixin that verifies draft trees with the runner's tree
    inputs (`SpecTreeInputs`) and its tree sampler (`TreeRejectionSampler`).
    It carries the parents that the runner verifies a step along
    (`InputBatch.spec_tree_parents`) to the tree layers of a target with
    Mamba2 layers and attention over a paged key/value cache without
    positional encoding, and the path that the runner accepted
    (`InputBatch.spec_tree_path`) to the commit. Place it before the model
    state of the target.

    It overrides six hooks of that model state, and each calls the base.
    `custom_sampler` turns the fused top-k / top-p samplers of the runner's
    sampler off, so that the target draws every token with its keyed noise.
    `initialize_kv_cache` binds the commit after the base bound its own
    state. `preprocess_state` makes the speculator's parents the chain for
    the drafts of a step that is no tree step, before the runner reads them.
    `prepare_attn` records the step (`record_tree_step`) with the metadata
    the base built. `compute_sample_logits` keeps the logits of a tree step
    for the proposer. `postprocess_state` commits the accepted path
    (`commit_tree_step`) before the base, which reads the state slot of the
    accepted position.

    The FULL CUDA graph of one request with N rows, one per tree node, holds
    the tree kernels and a replay runs no Python of the layers: `tree.active`
    is computed with the runner's own rule for that graph.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.bind_tree_layers()

    def get_tree_conv_history(self) -> int:
        """One less than the kernel size of the causal conv of the target's
        Mamba2 layers; 0 for a target without such layers."""
        return 0

    def bind_tree_layers(self) -> None:
        """Bind a new tree state to the tree layers of the model; raises
        `ValueError` unless every layer with a cache is one.

        A tree has `num_speculative_tokens + 1` nodes and the conv history of
        `get_tree_conv_history`.
        """
        vllm_config = self.vllm_config
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.tree = TreeState(
            vllm_config.scheduler_config.max_num_seqs,
            self.device,
            num_nodes=speculative_config.num_speculative_tokens + 1,
            conv_history=self.get_tree_conv_history(),
        )

        # The name under which a layer's cache and metadata are looked up.
        self._tree_layers = vllm_config.compilation_config.static_forward_context
        layer_names = {id(layer): name for name, layer in self._tree_layers.items()}
        key_value_layers: list[str] = []
        mamba_layers: list[str] = []
        stock_layers: list[str] = []
        for module in self.model.modules():
            is_attention = isinstance(module, Attention)
            layer = module.impl if is_attention else module
            if isinstance(layer, TreeVerifyLayer):
                layer.bind_tree(self.tree)
                # A tree layer that is no attention layer is a Mamba2 mixer.
                names = key_value_layers if is_attention else mamba_layers
                names.append(layer_names[id(module)])
            elif isinstance(module, AttentionLayerBase):
                stock_layers.append(type(layer).__name__)
        if stock_layers or not (key_value_layers or mamba_layers):
            raise ValueError(
                "tree verification requires a target model whose layers with a "
                f"cache all verify draft trees ({type(self.model).__name__} has "
                f"{len(key_value_layers) + len(mamba_layers)} tree layers and "
                f"these others: {sorted(set(stock_layers))})"
            )
        self._tree_layer_names = frozenset(key_value_layers + mamba_layers)
        # In the order of the commit: key/value rows, then Mamba2 states.
        commits = (
            (KeyValueCommit(self.tree), key_value_layers),
            (MambaCommit(self.tree), mamba_layers),
        )
        self._tree_commits = [(commit, names) for commit, names in commits if names]
        # Metadata and slot mappings of the tree step whose commit is pending.
        self._tree_attn_metadata: dict[str, Any] = {}
        self._tree_slot_mappings: torch.Tensor | None = None
        # The batch of the tree step in flight, until its commit.
        self._tree_batch: InputBatch | None = None
        # The parents table of the speculator, once it is bound.
        self._tree_parents: torch.Tensor | None = None

    def bind_tree_parents(self, parents: torch.Tensor) -> None:
        """Take the parents table of the speculator
        (`BaseSpeculator.spec_tree_parents`), along which the runner verifies
        the drafts of every step."""
        self._tree_parents = parents

    def is_tree_step(self, input_batch: InputBatch) -> bool:
        """Whether the rows of the step are a draft tree: the uniform decode
        of one request with N rows, the pending token and N - 1 draft tokens,
        none of them a prefill row.

        A function of the batch alone, asked again by every hook:
        `prepare_attn` also runs for dummy and capture batches, which
        `preprocess_state` does not precede.
        """
        num_nodes = self.tree.num_nodes
        return (
            input_batch.num_reqs == 1
            and not input_batch.has_prefill
            and input_batch.num_draft_tokens == num_nodes - 1
            and get_uniform_decode_token_count(
                input_batch.num_reqs,
                input_batch.num_tokens,
                int(input_batch.num_scheduled_tokens.max()),
                input_batch.decode_graph_eligible,
            )
            == num_nodes
        )

    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        """Turn the fused top-k / top-p samplers of the runner's sampler off
        (`use_flashinfer`, `use_xpu_sampler`) and return what the base
        returns: the stock model states keep the runner's samplers.

        The target then draws every token with the noise it keys by the seed
        of the request and the position, never with a fused sampler, whose
        draw a proposer cannot predict.
        """
        if sampler.use_flashinfer or sampler.use_xpu_sampler:
            logger.info(
                "Tree verification turns the fused top-k / top-p sampler off: "
                "the target draws every token with its keyed noise."
            )
        sampler.use_flashinfer = False
        sampler.use_xpu_sampler = False
        return super().custom_sampler(sampler)

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        """Bind the commit to the caches that were just allocated.

        Raises `ValueError` unless decode steps, and no others, run as FULL
        CUDA graphs: the graph mode is resolved after the speculator checked
        the rest of the serving shape.
        """
        super().initialize_kv_cache(kv_cache_config, block_tables)
        cudagraph_mode = self.vllm_config.compilation_config.cudagraph_mode
        if (
            cudagraph_mode.decode_mode() != CUDAGraphMode.FULL
            or cudagraph_mode.mixed_mode() == CUDAGraphMode.FULL
        ):
            raise ValueError(
                "tree verification requires cudagraph_mode FULL_AND_PIECEWISE or "
                f"FULL_DECODE_ONLY, got {cudagraph_mode.name}: tree steps are "
                "validated with FULL decode graphs only"
            )
        for commit, layer_names in self._tree_commits:
            kv_caches = [self._tree_layers[name].kv_cache for name in layer_names]
            commit.bind_kv_caches(kv_cache_config, layer_names, kv_caches)

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        super().preprocess_state(
            input_batch, block_tables, kv_cache_config, num_computed_tokens
        )
        # The runner reads the speculator's parents after this hook. The
        # drafts of a step that is no tree step are verified as a chain, by
        # the runner and by the layers alike.
        if (
            self._tree_parents is not None
            and input_batch.num_draft_tokens > 0
            and not self.is_tree_step(input_batch)
        ):
            self._tree_parents.copy_(self.tree.chain)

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
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        self.record_tree_step(input_batch, attn_metadata, slot_mappings)
        return attn_metadata

    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = super().compute_sample_logits(hidden_states)
        if self._tree_batch is not None:
            # Not a copy: the runner still masks tokens in place, and the
            # proposer takes the logits as they were sampled from.
            self.tree.logits = logits
        return logits

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        # The base reads the state slot of the accepted position, so the
        # accepted path is first moved to where a chain verify leaves it.
        self.commit_tree_step(num_sampled)
        super().postprocess_state(
            idx_mapping,
            # The model state behind the mixin takes the int too.
            num_sampled,  # type: ignore[arg-type]
            num_computed_tokens,
        )

    def record_tree_step(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: torch.Tensor,
    ) -> None:
        """Decide whether the tree kernels verify this step and build the
        tables of its tree. `slot_mappings` is the tensor `prepare_attn` got,
        `[num_kv_cache_groups, num_tokens]`.

        The tree kernels verify one request whose N rows run as a uniform
        decode and whose tree layers got metadata, along the parents that the
        runner verifies the step along: a draft tree on a tree step
        (`is_tree_step`), whose batch is kept for the commit, and the chain
        without one (a prompt tail padded with placeholder drafts, capture
        and other dummy batches).
        """
        tree = self.tree
        tree.logits = None
        uniform_token_count = get_uniform_decode_token_count(
            input_batch.num_reqs,
            input_batch.num_tokens,
            int(input_batch.num_scheduled_tokens.max()),
            input_batch.decode_graph_eligible,
        )
        tree.active = (
            uniform_token_count == tree.num_nodes
            and input_batch.num_reqs == 1
            # Memory profiling runs the Mamba layers without metadata.
            and attn_metadata.keys() >= self._tree_layer_names
        )
        is_tree_step = self.is_tree_step(input_batch)
        # The runner would verify a tree that the layers do not follow.
        assert tree.active or not is_tree_step
        self._tree_batch = input_batch if tree.active and is_tree_step else None
        if not tree.active:
            return
        self._tree_attn_metadata = attn_metadata
        self._tree_slot_mappings = slot_mappings
        parents = input_batch.spec_tree_parents
        if parents is None:
            tree.set_chain()
        else:
            num_reqs = input_batch.num_reqs
            tree.parent[:num_reqs].copy_(parents[:num_reqs])
        tree.prepare_step(input_batch.seq_lens)

    def commit_tree_step(self, num_sampled: torch.Tensor | int) -> None:
        """Move the accepted path of the tree step in flight into chain order,
        if the runner verified one, and leave what the proposer reads of it
        in the tree state: the path, the number of accepted drafts, the node
        tokens and the logits (`tree.logits`, None after any other step).
        `num_sampled` is the argument of `postprocess_state`."""
        tree = self.tree
        batch, self._tree_batch = self._tree_batch, None
        if (
            batch is None
            # A pipeline rank that does not sample passes 0.
            or isinstance(num_sampled, int)
            # The plain sampler ran.
            or batch.spec_tree_path is None
        ):
            tree.logits = None
            return
        # A tree step has one request. The path is a view of a buffer that the
        # sampler reuses, and its entries from `num_sampled` on are no path.
        tree.accepted_path[:1].copy_(batch.spec_tree_path[:1])
        # At least the root is sampled: a tree step has no prefill row.
        tree.num_accepted_drafts[:1].copy_(num_sampled[:1] - 1)
        # The int32 tokens of the verify rows, as int64.
        tree.node_tokens[0].copy_(batch.input_ids[batch.logits_indices])
        slot_mappings = self._tree_slot_mappings
        assert slot_mappings is not None
        for commit, _ in self._tree_commits:
            commit.commit(self._tree_attn_metadata, slot_mappings)
        self._tree_attn_metadata = {}
        self._tree_slot_mappings = None
