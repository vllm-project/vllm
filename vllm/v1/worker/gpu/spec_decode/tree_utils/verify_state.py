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
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.spec_decode.tree_utils.acceptor import TreeAcceptor
from vllm.v1.worker.gpu.spec_decode.tree_utils.commit import (
    KeyValueCommit,
    MambaCommit,
)
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import (
    TreeState,
    TreeVerifyLayer,
)
from vllm.v1.worker.utils import AttentionGroup, get_uniform_decode_token_count


class TreeVerifyMixin(DefaultModelState):
    """Model-state mixin that verifies draft trees: it carries the tree of a
    verify step to the tree layers of a target with Mamba2 layers and
    attention over a paged key/value cache without positional encoding, to
    the acceptor and to the commit. Place it before the model state of the
    target.

    It overrides four hooks of that model state. `custom_sampler` replaces
    the base's result: the tree acceptor takes the place of the rejection
    sampler. The other three call the base: `initialize_kv_cache` binds the
    commit after the base bound its own state, `prepare_attn` records the
    step (`record_tree_step`) with the metadata the base built, and
    `postprocess_state` commits the accepted path (`commit_tree_step`) before
    the base, which reads the state slot of the accepted position.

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
        # Whether the Mamba2 layers run FlashInfer ReplaySSM.
        self._replay = False

    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        """Replace the rejection sampler by the tree acceptor; `sampler` stays
        in use."""
        speculative_config = self.vllm_config.speculative_config
        assert speculative_config is not None
        acceptor = TreeAcceptor(sampler, speculative_config, self.device, self.tree)
        return sampler, acceptor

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
            layers = [self._tree_layers[name] for name in layer_names]
            kv_caches = [layer.kv_cache for layer in layers]
            if isinstance(commit, MambaCommit):
                # With ReplaySSM the commit moves the conv columns only.
                self._replay = layers[0].use_replayssm
                commit.bind_kv_caches(
                    kv_cache_config, layer_names, kv_caches, self._replay
                )
            else:
                commit.bind_kv_caches(kv_cache_config, layer_names, kv_caches)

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

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        # The base reads the state slot of the accepted position, so the
        # accepted path is first moved to where a chain verify leaves it.
        self.commit_tree_step()
        super().postprocess_state(idx_mapping, num_sampled, num_computed_tokens)

    def record_tree_step(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: torch.Tensor,
    ) -> None:
        """Decide whether this step is a tree step and build the tables of
        its tree. `slot_mappings` is the tensor `prepare_attn` got,
        `[num_kv_cache_groups, num_tokens]`.

        A tree step is one request whose N rows run as a uniform decode and
        whose tree layers got metadata. Without a draft tree (a prompt tail
        padded with placeholder drafts, capture and other dummy batches) it
        is verified as the chain.
        """
        tree = self.tree
        tree.commit_pending = False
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
        if not tree.active:
            return
        self._tree_attn_metadata = attn_metadata
        self._tree_slot_mappings = slot_mappings
        if input_batch.has_prefill or input_batch.num_draft_tokens == 0:
            tree.set_chain()
        tree.prepare_step(input_batch.seq_lens)

    def commit_tree_step(self) -> None:
        """Move the accepted path of the last tree step into chain order, if
        the acceptor accepted a path of a tree in this step."""
        tree = self.tree
        if self._replay:
            # The ring rows that the state update of the next tree step puts
            # into chain order: those of the path of a committed tree step.
            if tree.commit_pending:
                torch.add(tree.num_accepted_drafts, 1, out=tree.ring_path_len)
            else:
                tree.ring_path_len.zero_()
        if not tree.commit_pending:
            return
        # The acceptor sets `commit_pending` in a tree step only, which
        # `record_tree_step` recorded.
        slot_mappings = self._tree_slot_mappings
        assert slot_mappings is not None
        for commit, _ in self._tree_commits:
            commit.commit(self._tree_attn_metadata, slot_mappings)
        tree.commit_pending = False
        self._tree_attn_metadata = {}
        self._tree_slot_mappings = None
