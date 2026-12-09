# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tree verification as an add-on of the model state of a Mamba2 hybrid,
hosted the way `MambaHybridModelState` hosts `RecoverSSMState`.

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
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.tree_utils.acceptor import TreeAcceptor
from vllm.v1.worker.gpu.spec_decode.tree_utils.commit import (
    KeyValueCommit,
    MambaCommit,
)
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import (
    TreeState,
    TreeVerifyLayer,
)
from vllm.v1.worker.utils import get_uniform_decode_token_count


class TreeVerifyState:
    """Carries the tree of a verify step to the tree layers of a target with
    Mamba2 layers and attention over a paged key/value cache without
    positional encoding, to the acceptor and to the commit.

    The hosting model state forwards `custom_sampler`, `initialize_kv_cache`
    (after its own), `prepare_attn` to `record_step` (with the metadata it
    built and the slot mappings it got) and `postprocess_state` to
    `commit_step` (before its own, which reads the state slot of the accepted
    position).

    The FULL CUDA graph of one request with N rows, one per tree node, holds
    the tree kernels and a replay runs no Python of the layers: `tree.active`
    is computed with the runner's own rule for that graph.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        device: torch.device,
        conv_history: int = 0,
    ) -> None:
        """Bind a new tree state to the tree layers of `model`; raises
        `ValueError` unless every layer with a cache is one.

        A tree has `num_speculative_tokens + 1` nodes. `conv_history` is the
        kernel size of the causal conv of the target's Mamba2 layers - 1, and
        0 for a target without such layers.
        """
        self.vllm_config = vllm_config
        self.device = device
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        self.tree = TreeState(
            vllm_config.scheduler_config.max_num_seqs,
            device,
            num_nodes=speculative_config.num_speculative_tokens + 1,
            conv_history=conv_history,
        )

        # The name under which a layer's cache and metadata are looked up.
        self._layers = vllm_config.compilation_config.static_forward_context
        layer_names = {id(layer): name for name, layer in self._layers.items()}
        key_value_layers: list[str] = []
        mamba_layers: list[str] = []
        stock_layers: list[str] = []
        for module in model.modules():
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
                f"cache all verify draft trees ({type(model).__name__} has "
                f"{len(key_value_layers) + len(mamba_layers)} tree layers and "
                f"these others: {sorted(set(stock_layers))})"
            )
        self._layer_names = frozenset(key_value_layers + mamba_layers)
        # In the order of the commit: key/value rows, then Mamba2 states.
        commits = (
            (KeyValueCommit(self.tree), key_value_layers),
            (MambaCommit(self.tree), mamba_layers),
        )
        self._commits = [(commit, names) for commit, names in commits if names]
        # Metadata and slot mappings of the tree step whose commit is pending.
        self._attn_metadata: dict[str, Any] = {}
        self._slot_mappings: torch.Tensor | None = None

    def custom_sampler(self, sampler: Sampler) -> tuple[Sampler, TreeAcceptor]:
        """Replace the rejection sampler by the tree acceptor; `sampler` stays
        in use."""
        speculative_config = self.vllm_config.speculative_config
        assert speculative_config is not None
        acceptor = TreeAcceptor(sampler, speculative_config, self.device, self.tree)
        return sampler, acceptor

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        """Bind the commit to the caches that were just allocated.

        Raises `ValueError` unless decode steps, and no others, run as FULL
        CUDA graphs: the graph mode is resolved after the speculator checked
        the rest of the serving shape.
        """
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
        for commit, layer_names in self._commits:
            kv_caches = [self._layers[name].kv_cache for name in layer_names]
            commit.bind_kv_caches(kv_cache_config, layer_names, kv_caches)

    def record_step(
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
            and attn_metadata.keys() >= self._layer_names
        )
        if not tree.active:
            return
        self._attn_metadata = attn_metadata
        self._slot_mappings = slot_mappings
        if input_batch.has_prefill or input_batch.num_draft_tokens == 0:
            tree.set_chain()
        tree.prepare_step(input_batch.seq_lens)

    def commit_step(self) -> None:
        """Move the accepted path of the last tree step into chain order, if
        the acceptor accepted a path of a tree in this step."""
        tree = self.tree
        if not tree.commit_pending:
            return
        # The acceptor sets `commit_pending` in a tree step only, which
        # `record_step` recorded.
        slot_mappings = self._slot_mappings
        assert slot_mappings is not None
        for commit, _ in self._commits:
            commit.commit(self._attn_metadata, slot_mappings)
        tree.commit_pending = False
        self._attn_metadata = {}
        self._slot_mappings = None
