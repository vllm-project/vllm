# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tree verification on the FlashInfer attention backend."""

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import get_current_vllm_config
from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_attention_window import (
    _TREE_ATTENTION_WINDOW_KERNEL,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.flashinfer import (
    FlashInferBackend,
    FlashInferDecodeKernel,
    FlashInferImpl,
    FlashInferMetadata,
    FlashInferTrtllmAPIDecode,
    _is_xqa_head_dim_supported,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheSpecKind

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import TreeState


class TreeVerifyFlashInferImpl(FlashInferImpl):
    """FlashInfer attention that can verify the rows of a decode step as a tree.

    A tree step verifies `N` rows of one request behind `P` committed tokens;
    row `j` is tree node `j` and must attend to the committed context and to
    the nodes on its own root path only.

    The XQA decode kernel (compute capability 12.x) takes a packed mask of the
    rows of a request: bit `n` of row `j` lets row `j` see row `n`. A tree
    step passes the tree's `ancestors` as that mask, so the stock call reads
    each row's root path. On a chain it is the stock causal mask.

    The trtllm-gen decode kernel (compute capability 10.x) offers a causal
    mask only, so there the attention of a row is taken in two parts:

    1. The stock decode call with the tree's `prefix_lens` (`max(P, N)`) as
       `seq_lens` and an LSE buffer: row `j` sees the positions
       `0 .. P - N + j` and no tree node.
    2. One launch of `TreeAttentionWindowKernel`, which adds the at most
       `2 * N - 1` keys per row that part 1 left out and merges in place.

    With `P < N` the result of part 1 is not used.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tree: TreeState | None = None
        vllm_config = get_current_vllm_config()
        attention_config = vllm_config.attention_config
        # The model builds this backend whatever the server selects for full
        # attention (a sliding window is refused below).
        selected_backend = attention_config.backend_per_kind.get(
            KVCacheSpecKind.FULL_ATTENTION.value, attention_config.backend
        )
        # FlashInfer's decode kernel on 12.x, which takes a row mask.
        self.use_xqa = (
            current_platform.is_device_capability_family(120)
            and self.supports_xqa_or_trtllm_gen_decode
            and _is_xqa_head_dim_supported(self.head_size)
        )
        requirements = {
            "the FlashInfer attention backend (--attention-backend)": (
                selected_backend in (None, AttentionBackendEnum.FLASHINFER)
            ),
            "an fp8 KV cache on every attention layer (--kv-cache-dtype fp8)": (
                self.kv_cache_dtype in ("fp8", "fp8_e4m3")
            ),
            "trtllm-gen decode with fp8 queries (compute capability 10.x) or "
            "XQA decode (compute capability 12.x)": (
                self.supports_quant_query_input or self.use_xqa
            ),
            # The merge reads and writes the output rows as bf16.
            "no fused attention output quantization (pass_config.fuse_attn_quant)": (
                not vllm_config.compilation_config.pass_config.fuse_attn_quant
            ),
            "no sliding window": self.window_left == -1,
            "no attention sinks": self.sinks is None,
            "no decode context parallelism": self.dcp_world_size == 1,
            # A tree step extends the trtllm-gen decode call; CAKE replaces it.
            "the trtllm-gen FlashInfer kernels (not --attention-backend CAKE)": (
                self._paged_backend == "trtllm-gen"
            ),
        }
        if unmet := [name for name, met in requirements.items() if not met]:
            raise ValueError(f"tree verification requires {'; '.join(unmet)}")
        # The rows of a tree step: the root and one per speculative token.
        self.num_nodes = vllm_config.num_speculative_tokens + 1
        if self.use_xqa:
            return
        _TREE_ATTENTION_WINDOW_KERNEL.register_warmup(
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            num_nodes=self.num_nodes,
        )

    def bind_tree(self, tree: "TreeState") -> None:
        """Attach the tree whose `active`, `ancestors` (int32 `[1, N]`) and,
        with trtllm-gen, `prefix_lens` (int32 `[1]`) tree steps read."""
        num_reqs = tree.ancestors.shape[0]
        if tree.num_nodes != self.num_nodes or num_reqs != 1:
            raise ValueError(
                f"tree verification requires a tree of {self.num_nodes} nodes "
                "(num_speculative_tokens + 1) of one request for the attention "
                f"tree kernel, got {tree.num_nodes} nodes of {num_reqs} requests"
            )
        self.tree = tree
        if self.use_xqa:
            # XQA's mask, uint16 `[1, N, 2]`: one little-endian 32-bit word of
            # bits per row (N <= 31). A view keeps the address that a CUDA
            # graph reads.
            self.tree_mask = tree.ancestors.view(torch.uint16).view(
                1, tree.num_nodes, 2
            )
            return
        # Base-2 log-sum-exp of the prefix call, per row and query head.
        self.prefix_lse = torch.zeros(
            (tree.num_nodes, self.num_heads),
            dtype=torch.float32,
            device=tree.ancestors.device,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: torch.Tensor,
        attn_metadata: FlashInferMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        unquantized_query: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tree = self.tree
        if tree is None or not tree.active or attn_metadata is None:
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata,
                output,
                output_scale,
                output_block_scale,
                unquantized_query,
            )

        decode = attn_metadata.decode
        num_rows = self.num_nodes
        kernel = (
            FlashInferDecodeKernel.XQA
            if self.use_xqa
            else FlashInferDecodeKernel.TRTLLM_GEN
        )
        assert (
            isinstance(decode, FlashInferTrtllmAPIDecode) and decode.kernel == kernel
        ), f"A tree step requires the {kernel.value} decode kernel"
        assert (
            decode.q_cu_seq_lens is None
            and attn_metadata.num_decodes == 1
            and attn_metadata.num_decode_tokens == num_rows
            and attn_metadata.num_prefill_tokens == 0
        ), f"A tree step is a uniform decode of {num_rows} rows of one request"
        if self.use_xqa:
            assert decode.mask is not None and decode.mask.shape == (1, num_rows, 2)
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                replace(attn_metadata, decode=replace(decode, mask=self.tree_mask)),
                output,
                output_scale,
                output_block_scale,
                unquantized_query,
            )
        assert (
            query.dtype == torch.float8_e4m3fn
            and output.dtype == torch.bfloat16
            and output_scale is None
        ), "A tree step requires fp8 queries and bf16 output rows"

        # The step's metadata is shared by the layers of its cache group, so
        # the prefix call gets a copy.
        prefix_metadata = replace(
            attn_metadata,
            decode=replace(decode, seq_lens=tree.prefix_lens, lse=self.prefix_lse),
        )
        super().forward(
            layer,
            query,
            key,
            value,
            kv_cache,
            prefix_metadata,
            output,
            output_scale,
            output_block_scale,
            unquantized_query,
        )
        assert self.bmm1_scale is not None and self.bmm2_scale is not None
        _TREE_ATTENTION_WINDOW_KERNEL(
            query=query,
            kv_cache=kv_cache.view(torch.float8_e4m3fn),
            block_tables=decode.block_tables,
            seq_lens=decode.seq_lens,
            ancestors=tree.ancestors,
            prefix_lse=self.prefix_lse,
            output=output,
            bmm1_scale=self.bmm1_scale,
            bmm2_scale=self.bmm2_scale,
        )
        return output


class TreeVerifyFlashInferBackend(FlashInferBackend):
    """FlashInfer backend whose attention layers can verify a draft tree."""

    # The layers read the parents from the bound `TreeState`, which the model
    # state fills from `InputBatch.spec_tree_parents` on every step.
    supports_spec_tree_verify = True

    @staticmethod
    def get_impl_cls() -> type[TreeVerifyFlashInferImpl]:
        return TreeVerifyFlashInferImpl
