# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Window and merge step of tree attention, in CuTe DSL.

A tree step verifies `N` rows of a request behind `P` committed tokens: row `j`
is tree node `j`, and its key and value are in the cache at position `P + j`.
The stock decode kernel gives each row an output row and the base-2
log-sum-exp of its logits over a prefix of the committed context. This kernel
adds the keys that call did not show the row and merges in place.

The window has `2 * N - 1` columns, the positions `P - N + 1 .. P + N - 1`. Row
`j` uses

* a context column (a position below `P`) from column `j` on; every context
  column if `P < N`, when the prefix part is not used;
* a tree column (position `P + n`) if node `n` is on the root path of node `j`.

For a query head with the fp8 query `q`, prefix output `o` and prefix
log-sum-exp `a`, and the cached fp8 keys `k_c` and values `v_c` of its key/value
head in the usable columns `c`:

    t_c = log2(e) * bmm1 * (q . k_c)
    m   = max(a, max_c t_c)
    out = (2^(a - m) * o + bmm2 * sum_c 2^(t_c - m) * v_c)
          / (2^(a - m) + sum_c 2^(t_c - m))

This is attention over the union of the two key sets: the prefix enters as one
more key with logit `a` and value `o`. `bmm1` and `bmm2` are the scales of the
stock call.
"""

import math
from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import BFloat16, Float8E4M3FN, Float16, Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_tensor

from vllm.cute_utils import cvt
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)


@cute.jit
def _fp8x4_to_fp16x4(word: Uint32) -> cute.Tensor:
    """Four fp8 (e4m3) values packed in a 32-bit word, as float16 (exact)."""
    values = cute.make_rmem_tensor(4, Float16)
    pairs = cvt.fp8x4_to_fp16x4(word)
    packed = cute.recast_tensor(values, Uint32)
    packed[0] = pairs[0]
    packed[1] = pairs[1]
    return values


class TreeAttentionWindowKernel(
    VllmCuTeDSLJitKernel["TreeAttentionWindowKernel.CompileKey"]
):
    """Window attention and merge of a tree step; see the module docstring.

    One warp serves one (row, query head) pair, in float32. A column that a
    row may not use is never read: its position can lie before the request.
    """

    @dataclass(frozen=True)
    class CompileKey:
        num_heads: int
        num_kv_heads: int
        head_size: int
        # The rows of a request on a tree step.
        num_nodes: int

    @staticmethod
    def kernel(compile_key: CompileKey) -> Any:
        num_nodes = compile_key.num_nodes
        num_heads = compile_key.num_heads
        head_size = compile_key.head_size
        if num_heads % compile_key.num_kv_heads != 0 or head_size % 128 != 0:
            raise ValueError(
                "TreeAttentionWindowKernel requires num_heads % num_kv_heads == 0 "
                f"and head_size % 128 == 0, got {compile_key}"
            )
        if not 1 <= num_nodes <= 32:
            raise ValueError(
                "TreeAttentionWindowKernel requires 1 to 32 nodes, one bit per "
                f"node in the int32 `ancestors` mask, got {compile_key}"
            )
        heads_per_kv_head = num_heads // compile_key.num_kv_heads
        num_columns = 2 * num_nodes - 1
        # Per lane (a thread of a warp): 32-bit words of four fp8 values, and
        # elements.
        num_words = head_size // (4 * cute.arch.WARP_SIZE)
        num_elems = 4 * num_words
        # A cached token holds its key, then its value.
        value_offset = head_size // 4

        # What the kernel computes: for one row and one query head, the
        # attention over the window columns that the row may use, merged in
        # place with the row's result of the prefix call in `output` (the
        # formula of the module docstring).
        # Grid `(num_heads, rows)`, the rows being `num_nodes` per request in
        # node order. A thread block is one warp and serves one (query head,
        # row) pair.
        # A thread, lane `l` of the warp, holds `head_size / 32` consecutive
        # elements of the head vector: its part of the query, of the key and
        # the value of every window column, and of the output row. The warp
        # sums the partial dot products of its lanes into the logit of a
        # column, so every lane has the same softmax weights and applies them
        # to its own elements.
        # Shared memory: none, everything is held in registers.
        # Arguments: as `__call__` documents them, with `page_shift` the
        # base-2 logarithm of the page size and `bmm1_log2` the scale of the
        # logits times log2(e).
        @cute.kernel
        def device_kernel(
            query: cute.Tensor,
            kv_cache: cute.Tensor,
            block_tables: cute.Tensor,
            seq_lens: cute.Tensor,
            ancestors: cute.Tensor,
            prefix_lse: cute.Tensor,
            output: cute.Tensor,
            page_shift: Int32,
            bmm1_log2: Float32,
            bmm2: Float32,
        ):
            head, row, _ = cute.arch.block_idx()
            lane, _, _ = cute.arch.thread_idx()
            # A thread block is one warp, so its lanes share the head.
            head = cute.arch.make_warp_uniform(head)
            request = row // num_nodes
            node = row - request * num_nodes
            kv_head = head // heads_per_kv_head
            first_word = lane * num_words
            first_elem = lane * num_elems
            page_mask = (Int32(1) << page_shift) - 1
            prefix_len = seq_lens[request] - num_nodes
            short = prefix_len < num_nodes
            ancestor_bits = ancestors[request, node]

            q = cute.make_rmem_tensor((num_elems,), Float32)
            query_words = cute.recast_tensor(query[row, head, None], Uint32)
            for w in cutlass.range_constexpr(num_words):
                q16 = _fp8x4_to_fp16x4(query_words[first_word + w])
                for i in cutlass.range_constexpr(4):
                    q[4 * w + i] = q16[i].to(Float32)

            # The prefix as one more key. With a short context the prefix call
            # read keys that the row may not use, so its result is not loaded.
            prefix_logit = -Float32.inf
            prefix_out = cute.make_rmem_tensor((num_elems,), Float32)
            for e in cutlass.range_constexpr(num_elems):
                prefix_out[e] = Float32(0.0)
            if not short:
                prefix_logit = prefix_lse[row, head]
                for e in cutlass.range_constexpr(num_elems):
                    prefix_out[e] = output[row, head, first_elem + e].to(Float32)

            # Page of each usable column, -1 for the others. The loads of each
            # stage are issued together, before the stage that waits for them.
            pages = cute.make_rmem_tensor((num_columns,), Int32)
            tokens = cute.make_rmem_tensor((num_columns,), Int32)
            for c in cutlass.range_constexpr(num_columns):
                position = prefix_len - (num_nodes - 1) + c
                if cutlass.const_expr(c < num_nodes - 1):
                    visible = short or node <= c
                else:
                    visible = ((ancestor_bits >> (c - (num_nodes - 1))) & 1) != 0
                pages[c] = Int32(-1)
                tokens[c] = Int32(0)
                if position >= 0 and visible:
                    pages[c] = block_tables[request, position >> page_shift]
                    tokens[c] = position & page_mask

            key_words = cute.make_rmem_tensor((num_columns * num_words,), Uint32)
            value_words = cute.make_rmem_tensor((num_columns * num_words,), Uint32)
            for c in cutlass.range_constexpr(num_columns):
                for w in cutlass.range_constexpr(num_words):
                    key_words[c * num_words + w] = Uint32(0)
                    value_words[c * num_words + w] = Uint32(0)
                if pages[c] >= 0:
                    # 64 bit: the offset of a page in a large cache exceeds
                    # 32 bits.
                    token_words = cute.recast_tensor(
                        kv_cache[Int64(pages[c]), kv_head, tokens[c], None], Uint32
                    )
                    for w in cutlass.range_constexpr(num_words):
                        key_words[c * num_words + w] = token_words[first_word + w]
                        value_words[c * num_words + w] = token_words[
                            value_offset + first_word + w
                        ]

            # Base-2 logits. Every column is reduced, usable or not, which
            # keeps the warp reductions free of branches.
            logits = cute.make_rmem_tensor((num_columns,), Float32)
            top = prefix_logit
            for c in cutlass.range_constexpr(num_columns):
                dot = Float32(0.0)
                for w in cutlass.range_constexpr(num_words):
                    k16 = _fp8x4_to_fp16x4(key_words[c * num_words + w])
                    for i in cutlass.range_constexpr(4):
                        dot = dot + q[4 * w + i] * k16[i].to(Float32)
                dot = cute.arch.warp_reduction_sum(dot) * bmm1_log2
                logits[c] = dot if pages[c] >= 0 else -Float32.inf
                top = cute.arch.fmax(top, logits[c])

            # Softmax over the prefix and the usable columns. An unused column
            # or prefix has logit -inf, weight 0 and a zero value.
            prefix_weight = cute.math.exp2(prefix_logit - top)
            total = prefix_weight
            window_out = cute.make_rmem_tensor((num_elems,), Float32)
            for e in cutlass.range_constexpr(num_elems):
                window_out[e] = Float32(0.0)
            for c in cutlass.range_constexpr(num_columns):
                weight = cute.math.exp2(logits[c] - top)
                total = total + weight
                for w in cutlass.range_constexpr(num_words):
                    v16 = _fp8x4_to_fp16x4(value_words[c * num_words + w])
                    for i in cutlass.range_constexpr(4):
                        weighted = weight * v16[i].to(Float32)
                        window_out[4 * w + i] = window_out[4 * w + i] + weighted

            # A row with no usable key at all stores zeros.
            has_key = top > -Float32.inf
            for e in cutlass.range_constexpr(num_elems):
                merged = (prefix_weight * prefix_out[e] + bmm2 * window_out[e]) / total
                output[row, head, first_elem + e] = (
                    merged if has_key else Float32(0.0)
                ).to(BFloat16)

        @cute.jit
        def host_entrypoint(
            query: cute.Tensor,
            kv_cache: cute.Tensor,
            block_tables: cute.Tensor,
            seq_lens: cute.Tensor,
            ancestors: cute.Tensor,
            prefix_lse: cute.Tensor,
            output: cute.Tensor,
            page_shift: Int32,
            bmm1_log2: Float32,
            bmm2: Float32,
            stream: CUstream,
        ):
            """Launch `device_kernel` on `stream`: grid (query heads, rows), a
            warp per block."""
            device_kernel(
                query,
                kv_cache,
                block_tables,
                seq_lens,
                ancestors,
                prefix_lse,
                output,
                page_shift,
                bmm1_log2,
                bmm2,
            ).launch(
                grid=(num_heads, ancestors.shape[0] * num_nodes, 1),
                block=(cute.arch.WARP_SIZE, 1, 1),
                stream=stream,
            )

        return host_entrypoint

    def dispatch(  # type: ignore[override]
        self, *, num_heads: int, num_kv_heads: int, head_size: int, num_nodes: int
    ) -> CompileKey:
        return self.CompileKey(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            num_nodes=num_nodes,
        )

    def get_warmup_keys(
        self, *, num_heads: int, num_kv_heads: int, head_size: int, num_nodes: int
    ) -> list[CompileKey]:
        """The key of an attention layer with these head counts and sizes on
        steps of `num_nodes` rows per request."""
        return self._trace_dispatch(self.dispatch)(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            num_nodes=num_nodes,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        num_heads = compile_key.num_heads
        head_size = compile_key.head_size
        num_reqs = cute.sym_int()

        def per_request(*shape: Any) -> Any:
            return make_fake_tensor(Int32, (num_reqs, *shape), (cute.sym_int64(), 1))

        return (
            # query: rows are padded for CUDA graphs, each tensor on its own.
            make_fake_tensor(
                Float8E4M3FN,
                (cute.sym_int(), num_heads, head_size),
                (cute.sym_int64(divisibility=4), cute.sym_int64(divisibility=4), 1),
                assumed_align=4,
            ),
            # kv_cache: key then value of a token are contiguous; pages and
            # heads lie as the layout has them.
            make_fake_tensor(
                Float8E4M3FN,
                (
                    cute.sym_int(),
                    compile_key.num_kv_heads,
                    cute.sym_int(),
                    2 * head_size,
                ),
                (
                    cute.sym_int64(divisibility=4),
                    cute.sym_int64(divisibility=4),
                    2 * head_size,
                    1,
                ),
                assumed_align=4,
            ),
            # block_tables, seq_lens, ancestors
            per_request(cute.sym_int()),
            make_fake_tensor(Int32, (num_reqs,), (1,)),
            per_request(compile_key.num_nodes),
            # prefix_lse, output
            make_fake_tensor(
                Float32, (cute.sym_int(), num_heads), (cute.sym_int64(), 1)
            ),
            make_fake_tensor(
                BFloat16,
                (cute.sym_int(), num_heads, head_size),
                (cute.sym_int64(), cute.sym_int64(), 1),
            ),
            # page_shift, bmm1_log2, bmm2
            Int32(0),
            Float32(0.0),
            Float32(0.0),
        )

    @kernel_launcher
    def __call__(
        self,
        *,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        ancestors: torch.Tensor,
        prefix_lse: torch.Tensor,
        output: torch.Tensor,
        bmm1_scale: float,
        bmm2_scale: float,
    ) -> CuTeDSLLaunchSpec["TreeAttentionWindowKernel.CompileKey"]:
        """Merge the window of every row into its prefix row of `output`.

        Rows are in request order, `num_nodes` per request in node order.

        Args:
            query: fp8 `[rows, num_heads, head_size]`.
            kv_cache: fp8 `[pages, num_kv_heads, page_size, 2 * head_size]`,
                key then value of a token, with a power-of-two `page_size`.
            block_tables: int32 `[num_reqs, pages per request]`.
            seq_lens: int32 `[num_reqs]`, `P + num_nodes` of each request.
            ancestors: int32 `[num_reqs, num_nodes]`; bit `n` of row `j` is set
                iff node `n` is on the root path of node `j`, `j` included.
            prefix_lse: float32 `[rows, num_heads]`, base 2.
            output: bf16 `[rows, num_heads, head_size]`; holds the rows of the
                prefix call and receives the merged rows.
            bmm1_scale: scale of the logits of the prefix call.
            bmm2_scale: scale of the values of the prefix call.

        """
        page_size = kv_cache.shape[2]
        if page_size & (page_size - 1) != 0:
            raise ValueError(
                "TreeAttentionWindowKernel requires a power-of-two page size, "
                f"got {page_size}"
            )
        num_reqs, num_nodes = ancestors.shape
        # The compiled entry cannot see that the rows are N per request. There
        # may be more of them: the rows are padded for CUDA graphs.
        num_rows = min(query.shape[0], prefix_lse.shape[0], output.shape[0])
        if num_rows < num_reqs * num_nodes:
            raise ValueError(
                f"TreeAttentionWindowKernel requires {num_nodes} rows per request, "
                f"got {num_rows} rows for {num_reqs} requests"
            )
        compile_key = self.dispatch(
            num_heads=query.shape[1],
            num_kv_heads=kv_cache.shape[1],
            head_size=query.shape[2],
            num_nodes=num_nodes,
        )
        launch_args = (
            query,
            kv_cache,
            block_tables,
            seq_lens,
            ancestors,
            prefix_lse,
            output,
            page_size.bit_length() - 1,
            bmm1_scale * math.log2(math.e),
            bmm2_scale,
        )
        return compile_key, launch_args


_TREE_ATTENTION_WINDOW_KERNEL = TreeAttentionWindowKernel()
