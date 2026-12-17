# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Causal conv1d update of a Mamba2 decode step whose rows are tree nodes.

`causal_conv1d_update` convolves a row with the `H` tokens before it, `H` being
the conv kernel size minus 1. On a LiteTree verify step the rows are the
nodes of a draft tree in node order, and which `H` entries precede a node is
given by an index table of the step, `conv_src`.
"""

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.runtime import make_fake_tensor

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

_LOG2_E = 1.4426950408889634


class TreeCausalConv1dKernel(VllmCuTeDSLJitKernel["TreeCausalConv1dKernel.CompileKey"]):
    """Tree causal conv1d update; `__call__` has the formula and the shapes.

    One thread computes one feature of one node. All nodes of a feature are
    in one block, which rewrites its part of the conv line in place behind
    one barrier.
    """

    # One warp per node.
    features_per_block = 32

    @dataclass(frozen=True)
    class CompileKey:
        dim: int
        num_nodes: int
        # Tokens before a row that its window holds: the conv taps minus 1.
        conv_history: int
        # A line is (dim, state_len), not the default (state_len, dim).
        conv_state_dim_first: bool

    @staticmethod
    def kernel(compile_key: CompileKey) -> Any:
        dim = compile_key.dim
        num_nodes = compile_key.num_nodes
        features_per_block = TreeCausalConv1dKernel.features_per_block
        # Tokens before a row that its window holds.
        history = compile_key.conv_history
        block_threads = num_nodes * features_per_block
        if dim % features_per_block != 0 or block_threads > 1024:
            raise ValueError(
                f"TreeCausalConv1dKernel requires dim % {features_per_block} == 0 "
                f"and at most {1024 // features_per_block} nodes: a block holds "
                f"{features_per_block} features of every node, a thread each, and "
                f"CUDA allows 1024 threads per block, got {compile_key}"
            )
        # The stock decode conv, whose chain step this kernel must equal, has
        # the same minimum of two taps: `_causal_conv1d_update_kernel` in
        # `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` starts every
        # row from `w_col0` and `col0`, which it loads `if KERNEL_WIDTH >= 2`.
        if history < 1:
            raise ValueError(
                "TreeCausalConv1dKernel requires a conv history of at least 1, "
                "i.e. a conv kernel of at least 2 taps: the row of node 0 is stored "
                f"in column `conv_history - 1` of the conv line, got {compile_key}"
            )

        # What the kernel computes: the causal conv of every node of a tree
        # step (the formula of `__call__`), and the new conv line of each
        # request, with one column per node behind the history columns that
        # stay. The conv line is the conv state of a request: per feature,
        # its latest inputs as columns.
        # Grid `(dim / features_per_block, num_reqs)`. A thread block holds
        # `features_per_block` features of one request for all its nodes.
        # Warp `i` of a block is node `i`, and a thread computes one feature
        # of one node: the bias, the products of the conv weights with the
        # `history` entries before the node on its root path (`conv_src`: a
        # column of the line or the raw row of an ancestor) and with the
        # node's own raw row, then SiLU, stored to `out`. It also writes the
        # node's raw row into the line; the threads of node 0 carry over the
        # history columns that stay.
        # Shared memory: none. One barrier separates the reads of a block
        # from its writes, which overwrite columns of the line that the
        # other nodes of the same feature read.
        # Arguments: as `__call__` documents them.
        @cute.kernel
        def device_kernel(
            x: cute.Tensor,
            conv_state: cute.Tensor,
            weight: cute.Tensor,
            bias: cute.Tensor,
            conv_state_indices: cute.Tensor,
            num_accepted_tokens: cute.Tensor,
            query_start_loc: cute.Tensor,
            conv_src: cute.Tensor,
            out: cute.Tensor,
        ):
            thread, _, _ = cute.arch.thread_idx()
            block, req, _ = cute.arch.block_idx()
            node = thread // features_per_block
            feature = block * features_per_block + thread % features_per_block

            # `use_pdl`: the results of the kernel before it in the stream
            # are visible from here on.
            cute.arch.griddepcontrol_wait()

            # The step tables are read ahead of the test of the line. The
            # line is 64-bit: its offset in a large pool exceeds 32 bits.
            line = Int64(conv_state_indices[req, 0])
            first_row = query_start_loc[req]
            # Column of c_0, the oldest token of the committed window.
            first_column = num_accepted_tokens[req] - 1
            sources = cute.make_rmem_tensor((history,), Int32)
            for tap in cutlass.range_constexpr(history):
                sources[tap] = conv_src[req, node, tap]

            # A request on the null block has no line: nothing of it is read
            # or written, and its rows of `out` get zeros.
            if line != NULL_BLOCK_ID:
                raw = x[first_row + node, feature]
                # The thread of node 0 carries over c_1 .. c_{history - 1}:
                # nothing with a history of 1.
                if cutlass.const_expr(history > 1):
                    kept = cute.make_rmem_tensor((history - 1,), BFloat16)
                    if node == 0:
                        for k in cutlass.range_constexpr(history - 1):
                            kept[k] = conv_state[line, feature, first_column + 1 + k]

                acc = bias[feature].to(Float32)
                for tap in cutlass.range_constexpr(history):
                    # Entry `source` of [c_0, .., c_{history - 1}, x_0, x_1, ..]
                    # is a column of the line or the raw row of an ancestor;
                    # both are read with the index clamped into range.
                    source = sources[tap]
                    column = first_column + cutlass.min(source, history - 1)
                    row = first_row + cutlass.max(source - history, 0)
                    committed = conv_state[line, feature, column]
                    ancestor = x[row, feature]
                    value = committed if source < history else ancestor
                    # A bf16 product, summed in fp32: the fp32 product of two
                    # bf16 values is exact, so rounding it gives the bf16 one.
                    product = weight[feature, tap].to(Float32) * value.to(Float32)
                    acc = acc + product.to(BFloat16).to(Float32)
                product = weight[feature, history].to(Float32) * raw.to(Float32)
                acc = acc + product.to(BFloat16).to(Float32)

                # SiLU, acc / (1 + exp(-acc)), with the approximate base-2
                # exponential and the full-range division.
                exp_neg = cute.math.exp2(acc * -_LOG2_E, approx=True)
                activated = cute.math.div(acc, exp_neg + 1.0, full=True)

                # The stores overwrite columns that the other nodes of this
                # feature read above: every read of the block comes first.
                cute.arch.sync_threads()
                out[first_row + node, feature] = activated.to(BFloat16)
                # The line becomes [c_1, .., c_{history - 1}, x_0, x_1, ..].
                conv_state[line, feature, history - 1 + node] = raw
                if cutlass.const_expr(history > 1):  # noqa: SIM102
                    if node == 0:
                        for k in cutlass.range_constexpr(history - 1):
                            conv_state[line, feature, k] = kept[k]
            else:
                # Zeros: the reader of `out` gets defined rows.
                out[first_row + node, feature] = BFloat16(0.0)

            cute.arch.griddepcontrol_launch_dependents()

        @cute.jit
        def host_entrypoint(
            x: cute.Tensor,
            conv_state: cute.Tensor,
            weight: cute.Tensor,
            bias: cute.Tensor,
            conv_state_indices: cute.Tensor,
            num_accepted_tokens: cute.Tensor,
            query_start_loc: cute.Tensor,
            conv_src: cute.Tensor,
            out: cute.Tensor,
            stream: CUstream,
        ):
            """Launch `device_kernel` on `stream`: grid (blocks of features,
            requests), with programmatic dependent launch."""
            num_reqs = conv_state_indices.shape[0]
            device_kernel(
                x,
                conv_state,
                weight,
                bias,
                conv_state_indices,
                num_accepted_tokens,
                query_start_loc,
                conv_src,
                out,
            ).launch(
                grid=(dim // features_per_block, num_reqs, 1),
                block=(block_threads, 1, 1),
                stream=stream,
                use_pdl=True,
            )

        return host_entrypoint

    def dispatch(  # type: ignore[override]
        self,
        *,
        dim: int,
        num_nodes: int,
        conv_history: int,
        conv_state_dim_first: bool,
    ) -> CompileKey:
        return self.CompileKey(
            dim=dim,
            num_nodes=num_nodes,
            conv_history=conv_history,
            conv_state_dim_first=conv_state_dim_first,
        )

    def get_warmup_keys(
        self, *, dim: int, num_nodes: int, conv_history: int
    ) -> list[CompileKey]:
        """The key of a layer with conv width `dim` and `conv_history + 1` conv
        taps on steps of `num_nodes` rows."""
        return self._trace_dispatch(self.dispatch)(
            dim=dim,
            num_nodes=num_nodes,
            conv_history=conv_history,
            conv_state_dim_first=is_conv_state_dim_first(),
        )

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        dim = compile_key.dim
        num_nodes = compile_key.num_nodes
        history = compile_key.conv_history
        state_len = history + num_nodes - 1
        num_rows = cute.sym_int()
        num_reqs = cute.sym_int()

        def rows() -> Any:
            # x or out: unit stride along dim, any row stride.
            return make_fake_tensor(BFloat16, (num_rows, dim), (cute.sym_int64(), 1))

        return (
            rows(),
            # conv_state: one line per pool block, in either layout.
            make_fake_tensor(
                BFloat16,
                (cute.sym_int(), dim, state_len),
                (
                    (cute.sym_int64(), state_len, 1)
                    if compile_key.conv_state_dim_first
                    else (cute.sym_int64(), 1, dim)
                ),
            ),
            # weight, bias
            make_fake_tensor(BFloat16, (dim, history + 1), (history + 1, 1)),
            make_fake_tensor(BFloat16, (dim,), (1,)),
            # conv_state_indices, num_accepted_tokens, query_start_loc
            make_fake_tensor(Int32, (num_reqs, cute.sym_int()), (cute.sym_int64(), 1)),
            make_fake_tensor(Int32, (num_reqs,), (1,)),
            make_fake_tensor(Int32, (cute.sym_int(),), (1,)),
            # conv_src
            make_fake_tensor(
                Int32,
                (num_reqs, num_nodes, history),
                (cute.sym_int64(), cute.sym_int64(), 1),
            ),
            rows(),
        )

    @kernel_launcher
    def __call__(
        self,
        *,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        conv_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        query_start_loc: torch.Tensor,
        conv_src: torch.Tensor,
        out: torch.Tensor,
    ) -> CuTeDSLLaunchSpec["TreeCausalConv1dKernel.CompileKey"]:
        """Convolve the rows of a tree step; row `query_start_loc[b] + i` is
        node `i` of request `b`, and every request has `N` rows. `H` is the
        conv history, the conv taps minus 1.

        With `c_0, .., c_{H-1}` the columns of the request's conv line from
        `num_accepted_tokens[b] - 1` on, `x_i` the raw row of node `i` and
        `W = [c_0, .., c_{H-1}, x_0, .., x_{N-1}]`, node `i` gets per feature

            a = bias + sum_j bf16(weight[j] * W[conv_src[b, i, j]])
                     + bf16(weight[H] * x_i)
            out_i = bf16(a / (1 + exp(-a)))

        with the sum in fp32 in this order: `causal_conv1d_update` for
        `conv_src[b, i] = (i, .., i + H - 1)`. The line is left as
        `[c_1, .., c_{H-1}, x_0, .., x_{N-1}]`. A request whose line is the
        null block has no window: no line is read or written for it, and its
        rows of `out` are zeros.

        Args:
            x: bf16 `[num_reqs * N, dim]`, unit stride along `dim`.
            conv_state: bf16 `[lines, dim, N + H - 1]`, in either layout.
            weight: bf16 `[dim, H + 1]`, contiguous.
            bias: bf16 `[dim]`.
            conv_state_indices: int32 `[num_reqs, ...]`; column 0 is the line.
            num_accepted_tokens: int32 `[num_reqs]`.
            query_start_loc: int32 `[num_reqs + 1]`.
            conv_src: int32 `[num_reqs, N, H]`; every entry of node `i` is in
                `[0, H + i)`, which is not checked.
            out: bf16 `[num_reqs * N, dim]`, unit stride along `dim`.

        """
        num_reqs, num_nodes, conv_history = conv_src.shape
        # The compiled entry cannot see that the rows are N per request.
        if x.shape[0] != num_reqs * num_nodes:
            raise ValueError(
                f"TreeCausalConv1dKernel requires {num_nodes} rows per request, "
                f"got {x.shape[0]} rows for {num_reqs} requests"
            )
        # The grid has one row per line. A line without a request would index
        # the step tables and `out` behind their ends.
        if conv_state_indices.shape[0] != num_reqs:
            raise ValueError(
                "TreeCausalConv1dKernel requires one line per request, got "
                f"{conv_state_indices.shape[0]} lines for {num_reqs} requests"
            )
        compile_key = self.dispatch(
            dim=x.shape[1],
            num_nodes=num_nodes,
            conv_history=conv_history,
            # (lines, dim, state_len) has unit stride along state_len only in
            # the dim-first layout.
            conv_state_dim_first=conv_state.stride(2) == 1,
        )
        launch_args = (
            x,
            conv_state,
            weight,
            bias,
            conv_state_indices,
            num_accepted_tokens,
            query_start_loc,
            conv_src,
            out,
        )
        return compile_key, launch_args


_TREE_CAUSAL_CONV1D_KERNEL = TreeCausalConv1dKernel()
