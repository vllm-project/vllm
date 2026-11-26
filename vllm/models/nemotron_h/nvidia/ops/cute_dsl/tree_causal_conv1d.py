# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Causal conv1d update of a Mamba2 decode step whose rows are tree nodes.

`causal_conv1d_update` convolves a row with the three tokens before it. On a
TreeFlash verify step the rows are the nodes of a draft tree in node order,
and which three entries precede a node is a plan table.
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

    kernel_width = 4
    # One warp per node.
    features_per_block = 32

    @dataclass(frozen=True)
    class CompileKey:
        dim: int
        num_nodes: int
        # A line is (dim, state_len), not the default (state_len, dim).
        conv_state_dim_first: bool

    @staticmethod
    def kernel(compile_key: CompileKey) -> Any:
        dim = compile_key.dim
        num_nodes = compile_key.num_nodes
        features_per_block = TreeCausalConv1dKernel.features_per_block
        # Tokens before a row that its window holds.
        history = TreeCausalConv1dKernel.kernel_width - 1
        block_threads = num_nodes * features_per_block
        if dim % features_per_block != 0 or block_threads > 1024:
            raise ValueError(
                f"TreeCausalConv1dKernel requires dim % {features_per_block} == 0 "
                f"and at most {1024 // features_per_block} nodes, got {compile_key}"
            )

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

            # A request on the null block is skipped.
            if line != NULL_BLOCK_ID:
                raw = x[first_row + node, feature]
                # The thread of node 0 carries over c_1 .. c_{history - 1}.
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
                if node == 0:
                    for k in cutlass.range_constexpr(history - 1):
                        conv_state[line, feature, k] = kept[k]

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
        self, *, dim: int, num_nodes: int, conv_state_dim_first: bool
    ) -> CompileKey:
        return self.CompileKey(
            dim=dim,
            num_nodes=num_nodes,
            conv_state_dim_first=conv_state_dim_first,
        )

    def get_warmup_keys(self, *, dim: int, num_nodes: int) -> list[CompileKey]:
        """The key of a layer with conv width `dim` on steps of `num_nodes` rows."""
        return self._trace_dispatch(self.dispatch)(
            dim=dim,
            num_nodes=num_nodes,
            conv_state_dim_first=is_conv_state_dim_first(),
        )

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        dim = compile_key.dim
        num_nodes = compile_key.num_nodes
        history = self.kernel_width - 1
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
            make_fake_tensor(
                BFloat16, (dim, self.kernel_width), (self.kernel_width, 1)
            ),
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
        node `i` of request `b`, and every request has `N` rows.

        With `c_0, c_1, c_2` the columns of the request's conv line from
        `num_accepted_tokens[b] - 1` on, `x_i` the raw row of node `i` and
        `W = [c_0, c_1, c_2, x_0, .., x_{N-1}]`, node `i` gets per feature

            a = bias + sum_j bf16(weight[j] * W[conv_src[b, i, j]])
                     + bf16(weight[3] * x_i)
            out_i = bf16(a / (1 + exp(-a)))

        with the sum in fp32 in this order: `causal_conv1d_update` for
        `conv_src[b, i] = (i, i + 1, i + 2)`. The line is left as
        `[c_1, c_2, x_0, .., x_{N-1}]`. A request whose line is the null block
        is skipped: neither its line nor its rows of `out` are written.

        Args:
            x: bf16 `[num_reqs * N, dim]`, unit stride along `dim`.
            conv_state: bf16 `[lines, dim, N + 2]`, in either layout.
            weight: bf16 `[dim, 4]`, contiguous.
            bias: bf16 `[dim]`.
            conv_state_indices: int32 `[num_reqs, ...]`; column 0 is the line.
            num_accepted_tokens: int32 `[num_reqs]`.
            query_start_loc: int32 `[num_reqs + 1]`.
            conv_src: int32 `[num_reqs, N, 3]`; every entry of node `i` is in
                `[0, 3 + i)`, which is not checked.
            out: bf16 `[num_reqs * N, dim]`, unit stride along `dim`.

        """
        num_reqs, num_nodes = conv_src.shape[:2]
        # The compiled entry cannot see that the rows are N per request.
        if x.shape[0] != num_reqs * num_nodes:
            raise ValueError(
                f"TreeCausalConv1dKernel requires {num_nodes} rows per request, "
                f"got {x.shape[0]} rows for {num_reqs} requests"
            )
        compile_key = self.dispatch(
            dim=x.shape[1],
            num_nodes=num_nodes,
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
