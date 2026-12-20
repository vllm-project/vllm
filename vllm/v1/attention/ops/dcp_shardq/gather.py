# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push a DCP rank's KV shard into every rank's gathered context workspace.

Under DCP (interleave 1) rank `r` of `W` stores global token `t` iff
`t % W == r`, at local position `t // W` of its MLA and indexer caches. This
kernel copies the rank's tokens byte for byte to their global positions in
every rank's workspace, which holds each request's tokens in order in dense
64-token pages of the same formats. CTA (x, y) moves eight local tokens of
request y.
"""

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from quack.compile_utils import make_fake_tensor

from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)
from vllm.v1.attention.ops.dcp_shardq import PAGE_TOKENS


@dsl_user_op
def _ld_v4(address: Int64, *, loc=None, ip=None) -> tuple[Int32, ...]:
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [address.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Int32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def _st_v4(
    address: Int64, a: Int32, b: Int32, c: Int32, d: Int32, *, loc=None, ip=None
) -> None:
    llvm.inline_asm(
        None,
        [
            address.ir_value(loc=loc, ip=ip),
            a.ir_value(loc=loc, ip=ip),
            b.ir_value(loc=loc, ip=ip),
            c.ir_value(loc=loc, ip=ip),
            d.ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_u32(address: Int64, *, loc=None, ip=None) -> Int32:
    out = llvm.inline_asm(
        T.i32(),
        [address.ir_value(loc=loc, ip=ip)],
        "ld.global.nc.u32 $0, [$1];",
        "=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int32(out)


@dsl_user_op
def _st_u32(address: Int64, value: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [address.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class DcpContextPushKernel(VllmCuTeDSLJitKernel["DcpContextPushKernel.CompileKey"]):
    num_threads = 128
    tokens_per_cta = 8

    @dataclass(frozen=True)
    class CompileKey:
        world: int
        token_bytes: int
        scale_bytes: int

    @staticmethod
    def kernel(compile_key: CompileKey) -> Any:
        num_threads = DcpContextPushKernel.num_threads
        tokens_per_cta = DcpContextPushKernel.tokens_per_cta
        ctas_per_page = PAGE_TOKENS // tokens_per_cta
        world = compile_key.world
        page_bytes = PAGE_TOKENS * compile_key.token_bytes
        scale_bytes = compile_key.scale_bytes
        values = compile_key.token_bytes - scale_bytes
        assert values % 16 == 0
        # An indexer page holds its tokens' values, then their scales.
        sections = (
            ((0, values), (PAGE_TOKENS * values, scale_bytes))
            if scale_bytes
            else ((0, values),)
        )

        @cute.jit
        def copy_tokens(
            src: Int64,
            dst: list,
            dst_page: Int64,
            rank: Int32,
            local0: Int32,
            num_tokens: Int32,
            page_bytes: int,
            section: int,
            token_bytes: int,
        ):
            # Vector v: local token local0 + v // vecs, chunk v % vecs of 16 B
            # (4 B for the scales). Local token i is global token world * i + rank.
            width = 4 if token_bytes == 4 else 16
            vecs = token_bytes // width
            v = Int32(cute.arch.thread_idx()[0])
            while v < num_tokens * vecs:
                i = local0 + v // vecs
                col = Int64((v % vecs) * width)
                token = i * world + rank
                src_addr = src + section + Int64(i) * token_bytes + col
                dst_offset = (
                    (dst_page + Int64(token // PAGE_TOKENS)) * page_bytes
                    + section
                    + Int64(token % PAGE_TOKENS) * token_bytes
                    + col
                )
                if cutlass.const_expr(width == 4):
                    word = _ld_u32(src_addr)
                    for d in cutlass.range_constexpr(world):
                        _st_u32(dst[d] + dst_offset, word)
                else:
                    w0, w1, w2, w3 = _ld_v4(src_addr)
                    for d in cutlass.range_constexpr(world):
                        _st_v4(dst[d] + dst_offset, w0, w1, w2, w3)
                v += num_threads

        @cute.kernel
        def device_kernel(
            src_base: Int64,
            src_block_stride: Int64,
            src_pages_per_block: Int32,
            src_block_table: cute.Tensor,
            seq_lens: cute.Tensor,
            page_starts: cute.Tensor,
            dst_addrs: cute.Tensor,
            dst_offset: Int64,
            rank: Int32,
        ):
            bidx, req, _ = cute.arch.block_idx()
            page = bidx // ctas_per_page
            local0 = (bidx % ctas_per_page) * tokens_per_cta
            seq_len = seq_lens[req]
            local_seq_len = cutlass.max(seq_len - rank + world - 1, 0) // world
            first_local = page * PAGE_TOKENS + local0
            num_tokens = cutlass.max(
                cutlass.min(local_seq_len - first_local, tokens_per_cta), 0
            )
            if num_tokens > 0:
                # Local page j holds global tokens [W * 64 * j, W * 64 * (j + 1)).
                dst_page = Int64(page_starts[req]) + Int64(world * page)
                dst = [Int64(dst_addrs[d]) + dst_offset for d in range(world)]
                # Blocks may span several pages.
                src = (
                    src_base
                    + Int64(src_block_table[req, page // src_pages_per_block])
                    * src_block_stride
                    + Int64((page % src_pages_per_block) * page_bytes)
                )
                # A static loop: not over a range.
                for section, token_bytes in sections:
                    copy_tokens(
                        src,
                        dst,
                        dst_page,
                        rank,
                        local0,
                        num_tokens,
                        page_bytes,
                        section,
                        token_bytes,
                    )

        @cute.jit
        def host_entrypoint(
            src_base: Int64,
            src_block_stride: Int64,
            src_pages_per_block: Int32,
            src_block_table: cute.Tensor,
            seq_lens: cute.Tensor,
            page_starts: cute.Tensor,
            dst_addrs: cute.Tensor,
            dst_offset: Int64,
            rank: Int32,
            max_local_pages: Int32,
            stream: CUstream,
        ):
            device_kernel(
                src_base,
                src_block_stride,
                src_pages_per_block,
                src_block_table,
                seq_lens,
                page_starts,
                dst_addrs,
                dst_offset,
                rank,
            ).launch(
                grid=(max_local_pages * ctas_per_page, seq_lens.shape[0], 1),
                block=(num_threads, 1, 1),
                stream=stream,
            )

        return host_entrypoint

    def get_warmup_keys(self, **key: int) -> list[CompileKey]:  # type: ignore[override]
        return [self.CompileKey(**key)]

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        def table():
            return cute.runtime.make_fake_tensor(
                Int32,
                (cute.sym_int(), cute.sym_int()),
                stride=(cute.sym_int(), 1),
                assumed_align=4,
            )

        def vector():
            return make_fake_tensor(Int32, (cute.sym_int(),))

        dst_addrs = make_fake_tensor(Int64, (compile_key.world,))
        return (
            Int64(0),
            Int64(0),
            Int32(1),
            table(),
            vector(),
            vector(),
            dst_addrs,
            Int64(0),
            Int32(0),
            Int32(1),
        )

    @kernel_launcher
    def __call__(
        self,
        *,
        cache: torch.Tensor,
        scale_bytes: int,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        page_starts: torch.Tensor,
        max_local_pages: int,
        dst_addrs: torch.Tensor,
        dst_offset: int,
        rank: int,
    ) -> CuTeDSLLaunchSpec[CompileKey]:
        """Push this rank's KV of each request's `seq_lens` tokens to the
        workspace pages from `page_starts` on. The cache is a byte view of
        [blocks, block_size, token_bytes]."""
        assert cache.shape[1] % PAGE_TOKENS == 0
        assert cache.element_size() == 1 and cache.stride(1) == cache.shape[2]
        compile_key = self.CompileKey(dst_addrs.shape[0], cache.shape[-1], scale_bytes)
        return compile_key, (
            cache.data_ptr(),
            cache.stride(0),
            cache.shape[1] // PAGE_TOKENS,
            block_table,
            seq_lens,
            page_starts,
            dst_addrs,
            dst_offset,
            rank,
            max_local_pages,
        )


DCP_CONTEXT_PUSH_KERNEL = DcpContextPushKernel()
