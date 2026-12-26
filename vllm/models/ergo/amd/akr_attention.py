# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo attention `amd_kernels` routes (`vllm.model_executor.amd_kernels_routes`).

- `attn_qkv_fused`: wqkv GEMM + q/k RMSNorm + RoPE + KV insert in one launch
  (`attention.bf16_qkv_norm_rope_insert`), up to 512 rows.
- `attn_wo_skinny`: wo through `gemm.bf16_skinny_common` where it beats the
  stock GEMM.
- `attn_verify_fp8kv`: speculative verify attention of the global (FP8 KV)
  layers (`attention.verify_fp8kv`).
- `attn_swa_verify`: verify attention of the sliding-window (BF16 KV) layers
  (`attention.swa_decode_bf16kv`). Both run at the row counts of
  `planned_decode_rows`.
- `attn_prefill_fp8kv`: global-layer prefill / extend attention
  (`attention.fp8kv_prefill`) of steps with at most
  `ergo_prefill_fp8kv_max_query_len` new tokens per sequence, or
  `PREFILL_BATCH_MAX_QUERY_LEN` when the call extends several sequences.

The routes serve every step size their entries accept, including the parts
of a `--monokernel` step that run in vLLM (the attention, the first layer's
projections). The two projection routes share one weight layout
(`pack_weight`); see `AmdKernelsConfig.ergo_attn_proj_dual_weights`.
"""

import inspect
from typing import TYPE_CHECKING

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes, covered
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.v1.attention.backend import max_decode_query_len

if TYPE_CHECKING:
    from .attention import ErgoAttention

logger = init_logger(__name__)

ROUTES = AmdKernelsRoutes(
    "ergo_attention",
    (
        "attn_qkv_fused",
        "attn_wo_skinny",
        "attn_verify_fp8kv",
        "attn_swa_verify",
        "attn_prefill_fp8kv",
    ),
)

QKV_MAX_ROWS = 512
# Largest row count the skinny wo table was measured at.
WO_MAX_ROWS = 288
# Without a row-major copy: the skinny wo kernel up to this many rows, AITER's
# preshuffled-weight GEMM above (the faster of the two on the packed weight).
WO_PACKED_MAX_ROWS = 768
PREFILL_MAX_QUERY_LEN = 4096
# Same limit for a call that extends several sequences, on an entry that takes
# their host lengths.
PREFILL_BATCH_MAX_QUERY_LEN = 16384
# Most rows a request that `swa_decode_bf16kv` and `verify_fp8kv` take.
SWA_VERIFY_MAX_ROWS = 9
VERIFY_MAX_ROWS = 10

_scratch: dict[tuple, torch.Tensor] = {}


def _unpacked(wp: torch.Tensor) -> torch.Tensor:
    """The row-major weight of `wp`, in a scratch shared by every layer."""
    from amd_kernels.gemm.bf16_skinny_common import unpack_weight

    key = (wp.device, tuple(wp.shape))
    out = _scratch.get(key)
    if out is None:
        out = _scratch[key] = torch.empty_like(wp)
    return unpack_weight(wp, out)


def key_norm_limit(weight: torch.Tensor) -> float:
    """A limit on the L2 norm of every key of one head, new or cached: an
    RMS-normed row has |K| <= sqrt(head_dim) max|weight|, RoPE keeps it, and
    e4m3 adds at most 1 / 16 to it."""
    return 1.08 * weight.numel() ** 0.5 * weight.abs().max().item()


def planned_decode_rows(cfg) -> set[int]:
    """The rows a request has in the decode steps the server plans: the sampled
    token and its draft tokens, for every draft length of a dynamic schedule.
    And the most tokens of a prompt that run as a decode, which can be more: a
    prefill instance does not verify drafts."""
    if cfg is None:
        return {1}
    return {
        1 + cfg.num_scheduled_spec_tokens,
        *cfg.get_decode_cudagraph_query_lens(cfg.uniform_decode_query_len),
        max_decode_query_len(cfg),
    }


def padded_rows(
    query_ends: torch.Tensor, seq_lens: torch.Tensor, num_rows: int, ql: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The place of each of a decode batch's `num_rows` rows once every request
    has `ql` rows, and the sequence lengths of that batch. `query_ends`: the
    first row after each request.

    A request's rows stay the last of its sequence, with the padding before
    them. A sequence shorter than `ql` counts as `ql` tokens long and has the
    rest of its padding at the end: no row sees a key past its own position."""
    lens = seq_lens.clamp(min=ql)
    ends = torch.arange(1, len(lens) + 1, device=lens.device) * ql
    shift = ends - query_ends - (lens - seq_lens)
    rows = torch.arange(num_rows, dtype=query_ends.dtype, device=lens.device)
    return rows + shift[torch.searchsorted(query_ends, rows, right=True)], lens


def clear_unwritten(
    kv_cache: torch.Tensor, blocks: torch.Tensor, seq_lens: torch.Tensor, ql: int
) -> None:
    """Zero the cache slots from the end of each sequence up to `ql` tokens, in
    `blocks`, its first block. They are the request's own and not written yet."""
    data = kv_cache.view(torch.uint8)
    pos = torch.arange(ql, device=blocks.device)
    unwritten = (pos >= seq_lens[:, None])[:, :, None, None]
    slots = (blocks[:, None], slice(None), pos)
    data[slots] = data[slots].masked_fill_(unwritten, 0)


def _stock_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.ops.vllm.rocm_unquantized_gemm(x, weight, None)


class ErgoAttentionKernels:
    """One ErgoAttention layer's `amd_kernels` routes."""

    def __init__(self, layer: "ErgoAttention", is_local: bool) -> None:
        cfg = get_current_vllm_config_or_none()
        akr = None if cfg is None else cfg.kernel_config.amd_kernels
        self.dual = akr is not None and akr.ergo_attn_proj_dual_weights
        self.prefill_max_query_len = (
            PREFILL_MAX_QUERY_LEN
            if akr is None
            else akr.ergo_prefill_fp8kv_max_query_len
        )
        self.is_local = is_local
        self.qkv = ROUTES.on("attn_qkv_fused")
        self.wo = ROUTES.on("attn_wo_skinny")
        self.verify = ROUTES.on("attn_swa_verify" if is_local else "attn_verify_fp8kv")
        self.prefill = not is_local and ROUTES.on("attn_prefill_fp8kv")
        self.prefill_host_lens = False
        self.prefill_kw: dict[str, float] = {}
        # Packed weights: the parameters themselves unless `dual`.
        self.wqkv_packed: torch.Tensor | None = None
        self.wo_packed: torch.Tensor | None = None
        self.max_num_reqs = 1 if cfg is None else cfg.scheduler_config.max_num_seqs
        max_rows = SWA_VERIFY_MAX_ROWS if is_local else VERIFY_MAX_ROWS
        self.verify_rows = {r for r in planned_decode_rows(cfg) if r <= max_rows}
        self._verify_warm: set[tuple[int, int]] = set()

    # Load time.

    def load(self, layer: "ErgoAttention") -> None:
        """Pack the projection weights and bind the attention routes."""
        impl = layer.attn.impl
        if not hasattr(impl, "akr_decode"):
            # the fused front, verify and prefill routes are hooks of the AITER
            # FA backend's impl
            for route in (
                "attn_qkv_fused",
                "attn_verify_fp8kv",
                "attn_swa_verify",
                "attn_prefill_fp8kv",
            ):
                ROUTES.fail(route, f"attention backend {type(impl).__name__}")
            self.qkv = self.verify = self.prefill = False
        if self.qkv:
            self.wqkv_packed = self._pack(layer.wqkv.weight, "attn_qkv_fused")
        if self.wo:
            self.wo_packed = self._pack(layer.wo.weight, "attn_wo_skinny")
        if self.verify and self.is_local:
            from amd_kernels.attention import swa_decode_bf16kv_layer_blocker

            reason = swa_decode_bf16kv_layer_blocker(
                impl.head_size,
                impl.num_heads,
                impl.num_kv_heads,
                impl.sliding_window[0] + 1,
            )
            if reason is not None:
                ROUTES.fail("attn_swa_verify", reason)
                self.verify = False
        if self.verify:
            impl.akr_decode = self.decode
        if self.prefill:
            from amd_kernels.attention import fp8kv_prefill, fp8kv_prefill_warm_up

            if "k_new" not in inspect.signature(fp8kv_prefill).parameters:
                ROUTES.fail(
                    "attn_prefill_fp8kv",
                    "the installed amd_kernels fp8kv_prefill has no k_new / v_new",
                )
                self.prefill = False
            else:
                # host lengths let the kernel plan its launches per sequence
                self.prefill_host_lens = (
                    "seq_lens_host" in inspect.signature(fp8kv_prefill).parameters
                )
                if "k_norm" in inspect.signature(fp8kv_prefill).parameters:
                    self.prefill_kw["k_norm"] = key_norm_limit(layer.k_norm.weight)
                fp8kv_prefill_warm_up(layer.wqkv.weight.device)
                impl.akr_prefill = self.prefill_attention

    def _pack(self, param: torch.nn.Parameter, route: str) -> torch.Tensor | None:
        w = param.data
        qkv = route == "attn_qkv_fused"
        shape = tuple(w.shape)
        # each route imports only its own entries (`akr_glue.check_package`)
        if qkv:
            from amd_kernels.attention import (
                bf16_qkv_norm_rope_insert_shapes as shapes,
            )
            from amd_kernels.attention import pack_bf16_qkv_weight as pack

            ok = shape in shapes()
        else:
            from amd_kernels.gemm.bf16_skinny_common import pack_weight as pack
            from amd_kernels.gemm.bf16_skinny_common import supports

            ok = supports(*shape)
        if w.dtype != torch.bfloat16 or not ok:
            ROUTES.fail(route, f"weight {shape} {w.dtype} has no kernel")
            return None
        packed = pack(w.contiguous())
        # In place, so that captured graphs survive a weight reload.
        if not self.dual:
            # `akr_packed`: other readers (the mono decode kernel) follow the layout
            param.akr_packed = True
            w.copy_(packed)
            if not qkv and shape[0] % 64 == 0 and shape[1] % 64 == 0:
                # AITER's `shuffle_weight(w, layout=(16, 16))` layout: its GEMM
                # (N and K multiples of 64) reads the packed wo in place.
                w.is_shuffled = True
            return w
        old = self.wqkv_packed if qkv else self.wo_packed
        return packed if old is None else old.copy_(packed)

    # Projections.

    def qkv_proj(
        self, layer: "ErgoAttention", positions: torch.Tensor, x: torch.Tensor
    ) -> tuple[torch.Tensor, bool]:
        """`[M, q + k + v]` after norm and RoPE, and whether the fused kernel
        already wrote K/V to the cache."""
        m = x.shape[0]
        wp = self.wqkv_packed
        if wp is not None and m <= QKV_MAX_ROWS:
            from amd_kernels.attention import (
                bf16_qkv_norm_rope_insert,
                bf16_qkv_norm_rope_insert_blocker,
            )

            attn, rope = layer.attn, layer.rotary_emb
            _, _, kv_cache, slots = get_attention_context(attn.layer_name)
            if slots is not None and kv_cache.numel() > 0:
                k_cache, v_cache = attn.impl._split_kv_cache(kv_cache, use_typed=True)
                out = x.new_empty((m, wp.shape[0]))
                args = (
                    x,
                    wp,
                    out,
                    positions,
                    slots,
                    None if rope is None else rope.cos_sin_cache,
                    layer.q_norm.weight,
                    layer.k_norm.weight,
                    layer.eps,
                    k_cache,
                    v_cache,
                    attn._k_scale,
                    attn._v_scale,
                )
                if covered(
                    "bf16_qkv_norm_rope_insert",
                    bf16_qkv_norm_rope_insert_blocker(*args, sliding=self.is_local),
                ):
                    bf16_qkv_norm_rope_insert(*args, sliding=self.is_local)
                    return out, True
        if wp is None or self.dual:
            qkv, _ = layer.wqkv(x)
        else:
            qkv = _stock_gemm(x, _unpacked(wp))
        layer.qk_norm_rope(qkv, positions)
        return qkv, False

    def wo_proj(self, layer: "ErgoAttention", a: torch.Tensor) -> torch.Tensor:
        m = a.shape[0]
        wp = self.wo_packed
        if wp is None:
            out, _ = layer.wo(a)
            return out
        if self.dual:
            from amd_kernels.gemm.bf16_skinny_common import prefers_stock

            skinny = m <= WO_MAX_ROWS and not prefers_stock(*wp.shape, m)
        else:
            skinny = m <= WO_PACKED_MAX_ROWS
        if skinny:
            from amd_kernels.gemm.bf16_skinny_common import bf16_linear

            out = bf16_linear(a, wp)
        elif self.dual:
            out, _ = layer.wo(a)
            return out
        elif getattr(wp, "is_shuffled", False):
            from aiter.tuned_gemm import tgemm

            out = tgemm.mm(a, wp)
        else:
            out = _stock_gemm(a, _unpacked(wp))
        if layer.wo.reduce_results and layer.wo.tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out

    # Attention backend hooks (`AiterFlashAttentionImpl.akr_*`).

    def decode(self, impl, layer, query, kv_cache, attn_metadata, output) -> bool:
        """Verify attention of the step's decode rows; False: not served."""
        rows = attn_metadata.num_decode_tokens
        n = attn_metadata.num_decodes
        decode_md = attn_metadata.decode_metadata
        ql = decode_md.max_query_len
        if not attn_metadata.causal:
            return False
        # Both kernels are compiled per row count. A prompt's last few tokens can
        # come in any number, alone or beside verify rows: such a batch runs at a
        # planned count, which `swa_decode_bf16kv` takes as an upper bound and
        # `verify_fp8kv` as every request's count, so its batch is padded. With more
        # draft tokens than the kernel takes, it runs at its own count.
        ql = min((r for r in self.verify_rows if r >= ql), default=ql)
        q, out = query[:rows], output[:rows]
        block_table = attn_metadata.block_table[:n]
        seq_lens = attn_metadata.seq_lens[:n]
        if self.is_local:
            from amd_kernels.attention import (
                swa_decode_bf16kv,
                swa_decode_bf16kv_blocker,
            )

            args = (
                q,
                kv_cache,
                block_table,
                seq_lens,
                attn_metadata.query_start_loc[: n + 1],
                ql,
                impl.scale,
                impl.sliding_window[0] + 1,
                True,
                out,
            )
            if not covered("swa_decode_bf16kv", swa_decode_bf16kv_blocker(*args)):
                return False
            swa_decode_bf16kv(*args)
            return True

        from amd_kernels.attention import verify_fp8kv, verify_fp8kv_blocker

        for planned in self.verify_rows | {ql}:
            if not self._warm_verify(impl, layer, q, kv_cache, planned):
                return False
        index = None
        if rows != n * ql:
            if torch.cuda.is_current_stream_capturing():
                return False  # the index and `min_seq_len` are this step's
            if decode_md.min_seq_len < ql:
                # The kernel reads up to `ql` tokens. It gives the ones after the
                # sequence no weight, but zero times a stale NaN is NaN. Such a
                # sequence is all prompt, so the host knows its length exactly.
                clear_unwritten(kv_cache, block_table[:, 0], seq_lens, ql)
            if decode_md.padded_rows is None:
                ends = attn_metadata.query_start_loc[1 : n + 1]
                decode_md.padded_rows = padded_rows(ends, seq_lens, rows, ql)
            index, seq_lens = decode_md.padded_rows
            q = q.new_zeros(n * ql, *q.shape[1:]).index_copy_(0, index, q)
            out = torch.empty_like(q)
        elif not q.is_contiguous():
            q = q.contiguous()
        args = (
            q,
            kv_cache,
            block_table,
            seq_lens,
            ql,
            impl.scale,
            layer._k_scale,
            layer._v_scale,
            out,
        )
        if not covered("verify_fp8kv", verify_fp8kv_blocker(*args)):
            return False
        verify_fp8kv(*args)
        if index is not None:
            torch.index_select(out, 0, index, out=output[:rows])
        return True

    def _warm_verify(self, impl, layer, q, kv_cache, ql: int) -> bool:
        """Compile the verify kernel and its combine variants (by request
        count) and allocate its scratch, outside CUDA graph capture. The kernel
        changes only where the request count passes a power of two."""
        key = (ql, kv_cache.shape[2])
        if key in self._verify_warm:
            return True
        if torch.cuda.is_current_stream_capturing():
            logger.warning_once(
                "amd_kernels verify_fp8kv: first call inside graph capture "
                "(ql %d); stock path for this graph",
                ql,
            )
            return False
        from amd_kernels.attention import verify_fp8kv, verify_fp8kv_blocker

        # up to the first power of two that covers the largest batch
        for n in (1 << i for i in range((self.max_num_reqs - 1).bit_length() + 1)):
            qw = q.new_zeros((n * ql, *q.shape[1:]))
            args = (
                qw,
                kv_cache,
                torch.zeros((n, 1), dtype=torch.int32, device=q.device),
                torch.zeros(n, dtype=torch.int32, device=q.device),
                ql,
                impl.scale,
                layer._k_scale,
                layer._v_scale,
                torch.empty_like(qw),
            )
            if verify_fp8kv_blocker(*args) is not None:
                break  # more requests than the kernel takes
            verify_fp8kv(*args)
        self._verify_warm.add(key)
        return True

    def prefill_attention(
        self,
        impl,
        layer,
        query,
        key,
        value,
        kv_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        max_seqlen_q: int,
        max_seqlen_k: int,
        output,
        seq_lens_host: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
        new_prompts: bool = False,
    ) -> bool:
        """Causal attention of new tokens over the paged FP8 cache (prefix)
        and their own BF16 K/V; False: not served. `seq_lens_host`: host copies
        of the rows' (query lengths, sequence lengths). `new_prompts`: rows
        without a cached prefix. With the OPUS prefill flag, these are served
        up to at least PREFILL_MAX_QUERY_LEN (a lower limit routes extends
        only)."""
        limit = self.prefill_max_query_len
        if impl.use_opus_prefill:
            if new_prompts:
                limit = max(limit, PREFILL_MAX_QUERY_LEN)
        elif (
            not new_prompts
            and block_table.shape[0] > 1
            and seq_lens_host is not None
            and self.prefill_host_lens
        ):
            # with host lengths the entry may plan one launch per sequence
            limit = max(limit, PREFILL_BATCH_MAX_QUERY_LEN)
        if max_seqlen_q > limit or key is None:
            return False
        from amd_kernels.attention import fp8kv_prefill, fp8kv_prefill_blocker

        if not query.is_contiguous():
            query = query.contiguous()
        args = (
            query,
            kv_cache,
            block_table,
            cu_seqlens_q,
            seq_lens,
            max_seqlen_q,
            max_seqlen_k,
            output,
            None,
            layer._k_scale.view(1),
            layer._v_scale.view(1),
            impl.scale,
        )
        kw = dict(k_new=key, v_new=value)
        if not covered("fp8kv_prefill", fp8kv_prefill_blocker(*args, **kw)):
            return False
        if seq_lens_host is not None and self.prefill_host_lens:
            kw["seq_lens_host"] = seq_lens_host
        fp8kv_prefill(*args, **kw, **self.prefill_kw)
        return True


def decode_only(layer_name: str) -> bool:
    """Whether this step has no prefill or extend rows (they need the step's
    new K/V passed to the attention layer)."""
    attn_metadata = get_attention_context(layer_name)[0]
    return attn_metadata is not None and (
        attn_metadata.num_prefills == 0 and attn_metadata.num_extends == 0
    )
