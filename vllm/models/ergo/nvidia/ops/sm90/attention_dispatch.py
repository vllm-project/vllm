# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90a attention dispatch hooks for Ergo global and sliding-window layers.

Supports:
- ERGO_SM90_MIXED_DECODE=1: SM90a paged verify-decode kernel on both
  pure-decode and mixed prefill+decode steps.
- ERGO_SM90_FA3_BF16_PREFILL=1: 100% BF16-Q Hopper FA3 prefill on global
  FP8-KV layers (Triton paged FP8->BF16 gather-dequant + stock FA3 BF16).
- ERGO_SM90_FA3_BF16_SWA_PREFILL=1: 100% BF16-Q Hopper FA3 prefill on
  sliding-window FP8-KV layers.
"""

import functools
import os
from typing import Any, cast

import torch

from vllm.logger import init_logger

from .fa3_bf16_prefill import install_plan_hook, run_fa3_bf16_prefill
from .global_attention import prepare, run_v4

logger = init_logger(__name__)
_MIXED = os.getenv("ERGO_SM90_MIXED_DECODE", "0") == "1"
_FA3_PREFILL = os.getenv("ERGO_SM90_FA3_BF16_PREFILL", "0") == "1"
_FA3_SWA_PREFILL = os.getenv("ERGO_SM90_FA3_BF16_SWA_PREFILL", "0") == "1"


class _PrefillOnlyMeta:
    __slots__ = (
        "_base",
        "num_decode_tokens",
        "num_decodes",
        "decode",
        "num_actual_tokens",
    )

    def __init__(self, base):
        self._base = base
        self.num_decode_tokens = 0
        self.num_decodes = 0
        self.decode = None
        self.num_actual_tokens = base.num_prefill_tokens

    def __getattr__(self, name):
        return getattr(self._base, name)


class _DecodeOnlyMeta:
    __slots__ = (
        "_base",
        "num_prefill_tokens",
        "num_prefills",
        "prefill",
        "num_actual_tokens",
    )

    def __init__(self, base):
        self._base = base
        self.num_prefill_tokens = 0
        self.num_prefills = 0
        self.prefill = None
        self.num_actual_tokens = base.num_decode_tokens

    def __getattr__(self, name):
        return getattr(self._base, name)


def _prefill_fa3_plan(
    impl,
    layer,
    query,
    cache,
    meta,
    output,
    output_scale,
    output_block_scale,
    unquantized_query,
    fi,
    allow_swa=False,
):
    enabled = _FA3_SWA_PREFILL if allow_swa else _FA3_PREFILL
    if (
        not enabled
        or meta is None
        or meta.causal is not True
        or meta.num_prefills <= 0
        or meta.num_prefill_tokens <= 0
        or meta.mm_prefix_query_range_tensor is not None
        or output_scale is not None
        or output_block_scale is not None
        or unquantized_query is not None
    ):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    if not isinstance(meta.prefill, fi.FIPrefill):
        return None
    plan = getattr(meta.prefill.wrapper, "_ergo_fa3_plan", None)
    if plan is None or plan.total_q_tokens != meta.num_prefill_tokens:
        return None
    if allow_swa:
        if impl.window_left < 0 or plan.window_left != impl.window_left:
            return None
    else:
        if impl.window_left != -1 or plan.window_left != -1:
            return None
    if (
        query.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or meta.q_data_type_prefill != torch.bfloat16
        or cache.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or cache.ndim != 4
        or cache.shape[1:] != (1, 64, 256)
        or impl.dcp_world_size != 1
        or impl.logits_soft_cap not in (None, 0.0)
        or impl.sinks is not None
        or impl.alibi_slopes is not None
    ):
        return None
    return plan


def _decode_reason(
    impl,
    layer,
    query,
    cache,
    meta,
    output,
    output_scale,
    output_block_scale,
    unquantized_query,
    fi,
    allow_mixed,
):
    if meta is None:
        return "meta_none"
    if meta.causal is not True:
        return "non_causal"
    if meta.num_decodes <= 0 or meta.num_decode_tokens <= 0:
        return "no_decodes"
    is_mixed = (
        meta.num_prefill_tokens > 0 or meta.num_prefills > 0 or meta.prefill is not None
    )
    if is_mixed and not allow_mixed:
        return "mixed_disabled"
    if not is_mixed and meta.num_actual_tokens != meta.num_decode_tokens:
        return "actual_ne_decode"
    if (
        is_mixed
        and meta.num_actual_tokens != meta.num_decode_tokens + meta.num_prefill_tokens
    ):
        return "actual_ne_sum"
    if (
        meta.mm_prefix_query_range_tensor is not None
        or output_scale is not None
        or output_block_scale is not None
    ):
        return "mm_or_quant_out"
    if not is_mixed and unquantized_query is not None:
        return "unquant_q"
    dec = meta.decode
    if not isinstance(dec, fi.FlashInferTrtllmAPIDecode):
        return "not_trtllm_api"
    if dec.kernel != fi.FlashInferDecodeKernel.XQA:
        return "not_xqa"
    width = dec.q_len_per_req
    allowed_widths = (1, 7, 8, 9) if allow_mixed else (7, 8, 9)
    if width not in allowed_widths:
        return f"width_{width}"
    if dec.q_cu_seq_lens is not None:
        return "ragged_q"
    if dec.dcp_query_start_loc is not None:
        return "dcp"
    b = meta.num_decodes
    if meta.num_decode_tokens != b * width:
        return f"tok_ne_bw_{meta.num_decode_tokens}_{b}x{width}"
    if width == 1:
        if dec.mask is not None:
            return "q1_has_mask"
    else:
        if (
            dec.mask is None
            or dec.mask.dtype != torch.uint16
            or dec.mask.shape != (b, width, 2)
        ):
            return "bad_mask"
    if (
        impl.window_left != -1
        or impl.kv_cache_dtype != "fp8"
        or layer.kv_cache_dtype != "fp8"
        or impl.dcp_world_size != 1
        or impl.num_heads != 8
        or impl.num_kv_heads != 1
        or impl.head_size != 128
        or impl.logits_soft_cap not in (None, 0.0)
        or impl.sinks is not None
        or impl.alibi_slopes is not None
        or impl.kv_sharing_target_layer_name is not None
        or not isinstance(layer._k_scale_float, (int, float))
        or not isinstance(layer._v_scale_float, (int, float))
        or impl.scale <= 0
        or layer._k_scale_float <= 0
    ):
        return "layer_cfg"
    if (
        not query.is_cuda
        or query.dtype not in (torch.bfloat16, torch.float16)
        or meta.q_data_type_decode != query.dtype
        or output.dtype != query.dtype
        or cache.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or cache.ndim != 4
        or cache.shape[1:] != (1, 64, 256)
        or cache.stride(-1) != 1
        or cache.stride(2) % 16
        or cache.stride(0) % 16
        or cache.data_ptr() % 16
    ):
        return "tensor_cfg"
    for t in (query, output):
        if (
            t.ndim != 3
            or t.shape[0] < b * width
            or t.shape[1:] != (8, 128)
            or t.stride()[1:] != (128, 1)
            or t.stride(0) < 1024
        ):
            return "qo_stride"
    bt, lens = dec.block_tables, dec.seq_lens
    if not (
        bt.dtype == torch.int32
        and bt.ndim == 2
        and bt.shape[0] == b
        and bt.stride(1) == 1
        and lens.dtype == torch.int32
        and lens.shape == (b,)
        and lens.stride(0) == 1
        and query.device == cache.device == output.device == bt.device == lens.device
    ):
        return "bt_lens"
    return "mixed_ok" if is_mixed else "pure_ok"


class _SM90GlobalForward:
    _ergo_sm90: bool = True

    def __init__(self, impl: Any, fi: Any) -> None:
        self._impl = impl
        self._fi = fi
        self._original = impl.forward
        functools.update_wrapper(self, self._original)

    def __call__(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
        unquantized_query=None,
    ):
        impl = self._impl
        fi = self._fi
        original = self._original
        meta = attn_metadata
        status = _decode_reason(
            impl,
            layer,
            query,
            kv_cache,
            meta,
            output,
            output_scale,
            output_block_scale,
            unquantized_query,
            fi,
            _MIXED,
        )

        # Case 1: Pure prefill with eligible FA3 BF16 plan
        if status == "no_decodes" and _FA3_PREFILL:
            plan = _prefill_fa3_plan(
                impl,
                layer,
                query,
                kv_cache,
                meta,
                output,
                output_scale,
                output_block_scale,
                unquantized_query,
                fi,
            )
            if plan is not None:
                np_tok = meta.num_prefill_tokens
                run_fa3_bf16_prefill(
                    query[:np_tok],
                    kv_cache,
                    plan,
                    impl.scale,
                    layer._k_scale_float,
                    layer._v_scale_float,
                    output[:np_tok],
                )
                return output

        if status not in ("pure_ok", "mixed_ok"):
            return original(
                layer,
                query,
                key,
                value,
                kv_cache,
                meta,
                output,
                output_scale=output_scale,
                output_block_scale=output_block_scale,
                unquantized_query=unquantized_query,
            )

        # Case 2: Decode slice via SM90a v4 kernel
        dec = meta.decode
        b, width = meta.num_decodes, dec.q_len_per_req
        shape = (b, width, 8, 128)
        k, v = kv_cache.split(128, dim=-1)
        q_view = torch.as_strided(
            query,
            shape,
            (
                width * query.stride(0),
                query.stride(0),
                query.stride(1),
                query.stride(2),
            ),
        )
        o_view = torch.as_strided(
            output,
            shape,
            (
                width * output.stride(0),
                output.stride(0),
                output.stride(1),
                output.stride(2),
            ),
        )
        run_v4(
            q_view,
            k,
            v,
            dec.block_tables,
            dec.seq_lens,
            impl.scale,
            layer._k_scale_float,
            layer._v_scale_float,
            out=o_view,
        )

        if status == "mixed_ok":
            nd = meta.num_decode_tokens
            np_tok = meta.num_prefill_tokens
            p_q = query[nd : nd + np_tok]
            p_o = output[nd : nd + np_tok]
            plan = _prefill_fa3_plan(
                impl,
                layer,
                p_q,
                kv_cache,
                meta,
                p_o,
                output_scale,
                output_block_scale,
                unquantized_query,
                fi,
            )
            if plan is not None:
                run_fa3_bf16_prefill(
                    p_q,
                    kv_cache,
                    plan,
                    impl.scale,
                    layer._k_scale_float,
                    layer._v_scale_float,
                    p_o,
                )
            else:
                p_meta = _PrefillOnlyMeta(meta)
                p_uq = (
                    unquantized_query[nd : nd + np_tok]
                    if unquantized_query is not None
                    else None
                )
                p_k = key[nd : nd + np_tok] if key is not None else None
                p_v = value[nd : nd + np_tok] if value is not None else None
                original(
                    layer,
                    p_q,
                    p_k,
                    p_v,
                    kv_cache,
                    p_meta,
                    p_o,
                    output_scale=output_scale,
                    output_block_scale=output_block_scale,
                    unquantized_query=p_uq,
                )

        return output


def attach(ergo):
    """Attach at the end of ErgoAttention.__init__, before graph capture."""
    if ergo.rotary_emb is not None:
        return False
    layer = ergo.attn
    if (
        layer.kv_cache_dtype != "fp8"
        or ergo.fp8_query
        or layer.query_quant is not None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
    ):
        return False
    from vllm.v1.attention.backends import flashinfer as fi

    impl = layer.impl
    if (
        not isinstance(impl, fi.FlashInferImpl)
        or impl.kv_cache_dtype != "fp8"
        or impl.window_left != -1
        or (impl.num_heads, impl.num_kv_heads, impl.head_size) != (8, 1, 128)
    ):
        return False
    if getattr(impl.forward, "_ergo_sm90", False):
        return True
    try:
        prepare()
        if _FA3_PREFILL:
            install_plan_hook()
    except (OSError, ImportError, RuntimeError) as exc:
        logger.warning("SM90 verify/FA3 setup failed; retaining FlashInfer: %s", exc)
        return False
    cast(Any, impl).forward = _SM90GlobalForward(impl, fi)
    logger.info_once(
        "Enabled SM90 global attention dispatch (mixed=%s, fa3_bf16_prefill=%s)",
        _MIXED,
        _FA3_PREFILL,
    )
    logger.debug("Enabled SM90 verify+FA3-BF16 for %s", layer.layer_name)
    return True


class _SM90SwaPrefillForward:
    _ergo_sm90_swa_prefill: bool = True

    def __init__(self, impl: Any, fi: Any) -> None:
        self._impl = impl
        self._fi = fi
        self._original = impl.forward
        functools.update_wrapper(self, self._original)

    def __call__(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
        unquantized_query=None,
    ):
        impl = self._impl
        fi = self._fi
        original = self._original
        meta = attn_metadata
        if meta is None or meta.num_prefill_tokens <= 0 or meta.num_prefills <= 0:
            return original(
                layer,
                query,
                key,
                value,
                kv_cache,
                meta,
                output,
                output_scale=output_scale,
                output_block_scale=output_block_scale,
                unquantized_query=unquantized_query,
            )

        nd = meta.num_decode_tokens
        np_tok = meta.num_prefill_tokens
        if nd == 0:
            p_q = query[:np_tok]
            p_o = output[:np_tok]
        else:
            if meta.num_actual_tokens != nd + np_tok:
                return original(
                    layer,
                    query,
                    key,
                    value,
                    kv_cache,
                    meta,
                    output,
                    output_scale=output_scale,
                    output_block_scale=output_block_scale,
                    unquantized_query=unquantized_query,
                )
            p_q = query[nd : nd + np_tok]
            p_o = output[nd : nd + np_tok]

        plan = _prefill_fa3_plan(
            impl,
            layer,
            p_q,
            kv_cache,
            meta,
            p_o,
            output_scale,
            output_block_scale,
            unquantized_query,
            fi,
            allow_swa=True,
        )
        if plan is None:
            return original(
                layer,
                query,
                key,
                value,
                kv_cache,
                meta,
                output,
                output_scale=output_scale,
                output_block_scale=output_block_scale,
                unquantized_query=unquantized_query,
            )

        if nd > 0:
            d_meta = _DecodeOnlyMeta(meta)
            d_k = key[:nd] if key is not None else None
            d_v = value[:nd] if value is not None else None
            original(
                layer,
                query[:nd],
                d_k,
                d_v,
                kv_cache,
                d_meta,
                output[:nd],
                output_scale=output_scale,
                output_block_scale=output_block_scale,
                unquantized_query=None,
            )

        run_fa3_bf16_prefill(
            p_q,
            kv_cache,
            plan,
            impl.scale,
            layer._k_scale_float,
            layer._v_scale_float,
            p_o,
        )
        return output


def attach_swa_prefill(ergo):
    """Attach 100% BF16-Q Hopper FA3 prefill hook to SWA layers."""
    if not _FA3_SWA_PREFILL:
        return False
    layer = ergo.attn
    if (
        layer.kv_cache_dtype != "fp8"
        or ergo.fp8_query
        or layer.query_quant is not None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
    ):
        return False
    from vllm.v1.attention.backends import flashinfer as fi

    impl = layer.impl
    if (
        not isinstance(impl, fi.FlashInferImpl)
        or impl.kv_cache_dtype != "fp8"
        or impl.window_left < 0
        or (impl.num_heads, impl.num_kv_heads, impl.head_size) != (8, 1, 128)
    ):
        return False
    if getattr(impl.forward, "_ergo_sm90_swa_prefill", False):
        return True
    try:
        install_plan_hook()
    except (OSError, ImportError, RuntimeError) as exc:
        logger.warning("SM90 SWA FA3-BF16 setup failed; retaining FlashInfer: %s", exc)
        return False
    cast(Any, impl).forward = _SM90SwaPrefillForward(impl, fi)
    logger.info_once(
        "Enabled SM90 SWA FA3-BF16 prefill (window_left=%d)",
        impl.window_left,
    )
    logger.debug(
        "Enabled SM90 SWA FA3-BF16 prefill for %s (window_left=%d)",
        layer.layer_name,
        impl.window_left,
    )
    return True
