# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV-cache views and the scheduled (verify, prefill) attention calls shared
by the ZAYA attention paths."""

import importlib.util
from typing import TYPE_CHECKING, Any

import torch

from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import (
    get_attention_context,
    unified_attention_with_output,
    unified_kv_cache_update,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.v1.kv_cache_interface import is_quantized_kv_cache

# The ROCm paths (vllm/models/zaya/amd); checked once, not per layer per step
_IS_ROCM = current_platform.is_rocm()
_HAS_SM100_FA4_COMBINE = (
    not _IS_ROCM
    and current_platform.is_cuda()
    and current_platform.is_device_capability_family(100)
    and importlib.util.find_spec("cutlass") is not None
    and importlib.util.find_spec("cutlass.cute") is not None
)

if TYPE_CHECKING:
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

    from .attention import ZayaAttention

logger = init_logger(__name__)


def _quantize_query(attn: Attention, query: torch.Tensor) -> torch.Tensor:
    """Queries for a quantized KV cache, as `Attention.forward` makes them."""
    if attn.query_quant is not None and attn.impl.supports_quant_query_input:
        shape = query.shape
        # The quant kernel reads rows densely; q is a strided view of q/k/v
        flat = query.reshape(shape[0], -1).contiguous()
        query = attn.query_quant(flat, attn._q_scale)[0].view(shape)
    return query


def _flash_attn(**kwargs):
    """`flash_attn_varlen_func`, except that an FA4 call with per-request KV
    splits (`seqlen_k_per_split`, `scheduler_metadata`), which the wrapper does
    not pass on, goes to FA4 directly."""
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    split = "seqlen_k_per_split" in kwargs or "scheduler_metadata" in kwargs
    if kwargs["fa_version"] != 4 or not split:
        kwargs.pop("seqlen_k_per_split", None)
        return flash_attn_varlen_func(**kwargs)
    from vllm.vllm_flash_attn.cute.interface import TensorwiseScales, _flash_attn_fwd

    del kwargs["fa_version"]
    fp8 = kwargs["v"].dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    raw_descales = [
        kwargs.pop(n, None) for n in ("q_descale", "k_descale", "v_descale")
    ]
    kv_shared = raw_descales[1] is not None and raw_descales[1] is raw_descales[2]
    descales = [
        # As the wrapper: descales for FP8 inputs only, unit stride over heads
        None
        if (t is None or not fp8)
        else (
            t.clone(memory_format=torch.contiguous_format)
            if t.ndim == 2 and t.stride(1) != 1
            else t
        )
        for t in raw_descales
    ]
    if kv_shared:
        descales[2] = descales[1]
    scales = (
        TensorwiseScales(*descales) if any(t is not None for t in descales) else None
    )
    return_lse = kwargs.pop("return_softmax_lse", False)
    out, lse, *_ = _flash_attn_fwd(
        page_table=kwargs.pop("block_table"),
        return_lse=return_lse,
        scales=scales,
        **kwargs,
    )
    return (out, lse) if return_lse else out


def _fused_kv_cache(attention: "ZayaAttention") -> tuple[torch.Tensor, ...] | None:
    """`cca_qkv`'s `kv_cache` for the attention layer, None without a slot
    mapping (then the attention stores its keys and values itself)."""
    _, layer, key_cache, value_cache, _ = _paged_cache(attention)
    slot_mapping = get_attention_context(attention.attn.layer_name)[3]
    if slot_mapping is None:
        return None
    return key_cache, value_cache, layer._k_scale, layer._v_scale, slot_mapping


def _paged_cache(attention: "ZayaAttention"):
    """The layer's metadata, layer, key and value caches and FA4 descales."""
    metadata, layer, kv_cache, _ = get_attention_context(attention.attn.layer_name)
    # The request count only sizes FP8 descales (AR layers have no canvas)
    canvas = attention.canvas
    num_reqs = canvas.num_reqs if canvas is not None else 0
    key_cache, value_cache, descales = _cache_views(
        attention, layer, kv_cache, num_reqs
    )
    return metadata, layer, key_cache, value_cache, descales


def _cache_views(attention: "ZayaAttention", layer, kv_cache, num_reqs: int):
    """Key and value cache views of `kv_cache` and FA4 descales for `num_reqs`
    requests (shared with the joint pass's warm-up, `_warm_joint_fa4`)."""
    impl = layer.impl
    if _IS_ROCM:
        from ..amd.rocm import split_kv_cache

        key_cache, value_cache = split_kv_cache(kv_cache, layer.head_size)
    else:
        key_cache, value_cache = kv_cache.transpose(1, 2).split(layer.head_size, dim=-1)
    descales = {}
    if is_quantized_kv_cache(layer.kv_cache_dtype):
        fp8 = current_platform.fp8_dtype()
        key_cache, value_cache = key_cache.view(fp8), value_cache.view(fp8)
        shape = (num_reqs, attention.num_kv_heads)
        descales = dict(
            q_descale=impl._descale(layer._q_scale, layer._q_scale_float, shape),
            k_descale=impl._descale(layer._k_scale, layer._k_scale_float, shape),
            v_descale=impl._descale(layer._v_scale, layer._v_scale_float, shape),
        )
    return key_cache, value_cache, descales


# From this many requests, the joint pass splits each request's keys into
# chunks of _SPLIT_KV_TOKENS (FA4 sizes the splits per request on the device,
# so it holds in CUDA graphs). Mixed steps split at the same fixed positions
# (`_fa4_step_args`, `single_forward_attention._unified_attention`). A chunk
# holds whole FA4 key tiles: 128 keys on SM100, 96 or 192 with the FP8 KV cache
# that FA4 serves on SM90.
_SPLIT_MIN_REQS = 32
_SPLIT_KV_TOKENS = (
    4608
    if current_platform.is_cuda() and current_platform.is_device_capability_family(90)
    else 4096
)


# Paths that have taken the split, each logged once (warm-up normally covers
# them; one first logged after start-up is a first-use compile in serving)
_SPLIT_LOGGED: set[str] = set()


def _joint_splits(num_reqs: int, max_model_len: int, path: str) -> dict:
    if num_reqs < _SPLIT_MIN_REQS:
        return {}
    if path not in _SPLIT_LOGGED:
        _SPLIT_LOGGED.add(path)
        logger.info(
            "ZAYA: per-request KV splits engaged in the %s (%d requests, "
            "keys up to %d)",
            path,
            num_reqs,
            max_model_len,
        )
    return {
        "num_splits": triton.cdiv(max_model_len, _SPLIT_KV_TOKENS),
        "seqlen_k_per_split": _SPLIT_KV_TOKENS,
    }


# Scheduled rows of an eager (piecewise) step split each request's keys like the
# joint pass, up to this many rows (0 turns the split off)
_MIXED_SPLIT_MAX_TOKENS = 4096
# The last step's FA4 arguments; every layer of a step shares one metadata object
_FA4_STEP: list = [None, None]


def _fa4_step_args(metadata) -> tuple[int, int, dict[str, Any]]:
    """FA4 arguments of a step's scheduled rows, built once per step."""
    if _FA4_STEP[0] is not metadata:
        n = metadata.num_actual_tokens
        num_reqs = metadata.query_start_loc.shape[0] - 1
        args = dict(
            cu_seqlens_q=metadata.query_start_loc,
            max_seqlen_q=metadata.max_query_len,
            seqused_k=metadata.seq_lens,
            max_seqlen_k=metadata.max_seq_len,
            block_table=metadata.block_table,
        )
        if n <= _MIXED_SPLIT_MAX_TOKENS:
            args.update(
                _joint_splits(num_reqs, metadata.max_seq_len, "mixed-step forward")
            )
        # Holding the metadata keeps its id from being reused by a later step
        _FA4_STEP[0] = metadata
        _FA4_STEP[1] = (n, num_reqs, args)
    return _FA4_STEP[1]


def _direct_fa4(attention: "ZayaAttention") -> bool:
    """Whether the scheduled rows can call FA4 here, skipping the backend's
    per-call preamble: plain causal decoder attention, no window, sinks or
    softcap. Fixed per layer."""
    if attention._direct_fa4 is None:
        attn = attention.attn
        impl = attn.impl
        attention._direct_fa4 = (
            getattr(impl, "vllm_flash_attn_version", None) == 4
            and getattr(impl, "dcp_world_size", 1) == 1
            and tuple(getattr(impl, "sliding_window", ())) == (-1, -1)
            and getattr(impl, "alibi_slopes", 0) is None
            and getattr(impl, "sinks", 0) is None
            and not getattr(impl, "logits_soft_cap", 1)
            and not attn.attn_backend.forward_includes_kv_cache_update
        )
    return attention._direct_fa4


def _kv_views(attention: "ZayaAttention", kv_cache: torch.Tensor):
    """The layer's key and value cache views, made once per cache tensor."""
    views = attention._kv_views
    if views is None or views[0] is not kv_cache:
        impl = attention.attn.impl
        if _IS_ROCM:
            from ..amd.rocm import split_kv_cache

            key_cache, value_cache = split_kv_cache(kv_cache, impl.head_size)
        else:
            key_cache, value_cache = kv_cache.transpose(1, 2).split(impl.head_size, -1)
        if is_quantized_kv_cache(impl.kv_cache_dtype):
            fp8 = current_platform.fp8_dtype()
            key_cache, value_cache = key_cache.view(fp8), value_cache.view(fp8)
        views = attention._kv_views = (kv_cache, key_cache, value_cache)
    return views[1], views[2]


def _scheduled_attention(
    attention: "ZayaAttention",
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """The usual attention of the scheduled rows, written into `output`."""
    kv_stored = getattr(attention.qkv_proj, "_kv_stored", False)
    if kv_stored:
        attention.qkv_proj._kv_stored = False
    attn = attention.attn
    if _direct_fa4(attention):
        metadata, _layer, kv_cache, slot_mapping = get_attention_context(
            attn.layer_name
        )
        if (
            metadata is not None
            and metadata.causal is True
            and metadata.mm_prefix_query_range_tensor is None
            and metadata.rswa_prefix_lens is None
        ):
            _scheduled_fa4(
                attention,
                query,
                key,
                value,
                output,
                metadata,
                kv_cache,
                None if kv_stored else slot_mapping,
            )
            return
    query = _quantize_query(attn, query)
    query, key, value, output = (
        x.unflatten(1, (-1, attention.head_dim)) for x in (query, key, value, output)
    )
    dep = None
    if not kv_stored and not attn.attn_backend.forward_includes_kv_cache_update:
        dep = unified_kv_cache_update(key, value, attn.layer_name)
    unified_attention_with_output(
        query, key, value, output, attn.layer_name, kv_cache_dummy_dep=dep
    )


def _use_tf_trtllm_verify(
    attention: "ZayaAttention",
    metadata,
    num_reqs: int,
    key_cache: torch.Tensor,
    query: torch.Tensor,
    output: torch.Tensor,
    has_descales: bool,
) -> bool:
    """Whether `_scheduled_fa4` can run TF pure-decode verify on FlashInfer's
    BF16 trtllm-gen decode kernel (capped at <= 32 reqs to stay in MultiCtasKv).
    """
    if (
        has_descales
        or _IS_ROCM
        or not current_platform.is_device_capability_family(100)
    ):
        return False
    canvas = attention.canvas
    if canvas is None or not canvas.trtllm_bf16:
        return False
    max_reqs = min(32, canvas.trtllm_bf16_max_reqs)
    if not (0 < num_reqs <= max_reqs):
        return False
    if metadata.causal is not True or not (1 <= metadata.max_query_len <= 32):
        return False
    if getattr(metadata, "num_prefills", 0) != 0:
        return False
    if getattr(metadata, "num_prefill_reqs", 0) != 0:
        return False
    attn_metadata = get_forward_context().attn_metadata
    if isinstance(attn_metadata, dict):
        cca_meta = attn_metadata.get(attention.qkv_proj.prefix)
        if cca_meta is not None and getattr(cca_meta, "num_prefills", 0) != 0:
            return False
    return (
        key_cache.dtype == torch.bfloat16
        and query.dtype == torch.bfloat16
        and output.dtype == torch.bfloat16
    )


def _scheduled_trtllm_verify(
    attention: "ZayaAttention",
    query: torch.Tensor,
    output: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    metadata,
    n: int,
    num_reqs: int,
) -> None:
    """Causal pure-decode verify rows via FlashInfer's trtllm-gen decode kernel."""
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache

    from .common import _PDL
    from .single_forward_attention import _ensure_trtllm_buffers

    attn = attention.attn
    impl = attn.impl
    head_dim = attention.head_dim
    q = query[:n].unflatten(1, (-1, head_dim))
    out = output[:n].unflatten(1, (-1, head_dim))
    ws, counter = _ensure_trtllm_buffers(q.device, q.shape[0], q.shape[1])
    canvas = attention.canvas
    max_kv_cap = metadata.block_table.shape[1] * key_cache.shape[1]
    max_seq_len = min(
        max(metadata.max_seq_len, canvas.max_model_len if canvas is not None else 0),
        max_kv_cap,
    )
    trtllm_batch_decode_with_kv_cache(
        query=q,
        kv_cache=(key_cache, value_cache),
        workspace_buffer=ws,
        block_tables=metadata.block_table[:num_reqs],
        seq_lens=metadata.seq_lens[:num_reqs],
        max_seq_len=max_seq_len,
        bmm1_scale=attn._q_scale_float * attn._k_scale_float * impl.scale,
        bmm2_scale=attn._v_scale_float,
        out=out,
        kv_layout="NHD",
        enable_pdl=_PDL,
        q_len_per_req=None,
        max_q_len=metadata.max_query_len,
        cum_seq_lens_q=metadata.query_start_loc[: num_reqs + 1],
        return_lse=False,
        multi_ctas_kv_counter_buffer=counter,
    )


def _scheduled_fa4(
    attention: "ZayaAttention",
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    metadata,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor | None,
) -> None:
    """`_scheduled_attention` through FA4 directly, as the FlashAttention backend
    would call it for these rows, plus the joint pass's per-request KV splits
    up to `_MIXED_SPLIT_MAX_TOKENS` rows."""
    attn = attention.attn
    # The FlashAttention backend, which ZAYA1's drafting serving selects
    impl: FlashAttentionImpl = attn.impl  # type: ignore[assignment]
    head_dim = attention.head_dim
    if slot_mapping is not None:
        impl.do_kv_cache_update(
            attn,
            key.unflatten(1, (-1, head_dim)),
            value.unflatten(1, (-1, head_dim)),
            kv_cache,
            slot_mapping,
        )
    key_cache, value_cache = _kv_views(attention, kv_cache)
    n, num_reqs, args = _fa4_step_args(metadata)
    quant_kv = is_quantized_kv_cache(impl.kv_cache_dtype)
    if _use_tf_trtllm_verify(
        attention, metadata, num_reqs, key_cache, query, output, quant_kv
    ):
        _scheduled_trtllm_verify(
            attention, query, output, key_cache, value_cache, metadata, n, num_reqs
        )
        return
    if (
        _HAS_SM100_FA4_COMBINE
        and not quant_kv
        and 33 <= num_reqs <= 512
        and metadata.causal is True
        and 1 <= metadata.max_query_len <= 16
        and getattr(metadata, "num_prefills", 0) == 0
        and getattr(metadata, "num_prefill_reqs", 0) == 0
        and head_dim == 128
        and attention.num_q_heads == 8
        and attention.num_kv_heads == 2
        and key_cache.shape[1] in (32, 64)
        and query.dtype == torch.bfloat16
        and key_cache.dtype == torch.bfloat16
        and output.dtype == torch.bfloat16
    ):
        from .common import _PDL
        from .cutedsl_highb_decode_attn import launch_highb_tf_verify_tensors

        attn_metadata = get_forward_context().attn_metadata
        cca_meta = (
            attn_metadata.get(attention.qkv_proj.prefix)
            if isinstance(attn_metadata, dict)
            else None
        )
        if cca_meta is None or getattr(cca_meta, "num_prefills", 0) == 0:
            q = query[:n].unflatten(1, (-1, head_dim))
            out = output[:n].unflatten(1, (-1, head_dim))
            if launch_highb_tf_verify_tensors(
                q,
                key_cache,
                value_cache,
                args["block_table"],
                args["seqused_k"],
                args["cu_seqlens_q"],
                out,
                scale=impl.scale,
                num_reqs=num_reqs,
                enable_pdl=_PDL,
            ):
                return
    _flash_attn(
        q=_quantize_query(attn, query[:n]).unflatten(1, (-1, head_dim)),
        k=key_cache,
        v=value_cache,
        out=output[:n].unflatten(1, (-1, head_dim)),
        softmax_scale=impl.scale,
        causal=True,
        fa_version=4,
        **args,
        **_scheduled_descales(attn, num_reqs),
    )


def _scheduled_descales(attn: Attention, num_reqs: int) -> dict[str, Any]:
    """`_scheduled_fa4`'s FA4 descales for `num_reqs` requests (FP8 KV only)."""
    impl: FlashAttentionImpl = attn.impl  # type: ignore[assignment]
    if not is_quantized_kv_cache(impl.kv_cache_dtype):
        return {}
    shape = (num_reqs, impl.num_kv_heads)
    return dict(
        q_descale=impl._descale(attn._q_scale, attn._q_scale_float, shape)
        if impl.supports_quant_query_input
        else None,
        k_descale=impl._descale(attn._k_scale, attn._k_scale_float, shape),
        v_descale=impl._descale(attn._v_scale, attn._v_scale_float, shape),
    )


def _warm_scheduled_fa4(
    attention: "ZayaAttention", max_model_len: int, dtype: torch.dtype
) -> None:
    """Run `_scheduled_fa4`'s split call for `_SPLIT_MIN_REQS` requests at each
    power-of-two query length up to `_MIXED_SPLIT_MAX_TOKENS // _SPLIT_MIN_REQS`
    rows, with keys in one split and up to `max_model_len`, on the layer's cache
    (keys read, nothing written). FA4 picks the kernel by the longest query and by
    one split or several, so the steps that split their keys (`_fa4_step_args`)
    then find every kernel compiled. Calls that share a kernel only run it."""
    attn = attention.attn
    key_cache, value_cache = _kv_views(attention, attn.kv_cache)
    num_reqs, device = _SPLIT_MIN_REQS, key_cache.device
    pages = triton.cdiv(max_model_len, key_cache.shape[1])
    max_rows = min(_MIXED_SPLIT_MAX_TOKENS // num_reqs, max_model_len)
    key_lens = sorted({min(_SPLIT_KV_TOKENS, max_model_len), max_model_len})
    for rows in (1 << i for i in range(max_rows.bit_length())):
        query = torch.zeros(
            num_reqs * rows,
            attention.num_q_heads * attention.head_dim,
            dtype=dtype,
            device=device,
        )
        for max_seqlen_k in key_lens:
            _flash_attn(
                q=_quantize_query(attn, query).unflatten(1, (-1, attention.head_dim)),
                k=key_cache,
                v=value_cache,
                out=torch.empty_like(query).unflatten(1, (-1, attention.head_dim)),
                softmax_scale=attn.impl.scale,
                causal=True,
                fa_version=4,
                cu_seqlens_q=torch.arange(
                    0, (num_reqs + 1) * rows, rows, dtype=torch.int32, device=device
                ),
                max_seqlen_q=rows,
                seqused_k=torch.full(
                    (num_reqs,), rows, dtype=torch.int32, device=device
                ),
                max_seqlen_k=max_seqlen_k,
                block_table=torch.zeros(
                    num_reqs, pages, dtype=torch.int32, device=device
                ),
                **_joint_splits(num_reqs, max_seqlen_k, "mixed-step forward"),
                **_scheduled_descales(attn, num_reqs),
            )
