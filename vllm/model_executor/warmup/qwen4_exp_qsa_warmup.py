# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Connect loaded Qwen4Exp QSA modules to their kernel-owned warmup."""

import sys
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def _warmup_amd_qwen4_exp(worker: "Worker") -> None:
    """Warm AMD ROCm Qwen4Exp QSA, PLE, and Mamba checkpoint Triton kernels."""
    qsa_module = sys.modules.get("vllm.models.qwen4_exp.amd.qsa_indexer")
    attn_module = sys.modules.get("vllm.models.qwen4_exp.amd.qsa")
    ple_module = sys.modules.get("vllm.models.qwen4_exp.amd.ple_layer")
    if qsa_module is None and attn_module is None and ple_module is None:
        return

    runner = worker.model_runner
    kv_groups = runner.kv_cache_config.kv_cache_groups

    def block_table_for(prefix: str) -> torch.Tensor | None:
        for i, group in enumerate(kv_groups):
            if prefix in group.layer_names:
                return runner.block_tables.input_block_tables[i]
        return None

    modules_to_scan = [worker.get_model()]
    speculator = getattr(runner, "speculator", None)
    spec_model = getattr(speculator, "model", None) if speculator is not None else None
    if spec_model is not None and isinstance(spec_model, torch.nn.Module):
        modules_to_scan.append(spec_model)

    seen_indexers: set[tuple] = set()
    seen_attns: set[tuple] = set()
    seen_ples: set[tuple] = set()
    seen_gdn_ckpts: set[tuple] = set()
    query_dtype = worker.vllm_config.model_config.dtype
    prefix_caching = bool(worker.vllm_config.cache_config.enable_prefix_caching)

    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.models.qwen4_exp.amd.ops.qsa import (
        warmup_amd_qsa_mqa_paged,
        warmup_amd_qsa_sparse_paged_attention,
    )

    dim_first = is_conv_state_dim_first()
    for root_mod in modules_to_scan:
        for layer in root_mod.modules():
            if qsa_module is not None and isinstance(layer, qsa_module.QSAIndexer):
                k_cache = layer.compressed_key_cache.kv_cache
                bt = block_table_for(layer.compressed_key_cache.prefix)
                if k_cache.numel() == 0 or bt is None:
                    continue
                key = (
                    tuple(k_cache.shape),
                    tuple(k_cache.stride()),
                    k_cache.dtype,
                    tuple(bt.shape),
                    layer.index_n_heads,
                    layer.index_head_dim,
                    layer.compress_ratio,
                )
                if key not in seen_indexers:
                    seen_indexers.add(key)
                    profiles = warmup_amd_qsa_mqa_paged(
                        k_cache,
                        bt,
                        num_heads=layer.index_n_heads,
                        head_dim=layer.index_head_dim,
                        compress_ratio=layer.compress_ratio,
                    )
                    logger.info(
                        "Warmed up AMD Qwen4Exp QSA indexer kernels: %s.", profiles
                    )
            elif attn_module is not None and isinstance(
                layer, attn_module.Qwen4ExpQSAAttention
            ):
                kv_cache = layer.kv_cache
                bt = block_table_for(layer.layer_name)
                if kv_cache.numel() == 0 or bt is None:
                    continue
                idx = getattr(layer, "indexer", None)
                if idx is None:
                    continue
                key = (
                    tuple(kv_cache.shape),
                    tuple(kv_cache.stride()),
                    kv_cache.dtype,
                    layer.kv_cache_dtype,
                    tuple(bt.shape),
                    layer.num_heads,
                    idx.token_topk,
                    idx.compress_ratio,
                )
                if key not in seen_attns:
                    seen_attns.add(key)
                    profiles = warmup_amd_qsa_sparse_paged_attention(
                        kv_cache,
                        bt,
                        num_query_heads=layer.num_heads,
                        token_topk=idx.token_topk,
                        compress_ratio=idx.compress_ratio,
                        query_dtype=query_dtype,
                        kv_cache_dtype=layer.kv_cache_dtype,
                    )
                    logger.info(
                        "Warmed up AMD Qwen4Exp QSA sparse attention kernels: %s.",
                        profiles,
                    )
            elif ple_module is not None and isinstance(
                layer, ple_module.Qwen4ExpPLELayer
            ):
                raw_conv = layer.kv_cache[0] if layer.kv_cache else torch.tensor([])
                if raw_conv.numel() == 0 or not hasattr(layer, "conv1d"):
                    continue
                conv_state = raw_conv if dim_first else raw_conv.transpose(-1, -2)
                state_capacity = int(layer.conv_state_len) + int(layer.num_spec_tokens)
                if state_capacity > 0 and conv_state.size(-1) >= state_capacity:
                    conv_state = conv_state[..., -state_capacity:]
                conv_w = layer.conv1d.weight.squeeze(1).to(dtype=query_dtype)
                key = (
                    tuple(conv_state.shape[1:]),
                    tuple(conv_state.stride()[1:]),
                    conv_state.dtype,
                    layer.short_conv_dilation,
                    runner.decode_query_len,
                )
                if key not in seen_ples:
                    seen_ples.add(key)
                    _warmup_amd_ple_and_checkpoint(
                        layer,
                        conv_state,
                        conv_w,
                        dim_first=dim_first,
                        query_dtype=query_dtype,
                        decode_query_len=runner.decode_query_len,
                        prefix_caching=prefix_caching,
                    )
            elif prefix_caching and isinstance(layer, QwenGatedDeltaNetAttention):
                kv_cache = getattr(layer, "kv_cache", ())
                if not isinstance(kv_cache, tuple) or len(kv_cache) < 2:
                    continue
                raw_conv, ssm_state = kv_cache[0], kv_cache[1]
                if raw_conv.numel() == 0 or ssm_state.numel() == 0:
                    continue
                conv_state = raw_conv if dim_first else raw_conv.transpose(-1, -2)
                exporter = getattr(layer, "_checkpoint_exporter", None)
                ckpt_state_len = (
                    exporter.state_len
                    if exporter is not None and exporter.state_len is not None
                    else conv_state.shape[-1]
                )
                key = (
                    tuple(conv_state.shape[1:]),
                    tuple(conv_state.stride()[1:]),
                    conv_state.dtype,
                    ckpt_state_len,
                    tuple(ssm_state.shape[1:]),
                    tuple(ssm_state.stride()[1:]),
                    ssm_state.dtype,
                    bool(getattr(layer, "use_replayssm", False)),
                )
                if key not in seen_gdn_ckpts:
                    seen_gdn_ckpts.add(key)
                    _warmup_mamba_checkpoint_kernel(
                        conv_state=conv_state,
                        state_len=int(ckpt_state_len),
                        ssm_state=ssm_state,
                        raw_qkv_dtype=query_dtype,
                        use_replayssm=bool(getattr(layer, "use_replayssm", False)),
                        tracker_state=(
                            kv_cache[-1]
                            if getattr(layer, "use_replayssm", False)
                            else None
                        ),
                    )


def _warmup_amd_ple_and_checkpoint(
    layer: torch.nn.Module,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    *,
    dim_first: bool,
    query_dtype: torch.dtype,
    decode_query_len: int,
    prefix_caching: bool,
) -> None:
    """Compile-only Triton warmup for PLE short-conv and its checkpoint kernel."""
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        TritonWarmupTensor,
        triton_ptr_range,
    )
    from vllm.models.qwen4_exp.common.ops.ple import (
        _ple_conv_kernel,
        _ple_conv_writeback_kernel,
    )
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    del dim_first  # exact strides come directly from canonicalized conv_state
    width = int(conv_state.shape[1])
    kernel_size = int(conv_w.shape[1])
    dilation = int(getattr(layer, "short_conv_dilation", 1))
    state_len = (kernel_size - 1) * dilation
    use_sp = bool(getattr(layer, "use_sequence_parallel", False))
    fuse_residual = not use_sp
    launch_pdl = current_platform.is_arch_support_pdl()
    state_bs, state_cs, state_ws = conv_state.stride()
    exporter = getattr(layer, "_checkpoint_exporter", None)
    ckpt_state_len = int(
        exporter.state_len
        if exporter is not None and exporter.state_len is not None
        else conv_state.shape[2]
    )

    state_ptr = TritonWarmupTensor(
        conv_state.dtype,
        shape=tuple(conv_state.shape),
        strides=tuple(conv_state.stride()),
        ptr_range_bytes=triton_ptr_range(conv_state),
    )
    w_ptr = TritonWarmupTensor(
        conv_w.dtype,
        shape=tuple(conv_w.shape),
        strides=tuple(conv_w.stride()),
        ptr_range_bytes=triton_ptr_range(conv_w),
    )
    x_ptr = TritonWarmupTensor(query_dtype, shape=(16, width))
    res_ptr = TritonWarmupTensor(query_dtype, shape=(16, width))
    outer_ptr = (
        TritonWarmupTensor(query_dtype, shape=(16, width)) if fuse_residual else None
    )
    i32_ptr = TritonWarmupTensor(torch.int32, shape=(16,))
    i64_ptr = TritonWarmupTensor(torch.int64, shape=(16,))
    bool_ptr = TritonWarmupTensor(torch.bool, shape=(16,))

    modes: list[tuple[str, int, tuple[bool, ...], int]] = [
        ("prefill", 1, (True,), 4),
        ("decode", 1, (False, True), 8),
    ]
    if decode_query_len > 1:
        modes.append(("spec", decode_query_len, (False,), 8))

    # Mixed batches (spec + non-spec) pass int64 token_indices; unmixed passes
    # state_indices (int32) with has_token_map=False.
    token_map_variants: tuple[tuple[TritonWarmupTensor, bool], ...] = (
        ((i32_ptr, False), (i64_ptr, True))
        if decode_query_len > 1
        else ((i32_ptr, False),)
    )
    for mode, spec_qlen, has_init_vals, num_warps in modes:
        state_width = state_len + spec_qlen - 1
        qsl_arg = None if mode == "decode" else i32_ptr
        num_acc_arg = i32_ptr if mode == "spec" else None
        req_classes = (1, 7, 16)
        bs_classes = (1,) if mode == "decode" else (1, 3, 16)
        stride_classes = (1, 7, 16) if mode == "prefill" else (1,)
        for has_init in has_init_vals:
            has_init_arg = bool_ptr if has_init else None
            for tok_ptr, has_tok_map in token_map_variants:
                for state_idx_stride in stride_classes:
                    for num_reqs in req_classes:
                        for bs_iters in bs_classes:
                            _ple_conv_kernel.warmup(
                                x_ptr,
                                state_ptr,
                                w_ptr,
                                res_ptr,
                                outer_ptr,
                                i32_ptr,
                                qsl_arg,
                                num_acc_arg,
                                has_init_arg,
                                tok_ptr,
                                has_tok_map,
                                num_reqs,
                                bs_iters,
                                state_idx_stride,
                                state_bs,
                                state_ws,
                                state_cs,
                                C=width,
                                BLOCK_C=512,
                                STATE_LEN=state_len,
                                DILATION=dilation,
                                KERNEL_SIZE=kernel_size,
                                SPEC_QUERY_LEN=spec_qlen,
                                MODE=mode,
                                HAS_INIT=has_init,
                                FUSE_RESIDUAL=fuse_residual,
                                NULL_STATE_ID=NULL_BLOCK_ID,
                                launch_pdl=launch_pdl,
                                num_warps=num_warps,
                                grid=(1, 1),
                            )
                    if mode != "decode":
                        _ple_conv_writeback_kernel.warmup(
                            x_ptr,
                            state_ptr,
                            i32_ptr,
                            qsl_arg,
                            num_acc_arg,
                            has_init_arg,
                            tok_ptr,
                            has_tok_map,
                            state_idx_stride,
                            state_bs,
                            state_ws,
                            state_cs,
                            C=width,
                            BLOCK_C=512,
                            STATE_LEN=state_len,
                            SPEC_QUERY_LEN=spec_qlen,
                            STATE_WIDTH=state_width,
                            MODE=mode,
                            HAS_INIT=has_init,
                            NULL_STATE_ID=NULL_BLOCK_ID,
                            num_warps=num_warps,
                            grid=(1, 1),
                        )
    if prefix_caching:
        _warmup_mamba_checkpoint_kernel(
            conv_state=conv_state,
            state_len=ckpt_state_len,
            ssm_state=None,
            raw_qkv_dtype=query_dtype,
            use_replayssm=False,
            tracker_state=None,
        )
    logger.info(
        "Warmed up AMD Qwen4Exp PLE short-conv kernels "
        "(dilation=%d, fuse_residual=%s, mixed_spec=%s).",
        dilation,
        fuse_residual,
        decode_query_len > 1,
    )


def _warmup_mamba_checkpoint_kernel(
    *,
    conv_state: torch.Tensor,
    state_len: int,
    ssm_state: torch.Tensor | None,
    raw_qkv_dtype: torch.dtype,
    use_replayssm: bool,
    tracker_state: torch.Tensor | None,
) -> None:
    """Compile-only warmup for `store_cache_checkpoints_kernel`."""
    from vllm.model_executor.layers.mamba.checkpoint import (
        store_cache_checkpoints_kernel,
    )
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        TritonWarmupTensor,
        triton_ptr_range,
    )
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    width = conv_state.shape[1]
    x_ptr = TritonWarmupTensor(raw_qkv_dtype, shape=(16, width))
    conv_ptr = TritonWarmupTensor(
        conv_state.dtype,
        shape=tuple(conv_state.shape),
        strides=tuple(conv_state.stride()),
        ptr_range_bytes=triton_ptr_range(conv_state),
    )
    i32_ptr = TritonWarmupTensor(torch.int32, shape=(2,))
    i64_ptr = TritonWarmupTensor(torch.int64, shape=(2,))
    has_recurrent = ssm_state is not None
    if ssm_state is not None:
        rec_row_size = int(ssm_state[0].numel())
        rec_ckpt_ptr = TritonWarmupTensor(
            ssm_state.dtype, shape=(1, *ssm_state.shape[1:])
        )
        rec_state_ptr = TritonWarmupTensor(
            ssm_state.dtype,
            shape=tuple(ssm_state.shape),
            strides=tuple(ssm_state.stride()),
            ptr_range_bytes=triton_ptr_range(ssm_state),
        )
        rec_ckpt_stride = rec_row_size
        rec_state_stride = ssm_state.stride(0)
    else:
        rec_row_size = 0
        rec_ckpt_ptr = conv_ptr
        rec_state_ptr = conv_ptr
        rec_ckpt_stride = conv_state.stride(0)
        rec_state_stride = conv_state.stride(0)

    has_trackers = use_replayssm and tracker_state is not None
    if has_trackers and tracker_state is not None:
        trk_ptr = TritonWarmupTensor(
            tracker_state.dtype,
            shape=tuple(tracker_state.shape),
            strides=tuple(tracker_state.stride()),
            ptr_range_bytes=triton_ptr_range(tracker_state),
        )
        trk_stride = tracker_state.stride(0)
    else:
        trk_ptr = conv_ptr
        trk_stride = 0

    row_variants = (False, True) if has_recurrent else (False,)
    for has_rec_rows in row_variants:
        store_cache_checkpoints_kernel.warmup(
            x_ptr,
            conv_ptr,
            rec_ckpt_ptr,
            rec_state_ptr,
            i32_ptr,
            i32_ptr,
            i32_ptr,
            i32_ptr,
            i64_ptr,
            trk_ptr,
            width,
            1,
            conv_state.stride(0),
            conv_state.stride(1),
            conv_state.stride(2),
            rec_ckpt_stride,
            rec_state_stride,
            1,
            trk_stride,
            STATE_LEN=state_len,
            WIDTH=width,
            RECURRENT_ROW_SIZE=rec_row_size,
            NULL_STATE_IDX=NULL_BLOCK_ID,
            HAS_RECURRENT=has_recurrent,
            HAS_RECURRENT_ROWS=has_rec_rows,
            HAS_TRACKERS=has_trackers,
            has_token_map=0,
            BLOCK_SIZE=512,
            grid=(1, 1),
        )


def qwen4_exp_qsa_triton_warmup(worker: "Worker") -> None:
    """Warm every reachable QSA specialization: indexer decode-query-length
    profiles plus the sparse attention split-K/merge configs."""
    if current_platform.is_rocm():
        _warmup_amd_qwen4_exp(worker)
        return
    qsa_module = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa_indexer")
    attn_module = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa")
    if qsa_module is None or attn_module is None:
        return
    indexer = None
    # First owner per KV dtype: `--kv-cache-dtype-skip-layers` can mix them.
    owners: dict[bool, torch.nn.Module] = {}
    for layer in worker.get_model().modules():
        if indexer is None and isinstance(layer, qsa_module.QSAIndexer):
            indexer = layer
        elif isinstance(layer, attn_module.Qwen4ExpQSAAttention):
            owners.setdefault(layer.impl.is_nvfp4, layer)
    if indexer is None:
        return

    runner = worker.model_runner

    def block_table_for(prefix: str) -> torch.Tensor:
        group_id = next(
            i
            for i, group in enumerate(runner.kv_cache_config.kv_cache_groups)
            if prefix in group.layer_names
        )
        return runner.block_tables.input_block_tables[group_id]

    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
        qsa_prefill_logits_width,
        use_gvr2_topk,
        warmup_gvr2_topk,
        warmup_qsa_mqa_paged_decode,
    )

    k_cache = indexer.compressed_key_cache.kv_cache
    assert k_cache.numel()
    profiles = warmup_qsa_mqa_paged_decode(
        k_cache,
        block_table_for(indexer.compressed_key_cache.prefix),
        num_heads=indexer.index_n_heads,
        head_dim=indexer.index_head_dim,
        max_decode_query_len=runner.decode_query_len,
        max_num_reqs=runner.max_num_reqs,
        max_num_batched_tokens=runner.max_num_tokens,
    )
    logger.info("Warmed up Qwen4Exp QSA decode kernels: %s.", profiles)

    # Pre-compile gvr_2 so neither CUDA-graph capture nor serving compiles it.
    block_topk = indexer.block_topk
    decode_width = (
        block_table_for(indexer.compressed_key_cache.prefix).shape[1] * k_cache.shape[1]
    )
    prefill_width = qsa_prefill_logits_width(
        worker.vllm_config.model_config.max_model_len,
        indexer.compress_ratio,
        decode_width,
    )
    # prefill_width is float4-aligned, so this only checks platform and k.
    if use_gvr2_topk(indexer.topk_backend, block_topk, prefill_width):
        warmup_gvr2_topk(
            indexer.topk_backend,
            block_topk,
            decode_width=decode_width,
            max_decode_rows=runner.max_num_reqs * runner.decode_query_len,
            prefill_width=prefill_width,
        )
        logger.info(
            "Warmed up Qwen4Exp QSA gvr_2 top-k (k=%d, decode width %d, "
            "prefill width %d).",
            block_topk,
            decode_width,
            prefill_width,
        )

    from vllm.models.qwen4_exp.nvidia.qsa_hisparse import hisparse_decode_paged_cache

    nvfp4_owner = owners.get(True)
    if nvfp4_owner is not None and nvfp4_owner.impl.use_nvfp4_triton:
        from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import (
            warmup_qsa_nvfp4_triton,
        )

        assert nvfp4_owner.kv_cache.numel()
        nvfp4_profiles = warmup_qsa_nvfp4_triton(
            nvfp4_owner.kv_cache,
            block_table_for(nvfp4_owner.layer_name),
            num_query_heads=nvfp4_owner.num_heads,
            block_topk=indexer.block_topk,
            compress_ratio=indexer.compress_ratio,
        )
        logger.info("Warmed up Qwen4Exp QSA NVFP4 kernels: %s.", nvfp4_profiles)
        if nvfp4_owner.index_group is not None:
            hot_profiles = warmup_qsa_nvfp4_triton(
                *hisparse_decode_paged_cache(nvfp4_owner),
                num_query_heads=nvfp4_owner.num_heads,
                block_topk=indexer.block_topk,
                compress_ratio=indexer.compress_ratio,
            )
            logger.info(
                "Warmed up Qwen4Exp QSA NVFP4 HiSparse decode kernels: %s.",
                hot_profiles,
            )

    owner = owners.get(False)
    if owner is None:
        return

    from vllm.models.qwen4_exp.nvidia.ops.qsa import (
        warmup_qsa_sparse_paged_attention,
    )

    kv_cache = owner.kv_cache
    assert kv_cache.numel()
    attention_profiles = warmup_qsa_sparse_paged_attention(
        kv_cache,
        block_table_for(owner.layer_name),
        num_query_heads=owner.num_heads,
        block_topk=indexer.block_topk,
        compress_ratio=indexer.compress_ratio,
    )
    logger.info(
        "Warmed up Qwen4Exp QSA sparse attention kernels: %s.",
        attention_profiles,
    )
    if owner.index_group is not None:
        hot_profiles = warmup_qsa_sparse_paged_attention(
            *hisparse_decode_paged_cache(owner),
            num_query_heads=owner.num_heads,
            block_topk=indexer.block_topk,
            compress_ratio=indexer.compress_ratio,
        )
        logger.info("Warmed up Qwen4Exp QSA HiSparse decode kernels: %s.", hot_profiles)
