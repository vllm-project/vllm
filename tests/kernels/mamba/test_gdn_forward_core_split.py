# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed decode/prefill state updates through real Qwen and OLMo GDN layers.

The decode-first split must match a single chunked recurrence over identical
projected inputs. Convolution state is exact; recurrent math uses the existing
chunk-versus-update tolerances.
"""

from __future__ import annotations

import dataclasses
from unittest.mock import patch

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.gdn.olmo_gdn_linear_attn import (
    OlmoHybridGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import MambaSpec

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="GDN layer kernels require CUDA"
)

BLOCK_SIZE = 16
PREFIX = "model.layers.0.linear_attn"


def _make_vllm_config(model, backend):
    cfg = create_vllm_config(
        model_name=(
            "Qwen/Qwen3.5-0.8B" if model == "qwen" else "allenai/Olmo-Hybrid-7B"
        ),
        block_size=BLOCK_SIZE,
        dtype="bfloat16",
    )
    cfg.cache_config.enable_prefix_caching = False
    cfg.model_config.hf_text_config.update(
        {
            "hidden_size": 64,
            "linear_num_key_heads": 4 if model == "qwen" else 2,
            "linear_num_value_heads": 8 if model == "qwen" else 2,
            "linear_key_head_dim": 128 if model == "qwen" else 96,
            "linear_value_head_dim": 128 if model == "qwen" else 192,
            "linear_conv_kernel_dim": 4,
        }
    )
    if backend is None:
        backend = (
            "cutedsl"
            if model == "qwen" and current_platform.is_device_capability_family(100)
            else "triton"
        )
    cfg.additional_config = {"gdn_prefill_backend": backend}
    return cfg


def _new_layer(cfg, model="qwen"):
    prefix = (
        f"model.layers.{len(cfg.compilation_config.static_forward_context)}.linear_attn"
    )
    layer_type = (
        QwenGatedDeltaNetAttention
        if model == "qwen"
        else OlmoHybridGatedDeltaNetAttention
    )
    with (
        set_current_vllm_config(cfg),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        return layer_type(cfg.model_config.hf_text_config, cfg, prefix=prefix)


def _build_layer(cfg, model, conv_state, ssm_state, a_log, dt_bias, conv_weight):
    layer = _new_layer(cfg, model)
    layer.load_state_dict(
        {
            "A_log": a_log,
            "dt_bias": dt_bias,
            "conv1d.weight": conv_weight,
        },
        strict=False,
    )
    layer.kv_cache = (conv_state, ssm_state)
    return layer


def _run_forward_core(layer, cfg, meta, mixed_qkv, b, a):
    out = torch.zeros(
        mixed_qkv.shape[0],
        layer.num_v_heads,
        layer.head_v_dim,
        dtype=mixed_qkv.dtype,
        device=mixed_qkv.device,
    )
    with set_current_vllm_config(cfg), set_forward_context({layer.prefix: meta}, cfg):
        layer._forward_core(mixed_qkv.clone(), b.clone(), a.clone(), out)
    return out


requires_flashinfer_gdn = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not (
        current_platform.is_device_capability_family(80)
        or current_platform.is_device_capability(90)
        or (
            current_platform.get_cuda_runtime_major() >= 13
            and (
                current_platform.is_device_capability_family(100)
                or current_platform.is_device_capability_family(120)
            )
        )
    ),
    reason="FlashInfer GDN needs SM8.x or SM90, or SM100/SM120 with CUDA 13.",
)


@pytest.mark.parametrize(
    "model,backend",
    [
        ("qwen", None),
        ("olmo", None),
        pytest.param("qwen", "flashinfer", marks=requires_flashinfer_gdn),
    ],
)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("num_decodes,prefill_lens", [(3, [512, 300]), (4, [64, 5])])
@pytest.mark.parametrize("fresh_prefill", [False, True])
@torch.inference_mode()
def test_forward_core_split_matches_unified(
    dist_init,
    model,
    backend,
    state_dtype,
    num_decodes,
    prefill_lens,
    fresh_prefill,
):
    torch.manual_seed(0)
    device = torch.device("cuda")
    cfg = _make_vllm_config(model, backend)
    config = cfg.model_config.hf_text_config
    h, hv = config.linear_num_key_heads, config.linear_num_value_heads
    k, v = config.linear_key_head_dim, config.linear_value_head_dim
    conv_dim = 2 * h * k + hv * v
    conv_shape, ssm_shape = MambaStateShapeCalculator.gated_delta_net_state_shape(
        1, h, hv, k, v, 4, 0
    )
    cfg.cache_config.mamba_ssm_cache_dtype = (
        "float32" if state_dtype == torch.float32 else "bfloat16"
    )
    batch = BatchSpec(
        seq_lens=[64] * num_decodes
        + [
            length if fresh_prefill and i == 0 else length + 37
            for i, length in enumerate(prefill_lens)
        ],
        query_lens=[1] * num_decodes + list(prefill_lens),
    )
    builder = GDNAttentionMetadataBuilder(
        MambaSpec(
            block_size=BLOCK_SIZE,
            shapes=(conv_shape, ssm_shape),
            dtypes=(torch.bfloat16, state_dtype),
        ),
        [PREFIX],
        cfg,
        device,
    )
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, device, arange_block_indices=True
    )
    # Block zero is the null slot, not a live request's recurrent state.
    common = common.replace(block_table_tensor=common.block_table_tensor + 1)
    with set_current_vllm_config(cfg):
        meta_split = builder.build(0, common)
    if backend == "flashinfer":
        assert builder.gdn_prefill_backend == "flashinfer"
    assert meta_split.num_decodes == num_decodes
    assert meta_split.num_prefills == len(prefill_lens)
    assert meta_split.spec_sequence_masks is None
    cu_full = meta_split.non_spec_query_start_loc
    assert cu_full is not None
    if builder.gdn_prefill_backend == "cutedsl":
        from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import (
            prepare_metadata_cutedsl,
        )

        chunk_indices, chunk_offsets = prepare_metadata_cutedsl(
            cu_full, int(cu_full[-1].item()), FLA_CHUNK_SIZE
        )
    else:
        chunk_indices = prepare_chunk_indices(cu_full.cpu(), FLA_CHUNK_SIZE).to(device)
        chunk_offsets = prepare_chunk_offsets(cu_full.cpu(), FLA_CHUNK_SIZE).to(device)
    meta_unified = dataclasses.replace(
        meta_split,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=meta_split.num_decodes + meta_split.num_prefills,
        num_prefill_tokens=batch.compute_num_tokens(),
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        prefill_query_start_loc=cu_full,
        prefill_state_indices=meta_split.non_spec_state_indices_tensor,
        prefill_has_initial_state=meta_split.has_initial_state,
    )
    assert meta_split.non_spec_state_indices_tensor is not None
    pool_size = int(meta_split.non_spec_state_indices_tensor.max().item()) + 1
    conv_state = (
        torch.randn(pool_size, *conv_shape, dtype=torch.bfloat16, device=device) * 0.05
    )
    ssm_state = (
        torch.randn(pool_size, *ssm_shape, dtype=state_dtype, device=device) * 0.05
    )
    a_log = torch.randn(hv, dtype=torch.float32, device=device) * 0.1
    dt_bias = torch.randn_like(a_log) * 0.1
    conv_weight = torch.randn(conv_dim, 1, 4, dtype=torch.bfloat16, device=device) * 0.1
    mixed_qkv = (
        torch.randn(
            batch.compute_num_tokens(), conv_dim, dtype=torch.bfloat16, device=device
        )
        * 0.1
    )
    a = (
        torch.randn(batch.compute_num_tokens(), hv, dtype=torch.bfloat16, device=device)
        * 0.1
    )
    b = torch.randn_like(a) * 0.1
    split_layer = _build_layer(
        cfg, model, conv_state.clone(), ssm_state.clone(), a_log, dt_bias, conv_weight
    )
    unified_layer = _build_layer(
        cfg, model, conv_state.clone(), ssm_state.clone(), a_log, dt_bias, conv_weight
    )
    out_split = _run_forward_core(split_layer, cfg, meta_split, mixed_qkv, b, a)
    out_unified = _run_forward_core(unified_layer, cfg, meta_unified, mixed_qkv, b, a)
    torch.testing.assert_close(
        split_layer.kv_cache[0], unified_layer.kv_cache[0], atol=0, rtol=0
    )
    atol = rtol = 2e-2 if state_dtype == torch.float32 else 6e-2
    torch.testing.assert_close(out_split, out_unified, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        split_layer.kv_cache[1], unified_layer.kv_cache[1], atol=atol, rtol=rtol
    )


@requires_flashinfer_gdn
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "num_decodes,prefill_lens,context_parallel",
    # Many short prefills take FlashInfer's regular route, a few with 8k tokens
    # its context-parallel route, which clears the null slot instead of skipping
    # the dummy row's write.
    [(2, [13] * 48, False), (0, [300, 8192], True)],
)
@torch.inference_mode()
def test_flashinfer_prefill_correctness(
    dist_init, state_dtype, num_decodes, prefill_lens, context_parallel
):
    """FlashInfer reads and writes the prefill states in place in the cache,
    Triton/FLA, the reference, gathers and scatters them. Every other prefill
    is fresh: it starts from the zero state, not from the stale state in its
    slot. The slots outside the batch keep their contents. A dummy row, as in
    CUDA-graph capture, points at the null slot and writes no state there: the
    context-parallel route leaves it zeroed, the other route untouched."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)

    def randn(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device=device, generator=gen).to(dtype)

    prefill_lens = [*prefill_lens, 8]  # the fresh dummy row
    batch = BatchSpec(
        seq_lens=[64] * num_decodes
        + [length + 37 * (i % 2) for i, length in enumerate(prefill_lens)],
        query_lens=[1] * num_decodes + list(prefill_lens),
    )
    common = create_common_attn_metadata(
        batch, BLOCK_SIZE, device, arange_block_indices=True
    )
    # Block zero is the null slot, not a live request's recurrent state.
    common = common.replace(block_table_tensor=common.block_table_tensor + 1)
    pool_size = int(common.block_table_tensor.max().item()) + 1
    common.block_table_tensor[-1] = NULL_BLOCK_ID
    config = _make_vllm_config("qwen", "triton").model_config.hf_text_config
    h, hv = config.linear_num_key_heads, config.linear_num_value_heads
    k, v = config.linear_key_head_dim, config.linear_value_head_dim
    conv_dim = 2 * h * k + hv * v
    conv_shape, ssm_shape = MambaStateShapeCalculator.gated_delta_net_state_shape(
        1, h, hv, k, v, 4, 0
    )
    num_tokens = batch.compute_num_tokens()
    conv_state = randn(pool_size, *conv_shape) * 0.05
    # The null slot holds a stale state too, so that a write to it shows.
    ssm_state = randn(pool_size, *ssm_shape, dtype=state_dtype)
    # Slow decay, so that a stale state read by a fresh prefill shows.
    a_log = randn(hv, dtype=torch.float32) * 0.1 - 8
    dt_bias = randn(hv, dtype=torch.float32) * 0.1
    conv_weight = randn(conv_dim, 1, 4) * 0.1
    mixed_qkv = randn(num_tokens, conv_dim) * 0.1
    a = randn(num_tokens, hv) * 0.1
    b = randn(num_tokens, hv) * 0.1

    results = []
    for backend in ("triton", "flashinfer"):
        cfg = _make_vllm_config("qwen", backend)
        cfg.cache_config.mamba_ssm_cache_dtype = (
            "float32" if state_dtype == torch.float32 else "bfloat16"
        )
        builder = GDNAttentionMetadataBuilder(
            MambaSpec(
                block_size=BLOCK_SIZE,
                shapes=(conv_shape, ssm_shape),
                dtypes=(torch.bfloat16, state_dtype),
            ),
            [PREFIX],
            cfg,
            device,
        )
        assert builder.gdn_prefill_backend == backend
        with set_current_vllm_config(cfg):
            meta = builder.build(0, common)
        layer = _build_layer(
            cfg,
            "qwen",
            conv_state.clone(),
            ssm_state.clone(),
            a_log,
            dt_bias,
            conv_weight,
        )
        # The context-parallel route needs fewer (sequence, head) pairs than
        # SMs: pin the count so that the route taken does not depend on the GPU.
        with patch.object(current_platform, "num_compute_units", return_value=1024):
            out = _run_forward_core(layer, cfg, meta, mixed_qkv, b, a)
        results.append((out, *layer.kv_cache))

    (out_ref, conv_ref, ssm_ref), (out, conv, ssm) = results
    atol = rtol = 2e-2 if state_dtype == torch.float32 else 6e-2
    # The conv kernel skips null-block rows: the dummy row's output is undefined.
    real = slice(None, -prefill_lens[-1])
    torch.testing.assert_close(out[real], out_ref[real], atol=atol, rtol=rtol)
    torch.testing.assert_close(conv, conv_ref, atol=0, rtol=0)
    assert meta.non_spec_state_indices_tensor is not None
    in_batch = torch.zeros(pool_size, dtype=torch.bool, device=device)
    in_batch[meta.non_spec_state_indices_tensor.long()] = True
    in_batch[NULL_BLOCK_ID] = False
    torch.testing.assert_close(ssm[in_batch], ssm_ref[in_batch], atol=atol, rtol=rtol)
    if context_parallel:
        ssm_state[NULL_BLOCK_ID] = 0
    assert torch.equal(ssm[~in_batch], ssm_state[~in_batch])


def _qwen35_config(
    moe=True, multimodal=False, prefix=False, drafts=0, window=16, **parallel_kwargs
):
    from tests.config_utils import create_test_model_config
    from vllm.config import CacheConfig, ParallelConfig, SpeculativeConfig, VllmConfig

    arch = (
        "Qwen3_5"
        + ("Moe" if moe else "")
        + ("ForConditionalGeneration" if multimodal else "ForCausalLM")
    )
    model_type = "qwen3_5_moe" if moe else "qwen3_5"
    text = dict(
        model_type=model_type + "_text",
        hidden_size=128,
        num_key_value_heads=1,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    hf = dict(model_type=model_type, text_config=text) if multimodal else text
    model = create_test_model_config(
        dict(hf, architectures=[arch]), dtype="bfloat16", max_model_len=2048
    )
    parallel = ParallelConfig(**parallel_kwargs)
    spec = (
        SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=drafts,
            target_model_config=model,
            target_parallel_config=parallel,
        )
        if drafts
        else None
    )
    return VllmConfig(
        model_config=model,
        parallel_config=parallel,
        speculative_config=spec,
        cache_config=CacheConfig(
            use_replayssm=True,
            enable_prefix_caching=prefix,
            replayssm_buffer_len=window,
            mamba_block_size=BLOCK_SIZE if prefix else None,
        ),
        additional_config={"gdn_prefill_backend": "triton"},
    )


def _check_qwen35_spec(cfg, layer):
    model = cfg.model_config
    cls, _ = model.registry.resolve_model_cls(model.architecture, model)
    spec = layer.get_kv_cache_spec(cfg)
    assert spec.shapes == cls.get_mamba_state_shape_from_config(cfg)
    assert spec.dtypes == cls.get_mamba_state_dtype_from_config(cfg)
    return spec


@pytest.mark.parametrize(("pp", "dcp"), [(2, 1), (1, 2)])
def test_qwen35_moe_parallel_decode_keeps_rings_out_of_mamba_pages(pp, dcp):
    from vllm.models.qwen3_5 import Qwen3_5MoeForCausalLM

    cfg = _qwen35_config(
        pipeline_parallel_size=pp,
        tensor_parallel_size=dcp,
        decode_context_parallel_size=dcp,
        distributed_executor_backend="mp",
    )
    shapes = Qwen3_5MoeForCausalLM.get_mamba_state_shape_from_config(cfg)
    dtypes = Qwen3_5MoeForCausalLM.get_mamba_state_dtype_from_config(cfg)
    assert len(shapes) == len(dtypes) == 2  # Conv and recurrent state only.


@torch.inference_mode()
def test_qwen35_moe_replay_layout_with_mtp(dist_init):
    from vllm.model_executor.models.interfaces import supports_request_local_replay_ring
    from vllm.models.qwen3_5 import Qwen3_5MoeForCausalLM

    class Derived(Qwen3_5MoeForCausalLM):
        pass

    assert not supports_request_local_replay_ring(Derived)
    cfg = _qwen35_config(multimodal=True, drafts=3)
    assert cfg.use_request_local_replay_ring and cfg.use_replayssm_trackers
    layer = _new_layer(cfg)
    _check_qwen35_spec(cfg, layer)
    assert layer.request_replay.ring.spec.block_size == 1
    assert {s[1] for s in layer.request_replay.ring.shapes} == {20}
    cfg.scheduler_config.disable_hybrid_kv_cache_manager = True
    assert cfg.model_config.supports_request_local_replay_ring
    assert not cfg.use_request_local_replay_ring
    cfg.scheduler_config.disable_hybrid_kv_cache_manager = False
    cfg.cache_config.use_replayssm = False
    assert not cfg.use_request_local_replay_ring and not cfg.use_replayssm_trackers
    assert _new_layer(cfg).request_replay is None


def _request_ring_stack(prefix, window=16, drafts=0):
    from vllm.models.qwen3_5 import Qwen3_5MoeForCausalLM
    from vllm.v1.core.kv_cache_planning import (
        get_global_kv_cache_groups,
        get_kv_cache_config_from_groups,
    )
    from vllm.v1.kv_cache_interface import KVCacheLayout
    from vllm.v1.worker.gpu.attn_utils import bind_kv_caches, init_attn_backend
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
    from vllm.v1.worker.utils import allocate_kv_cache

    class GDNStack(torch.nn.ModuleList):
        get_mamba_state_copy_funcs = Qwen3_5MoeForCausalLM.get_mamba_state_copy_funcs

    torch.manual_seed(0)
    device = torch.device("cuda")
    cfg = _qwen35_config(prefix=prefix, window=window, drafts=drafts)
    cfg.cache_config.kv_cache_layout = "LBNHC"
    if prefix:
        cfg.cache_config.cache_hit_alignment_tokens = BLOCK_SIZE
        cfg.cache_config.prefix_match_unit = 4
    assert cfg.use_request_local_replay_ring
    assert cfg.use_replayssm_trackers == bool(drafts)
    layers = GDNStack([_new_layer(cfg) for _ in range(2)])
    spec = _check_qwen35_spec(cfg, layers[0])
    ctx = cfg.compilation_config.static_forward_context
    configs = {n: layer.get_kv_cache_config(cfg) for n, layer in ctx.items()}
    workers = [configs.copy(), configs.copy()]
    groups = get_global_kv_cache_groups(cfg, workers)
    assert workers == [configs, configs]
    kv = get_kv_cache_config_from_groups(cfg, groups, 60)
    attn_groups, _, _ = init_attn_backend(kv, cfg, device)
    assert not attn_groups[1][0].metadata_builders
    pages = allocate_kv_cache(kv, device, KVCacheLayout.LBNHC)
    bind_kv_caches(pages, ctx, kv, cfg)
    state = MambaHybridModelState(cfg, layers, None, device)
    tables = BlockTables(
        [g.block_size for g in groups], state.max_num_reqs, 16, [2, 1], device
    )
    state.initialize_kv_cache(kv, tables)
    return cfg, layers, kv, state, spec


def _ring_metadata(builder, state, batch, slots, blocks, rings, prefilling):
    common = create_common_attn_metadata(batch, BLOCK_SIZE, torch.device("cuda"))
    ids = common.seq_lens.new_tensor
    meta = builder.build(
        0,
        common.replace(
            block_table_tensor=ids(blocks)[:, None].repeat(1, 2),
            is_prefilling=torch.as_tensor(prefilling, device="cpu"),
        ),
    )
    context = state._replay_rings
    context.prepare(
        (common.block_table_tensor, ids(rings)[:, None]),
        ids(slots),
        len(blocks),
        meta.replayssm_verify_mask,
    )
    return meta


@pytest.mark.parametrize("prefix", [False, True])
@torch.inference_mode()
def test_qwen35_request_replay_decode(dist_init, prefix):
    from array import array

    from vllm.v1.core.sched.output import NewRequestData

    device = torch.device("cuda")
    cfg, layers, _, state, spec = _request_ring_stack(prefix, window=3)
    tracker = layers[0].replay_counters
    assert tracker is layers[1].replay_counters
    tracker[:3, 0] = 2
    state.add_request(
        0,
        NewRequestData(
            req_id="hit",
            prompt_token_ids=[1] * 17,
            mm_features=[],
            sampling_params=None,
            pooling_params=None,
            packed_block_ids=(array("i", [42]), array("i", [13])),
            num_computed_tokens=16 if prefix else 0,
            lora_request=None,
            prefill_token_ids=[1] * 17,
        ),
    )
    assert tracker[:3, 0].tolist() == [0, 2, 2]

    ref_cfg = _qwen35_config(moe=False, prefix=prefix, window=3)
    assert not ref_cfg.model_config.supports_request_local_replay_ring
    assert not ref_cfg.use_request_local_replay_ring
    ref = _new_layer(ref_cfg)
    ref.kv_cache = tuple(
        torch.zeros((60, *shape), dtype=dtype, device=device)
        for shape, dtype in zip(ref.get_state_shape(), ref.get_state_dtype())
    )
    ref.conv1d.weight.normal_(0, 0.1)
    ref.A_log.zero_()
    ref.dt_bias.zero_()
    for layer in layers:
        layer.load_state_dict(ref.state_dict())
        for buf in layer.replay_rings:
            buf[[13, 7]] = float("nan")
    builder = GDNAttentionMetadataBuilder(
        spec, [layer.prefix for layer in layers], cfg, device
    )
    # Mixed prefill, reordered decode, state migration, full and early flushes.
    for step in range(5):
        if step == 1:
            for layer in (*layers, ref):
                for buf in layer.kv_cache:
                    buf[56].copy_(buf[42])
        slots, blocks, rings, seq = [0, 2], [42, 9], [13, 7], [17, 1]
        if step:
            slots, blocks, rings = [2, 0], [9, 56, 0], [7, 13, 0]
            seq = [1 + step, 17 + step, 0]
        batch = BatchSpec(seq_lens=seq, query_lens=[1] * len(seq))
        meta = _ring_metadata(
            builder, state, batch, slots, blocks, rings, [s == 1 for s in seq]
        )
        assert meta.num_prefills == int(step == 0)
        x = torch.randn(len(seq), ref.conv_dim, device=device, dtype=torch.bfloat16)
        a = torch.randn(len(seq), 4, device=device, dtype=x.dtype)
        b = torch.randn_like(a)
        expected = _run_forward_core(ref, ref_cfg, meta, x, b, a)
        for layer in layers:
            out = _run_forward_core(layer, cfg, meta, x, b, a)
            assert out.equal(expected)
            assert layer.kv_cache[1][blocks].equal(ref.kv_cache[1][blocks])
        assert tracker[slots, 0].equal(ref.kv_cache[-1][blocks[:2], 0])
        if step == 0:
            assert tracker[0, 0] == 1 and tracker[2, 0] == 0
        if step == 3:
            assert tracker[0, 0] == (0 if prefix else 1)


def _ring_inputs(cfg, layer, spec, size):
    device = torch.device("cuda")
    builder = GDNAttentionMetadataBuilder(spec, [layer.prefix], cfg, device)
    layer.conv1d.weight.normal_(0, 0.1)
    layer.A_log.zero_()
    layer.dt_bias.zero_()
    x = torch.randn(size, layer.conv_dim, device=device, dtype=torch.bfloat16)
    a = torch.randn(size, 4, device=device, dtype=x.dtype)
    return builder, x, torch.randn_like(a), a


@torch.inference_mode()
def test_request_ring_single_token_chunk(dist_init):
    from tests.v1.worker.test_gpu_batch_ordering import _make_runner
    from vllm.v1.core.sched.output import SchedulerOutput

    cfg, layers, _, state, spec = _request_ring_stack(False)
    layer = layers[0]
    builder, x, b, a = _ring_inputs(cfg, layer, spec, 2)
    runner = _make_runner({"A": (3, 10), "B": (8, 8)}, 1)
    runner.supports_mid_prompt_decode = state.supports_mid_prompt_decode
    tracker = layer.replay_counters

    def run(order):
        for buf in (*layer.kv_cache, *layer.replay_rings):
            buf.zero_()
        layer.replay_rings[0][7, :, :4].fill_(0.1)
        layer.replay_rings[1][7, :, :4].fill_(0.2)
        tracker[1, 0] = 4
        output = SchedulerOutput.make_empty()
        output.num_scheduled_tokens = dict.fromkeys(order, 1)
        output.total_num_scheduled_tokens = len(order)
        batch, _ = runner.gather_batch_req_state(output, False)
        rows = batch.idx_mapping_np.tolist()
        seq, blocks, rings = zip(*[(4, 3, 5) if i == 0 else (13, 9, 7) for i in rows])
        meta = _ring_metadata(
            builder,
            state,
            BatchSpec(list(seq), [1] * len(rows)),
            rows,
            blocks,
            rings,
            batch.is_prefilling_np,
        )
        out = _run_forward_core(layer, cfg, meta, x[rows], b[rows], a[rows])
        assert (meta.num_decodes, meta.num_prefills) == (1, len(rows) - 1)
        assert tracker[1, 0] == 5
        return out[rows.index(1)]

    expected = run("B")
    assert run("BA").equal(expected)
    assert run("AB").equal(expected)


@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("generated", [1, 5])
@torch.inference_mode()
def test_request_ring_streaming(dist_init, prefix, generated):
    from tests.v1.core.utils import create_requests
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus
    from vllm.v1.structured_output import StructuredOutputManager

    cfg, layers, kv, state, spec = _request_ring_stack(prefix)
    cfg.cache_config.num_gpu_blocks = kv.num_blocks
    scheduler = Scheduler(
        cfg, kv, StructuredOutputManager(cfg), kv.kv_cache_groups[0].block_size
    )
    session, update = create_requests(
        2, num_tokens=6, max_tokens=generated, req_ids=["r", "r"]
    )
    session.resumable = update.resumable = True
    tokens = (
        list(session.prompt_token_ids)
        + list(range(1, generated))
        + list(update.prompt_token_ids)
    )
    layer = layers[0]
    tracker = layer.replay_counters
    builder, x, b, a = _ring_inputs(cfg, layer, spec, len(tokens))

    def run(block, ring, start, end):
        meta = _ring_metadata(
            builder,
            state,
            BatchSpec([end], [end - start]),
            [0],
            [block],
            [ring],
            [start == 0],
        )
        rows = slice(start, end)
        return _run_forward_core(layer, cfg, meta, x[rows], b[rows], a[rows])

    scheduler.add_request(session)
    start = 0
    for i in range(generated):
        output = scheduler.schedule()
        if i == 0:
            first = output.scheduled_new_reqs[0]
            state.add_request(0, first)
            (block,), (ring,) = first.block_ids
        end = start + output.num_scheduled_tokens["r"]
        run(block, ring, start, end)
        start = end
        scheduler.update_from_output(
            output, ModelRunnerOutput(req_ids=["r"], sampled_token_ids=[[i + 1]])
        )
    # Prefix matching flushes at token 8.
    assert tracker[0, 0] == (2 if prefix and generated == 5 else generated - 1)
    scheduler.add_request(update)
    output = scheduler.schedule()
    (new,) = output.scheduled_new_reqs
    state.add_request(0, new)
    assert new.prefill_token_ids == tokens
    assert output.num_scheduled_tokens["r"] == len(tokens)
    assert tracker[0].count_nonzero() == 0
    (block,), (ring,) = new.block_ids
    actual = run(block, ring, new.num_computed_tokens, len(tokens))
    expected = run(40, 41, 0, len(tokens))
    assert actual.equal(expected)
    assert all(buf[block].equal(buf[40]) for buf in layer.kv_cache)

    scheduler.finish_requests("r", RequestStatus.FINISHED_ABORTED)
    tracker[0].fill_(4)
    scheduler.add_request(create_requests(1)[0])
    state.add_request(0, scheduler.schedule().scheduled_new_reqs[0])
    assert tracker[0].count_nonzero() == 0
