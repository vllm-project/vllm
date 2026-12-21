# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import builtins
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from vllm.config import set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.gdn import (
    flashkda as flashkda_module,
)
from vllm.model_executor.layers.mamba.gdn import (
    kimi_gdn_linear_attn,
)
from vllm.model_executor.layers.mamba.gdn.flashkda import (
    _load_softplus_flashkda,
    flashkda_prefill,
    supports_softplus_flashkda,
)
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
    KimiGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.models.kimi_k3.nvidia.ops.third_party import kda as kda_ops
from vllm.models.kimi_k3.nvidia.ops.third_party.kda import (
    chunk_kda_with_fused_gate,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.workspace import init_workspace_manager

DEVICE = current_platform.device_type


def _softplus_flashkda_inputs(length=64, device=DEVICE):
    torch.manual_seed(121)
    q, k, v, raw_g = [
        torch.randn(1, length, 16, 128, dtype=torch.bfloat16, device=device)
        for _ in range(4)
    ]
    raw_beta = torch.randn(1, length, 16, dtype=torch.bfloat16, device=device)
    a_log = torch.randn(16, dtype=torch.float32, device=device) * 0.5
    dt_bias = torch.randn(16 * 128, dtype=torch.float32, device=device) * 0.1
    initial_state = torch.randn(1, 16, 128, 128, dtype=torch.float32, device=device)
    cu_seqlens = torch.tensor([0, length], dtype=torch.int32, device=device)
    return q, k, v, raw_g, raw_beta, a_log, dt_bias, initial_state, cu_seqlens


def _triton_prefill(q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens):
    return chunk_kda_with_fused_gate(
        q=q,
        k=k,
        v=v,
        raw_g=g,
        raw_beta=beta,
        A_log=a_log,
        g_bias=dt_bias,
        lower_bound=None,
        initial_state=initial_state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
    )


_KIMI_PREFIX = "model.layers.0.linear_attn"


def _make_kimi_layer(backend, conv_state, recurrent_state, weights, apc=False):
    cfg = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B",
        block_size=16,
        dtype="bfloat16",
        max_model_len=512,
        max_num_seqs=4,
        max_num_batched_tokens=256,
    )
    cfg.additional_config = {"kda_prefill_backend": backend}
    cfg.cache_config.enable_prefix_caching = apc
    cfg.cache_config.mamba_ssm_cache_dtype = "float32"
    config = KimiLinearConfig(
        hidden_size=64,
        linear_attn_config={
            "kda_layers": [0],
            "full_attn_layers": [],
            "num_heads": 16,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
        },
    )
    with (
        set_current_vllm_config(cfg),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        layer = KimiGatedDeltaNetAttention(config, cfg, prefix=_KIMI_PREFIX)
    a_log, dt_bias, conv_weight = weights
    layer.load_state_dict(
        {"A_log": a_log, "dt_bias": dt_bias, "conv1d.weight": conv_weight},
        strict=False,
    )
    layer.o_norm.weight.data.fill_(1)
    layer.kv_cache = (conv_state, recurrent_state)
    return cfg, layer


def _make_kimi_metadata(cfg, batch):
    device = torch.device("cuda")
    conv_shape, ssm_shape = MambaStateShapeCalculator.kda_state_shape(
        1, 16, 128, conv_kernel_size=4
    )
    builder = GDNAttentionMetadataBuilder(
        MambaSpec(
            block_size=16,
            shapes=(conv_shape, ssm_shape),
            dtypes=(torch.bfloat16, torch.float32),
        ),
        [_KIMI_PREFIX],
        cfg,
        device,
    )
    common = create_common_attn_metadata(
        batch, 16, device, arange_block_indices=True
    ).replace(
        is_prefilling=torch.tensor([length > 1 for length in batch.query_lens]),
    )
    common = common.replace(block_table_tensor=common.block_table_tensor + 1)
    with set_current_vllm_config(cfg):
        metadata = builder.build(0, common)
    return metadata


def _run_kimi_layer(layer, cfg, metadata, mixed_qkv, g, beta):
    out = torch.empty(
        (1, mixed_qkv.shape[0], 16, 128),
        dtype=torch.bfloat16,
        device=mixed_qkv.device,
    )
    with (
        set_current_vllm_config(cfg),
        set_forward_context({_KIMI_PREFIX: metadata}, cfg),
    ):
        layer._forward(
            mixed_qkv.clone(), g.clone(), torch.zeros_like(g), beta.clone(), out
        )
    return out


def _kimi_test_inputs(batch):
    torch.manual_seed(319)
    device = torch.device("cuda")
    pool_size = batch.batch_size * ((max(batch.seq_lens) + 15) // 16) + 1
    conv_shape, ssm_shape = MambaStateShapeCalculator.kda_state_shape(
        1, 16, 128, conv_kernel_size=4
    )
    conv_state = torch.randn(
        pool_size, *conv_shape, dtype=torch.bfloat16, device=device
    )
    recurrent_state = (
        torch.randn(pool_size, *ssm_shape, dtype=torch.float32, device=device) * 0.05
    )
    a_log = torch.randn(16, dtype=torch.float32, device=device) * 0.1 - 0.5
    dt_bias = torch.randn(16 * 128, dtype=torch.float32, device=device) * 0.1
    conv_weight = torch.randn(3 * 16 * 128, 1, 4, device=device) * 0.1
    mixed_qkv = torch.randn(
        batch.compute_num_tokens(), 3 * 16 * 128, dtype=torch.bfloat16, device=device
    )
    g = torch.randn(
        1, batch.compute_num_tokens(), 16, 128, dtype=torch.bfloat16, device=device
    )
    beta = torch.randn(
        1, batch.compute_num_tokens(), 16, dtype=torch.bfloat16, device=device
    )
    decode_qkv = torch.randn(
        batch.batch_size, 3 * 16 * 128, dtype=torch.bfloat16, device=device
    )
    decode_g = torch.randn(
        1, batch.batch_size, 16, 128, dtype=torch.bfloat16, device=device
    )
    decode_beta = torch.randn(
        1, batch.batch_size, 16, dtype=torch.bfloat16, device=device
    )
    return (
        conv_state,
        recurrent_state,
        (a_log, dt_bias, conv_weight),
        (mixed_qkv, g, beta),
        (decode_qkv, decode_g, decode_beta),
    )


def _assert_kimi_batch_matches_triton(batch, apc=False, decode=False):
    conv_state, recurrent_state, weights, inputs, decode_inputs = _kimi_test_inputs(
        batch
    )
    results = []
    for backend in ("triton", "flashkda"):
        cfg, layer = _make_kimi_layer(
            backend,
            conv_state.clone(),
            recurrent_state.clone(),
            weights,
            apc=apc,
        )
        metadata = _make_kimi_metadata(cfg, batch)
        prefill_out = _run_kimi_layer(layer, cfg, metadata, *inputs)
        decode_out = None
        if decode:
            decode_batch = BatchSpec(
                seq_lens=[length + 1 for length in batch.seq_lens],
                query_lens=[1] * batch.batch_size,
            )
            decode_metadata = _make_kimi_metadata(cfg, decode_batch)
            decode_out = _run_kimi_layer(layer, cfg, decode_metadata, *decode_inputs)
        results.append((prefill_out, *layer.kv_cache, decode_out))

    (
        (expected_out, expected_conv, expected_state, expected_decode),
        (
            actual_out,
            actual_conv,
            actual_state,
            actual_decode,
        ),
    ) = results
    torch.testing.assert_close(actual_conv, expected_conv, atol=0, rtol=0)
    torch.testing.assert_close(actual_out, expected_out, atol=0.03, rtol=0.03)
    torch.testing.assert_close(actual_state, expected_state, atol=0.03, rtol=0.03)
    if decode:
        torch.testing.assert_close(actual_decode, expected_decode, atol=0.03, rtol=0.03)


@pytest.mark.parametrize("length", [15, 16, 17, 65, 79, 129])
@torch.inference_mode()
def test_kimi_layer_prefix_tail_matches_triton_and_decode(
    dist_init, monkeypatch, length
):
    if current_platform.get_device_capability() != (9, 0):
        pytest.skip("Shared Kimi softplus FlashKDA requires SM90")
    init_workspace_manager(torch.device("cuda"))
    flashkda_lengths = []
    triton_lengths = []
    original_flashkda = kimi_gdn_linear_attn.flashkda_prefill
    original_triton = kda_ops.chunk_kda_with_fused_gate

    def record_flashkda(q, *args, **kwargs):
        flashkda_lengths.append(q.shape[1])
        return original_flashkda(q, *args, **kwargs)

    def record_triton(*args, **kwargs):
        triton_lengths.append(kwargs["q"].shape[1])
        return original_triton(*args, **kwargs)

    monkeypatch.setattr(kimi_gdn_linear_attn, "flashkda_prefill", record_flashkda)
    monkeypatch.setattr(kda_ops, "chunk_kda_with_fused_gate", record_triton)
    batch = BatchSpec(seq_lens=[length + 37], query_lens=[length])
    _assert_kimi_batch_matches_triton(batch, decode=True)

    prefix_len = length - length % 16
    assert flashkda_lengths == ([] if prefix_len == 0 else [prefix_len])
    expected_triton = [length]
    if prefix_len != length:
        expected_triton.append(length - prefix_len)
    assert triton_lengths == expected_triton


@pytest.mark.parametrize(
    "query_lens,apc",
    [([65, 79], False), ([79], True)],
    ids=["multiple_requests", "apc"],
)
@torch.inference_mode()
def test_kimi_layer_non_aligned_fallbacks_match_triton(
    dist_init, monkeypatch, query_lens, apc
):
    if current_platform.get_device_capability() != (9, 0):
        pytest.skip("Shared Kimi softplus FlashKDA requires SM90")
    init_workspace_manager(torch.device("cuda"))
    flashkda_calls = 0
    original_flashkda = kimi_gdn_linear_attn.flashkda_prefill

    def record_flashkda(*args, **kwargs):
        nonlocal flashkda_calls
        flashkda_calls += 1
        return original_flashkda(*args, **kwargs)

    monkeypatch.setattr(kimi_gdn_linear_attn, "flashkda_prefill", record_flashkda)
    batch = BatchSpec(
        seq_lens=[length + 37 for length in query_lens], query_lens=query_lens
    )
    _assert_kimi_batch_matches_triton(batch, apc=apc)
    assert flashkda_calls == 0


def test_softplus_flashkda_capture_check_without_cuda_driver(monkeypatch):
    inputs = _softplus_flashkda_inputs(device="cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        Mock(side_effect=AssertionError("capture query must not run without CUDA")),
    )
    assert not supports_softplus_flashkda(*inputs, None, None)


def test_softplus_flashkda_graph_capture_mock(monkeypatch):
    inputs = _softplus_flashkda_inputs(device="cpu")
    capturing = Mock(return_value=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", capturing)
    assert not supports_softplus_flashkda(*inputs, None, None)
    capturing.assert_called_once_with()


@pytest.mark.parametrize(
    "schema,expected",
    [
        (
            "_flashkda_C::fwd(Tensor q, float? lower_bound, Tensor cu_seqlens) -> ()",
            True,
        ),
        (
            "_flashkda_C::fwd(Tensor q, float lower_bound, Tensor cu_seqlens) -> ()",
            False,
        ),
    ],
    ids=["stable", "legacy"],
)
def test_softplus_flashkda_abi_detection(monkeypatch, schema, expected):
    ops = Mock()
    ops._flashkda_C.fwd.default._schema = schema
    monkeypatch.setattr(flashkda_module.torch, "ops", ops)
    monkeypatch.setitem(sys.modules, "vllm._flashkda_C", ModuleType("flashkda"))
    assert _load_softplus_flashkda() == expected


def test_softplus_flashkda_missing_dependency(monkeypatch):
    real_import = builtins.__import__

    def import_without_flashkda(name, *args, **kwargs):
        if name == "vllm._flashkda_C":
            raise ImportError("FlashKDA is unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "vllm._flashkda_C", raising=False)
    monkeypatch.setattr(builtins, "__import__", import_without_flashkda)
    assert not _load_softplus_flashkda()


@torch.inference_mode()
def test_kimi_layer_legacy_abi_falls_back_to_triton(dist_init, monkeypatch):
    if current_platform.get_device_capability() != (9, 0):
        pytest.skip("Shared Kimi softplus FlashKDA requires SM90")
    init_workspace_manager(torch.device("cuda"))
    monkeypatch.setattr(kimi_gdn_linear_attn, "_load_softplus_flashkda", lambda: False)
    monkeypatch.setattr(
        kimi_gdn_linear_attn,
        "flashkda_prefill",
        Mock(side_effect=AssertionError("legacy FlashKDA ABI must not execute")),
    )
    _assert_kimi_batch_matches_triton(BatchSpec(seq_lens=[101], query_lens=[64]))


def test_softplus_flashkda_support_boundaries():
    inputs = _softplus_flashkda_inputs()
    q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens = inputs
    expected = current_platform.get_device_capability() == (9, 0)
    assert supports_softplus_flashkda(*inputs, None, None) == expected
    assert not supports_softplus_flashkda(*inputs, -5.0, None)
    assert not supports_softplus_flashkda(*inputs, None, object())
    assert not supports_softplus_flashkda(
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        initial_state.to(torch.bfloat16),
        cu_seqlens,
        None,
        None,
    )
    assert not supports_softplus_flashkda(
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        initial_state,
        torch.tensor([0, 16, 64], dtype=torch.int32, device=DEVICE),
        None,
        None,
    )
    assert not supports_softplus_flashkda(
        *inputs[:-1], cu_seqlens.to(torch.int64), None, None
    )
    assert not supports_softplus_flashkda(*inputs[:-1], cu_seqlens.cpu(), None, None)


@pytest.mark.parametrize("length", [15, 16, 17, 65, 79, 129])
@torch.inference_mode()
def test_flashkda_softplus_matches_triton_with_state_handoff(length):
    if current_platform.get_device_capability() != (9, 0):
        pytest.skip("Shared Kimi softplus FlashKDA requires SM90")
    q, k, v, raw_g, raw_beta, a_log, dt_bias, initial_state, cu_seqlens = (
        _softplus_flashkda_inputs(length=length)
    )
    expected_out, expected_state = _triton_prefill(
        q, k, v.clone(), raw_g, raw_beta, a_log, dt_bias, initial_state, cu_seqlens
    )
    import vllm._flashkda_C  # noqa: F401

    workspace = torch.empty(
        torch.ops._flashkda_C.get_workspace_size(q.shape[1], 16, 1),
        dtype=torch.uint8,
        device=DEVICE,
    )
    outputs = []
    state = initial_state
    prefix_len = length - length % 16
    boundaries = list(range(0, prefix_len, 32)) + [prefix_len]
    if prefix_len < length:
        boundaries.append(length)
    for start, end in zip(boundaries, boundaries[1:]):
        chunk_cu_seqlens = torch.tensor(
            [0, end - start], dtype=torch.int32, device=DEVICE
        )
        if end <= prefix_len:
            out = torch.empty_like(v[:, start:end])
            final_state = torch.empty_like(initial_state)
            actual_out, state = flashkda_prefill(
                q[:, start:end],
                k[:, start:end],
                v[:, start:end],
                raw_g[:, start:end],
                raw_beta[:, start:end],
                a_log,
                dt_bias,
                None,
                state,
                chunk_cu_seqlens,
                out,
                final_state,
                workspace,
            )
        else:
            actual_out, state = _triton_prefill(
                q[:, start:end],
                k[:, start:end],
                v[:, start:end].clone(),
                raw_g[:, start:end],
                raw_beta[:, start:end],
                a_log,
                dt_bias,
                state,
                None,
            )
        outputs.append(actual_out)
    actual_out = torch.cat(outputs, dim=1)
    torch.testing.assert_close(actual_out, expected_out, atol=0.03, rtol=0.03)
    torch.testing.assert_close(state, expected_state, atol=0.03, rtol=0.03)


@pytest.mark.parametrize("length", [64, 65])
@torch.inference_mode()
def test_capture_falls_back_to_triton_and_replays_changed_inputs(length):
    if current_platform.get_device_capability() != (9, 0):
        pytest.skip("Shared Kimi softplus FlashKDA requires SM90")
    import vllm._flashkda_C  # noqa: F401

    inputs = _softplus_flashkda_inputs(length=length)
    q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens = inputs
    workspace = torch.empty(
        torch.ops._flashkda_C.get_workspace_size(q.shape[1], 16, 1),
        dtype=torch.uint8,
        device=DEVICE,
    )
    capture_selection = []

    def run():
        use_flashkda = supports_softplus_flashkda(*inputs, None, None)
        if torch.cuda.is_current_stream_capturing():
            capture_selection.append(use_flashkda)
        if use_flashkda:
            out = torch.empty_like(v)
            final_state = torch.empty_like(initial_state)
            return flashkda_prefill(
                q,
                k,
                v,
                g,
                beta,
                a_log,
                dt_bias,
                None,
                initial_state,
                cu_seqlens,
                out,
                final_state,
                workspace,
            )
        return _triton_prefill(
            q, k, v, g, beta, a_log, dt_bias, initial_state, cu_seqlens
        )

    _triton_prefill(q, k, v.clone(), g, beta, a_log, dt_bias, initial_state, cu_seqlens)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual_out, actual_state = run()
    assert capture_selection == [False]
    workspace_ptr = workspace.data_ptr()

    for _ in range(2):
        with torch.no_grad():
            q.normal_()
            k.normal_()
            v.normal_()
            g.normal_()
            beta.normal_()
            initial_state.normal_()
        expected_out, expected_state = _triton_prefill(
            q, k, v.clone(), g, beta, a_log, dt_bias, initial_state, cu_seqlens
        )
        graph.replay()
        torch.testing.assert_close(actual_out, expected_out, atol=0, rtol=0)
        torch.testing.assert_close(actual_state, expected_state, atol=0, rtol=0)
        assert workspace.data_ptr() == workspace_ptr
