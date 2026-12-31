# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ling 3.0 Flash KDA dispatch, checkpoints and recurrent state updates."""

import pytest
import torch
import torch.nn.functional as F

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.config import CUDAGraphMode, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.parameter import BasevLLMParameter
from vllm.models.bailing_v3.common.kda import (
    BailingMoeV3KimiDeltaAttention,
    resolve_bailing_kda_prefill_backend,
)
from vllm.models.bailing_v3.common.ops.fused_recurrent import (
    fused_recurrent_kda,
    fused_recurrent_kda_packed_decode,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    compute_causal_conv1d_metadata,
)


@pytest.mark.parametrize(
    "dim,dtype,bound",
    [
        (64, torch.bfloat16, -5.0),
        (128, torch.float16, -5.0),
        (128, torch.bfloat16, None),
    ],
)
def test_flashkda_incompatible_inputs(dim, dtype, bound):
    assert resolve_bailing_kda_prefill_backend("auto", dim, dtype, bound) == "triton"
    with pytest.raises(ValueError, match="FlashKDA requires"):
        resolve_bailing_kda_prefill_backend("flashkda", dim, dtype, bound)


def _reference(qkv, g, beta, layer, state):
    # The test convolution has only its current-token tap set.
    taps = qkv.new_tensor([1.0, -1.0, 0.5])
    x = qkv.float().view(len(qkv), 3, 4, 128) * taps[:, None, None]
    q, k, v = F.silu(x).bfloat16().float().unbind(1)
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    gate = -5 * torch.sigmoid(
        layer.A_log.view(4, 1).exp() * (g.float() + layer.dt_bias.view(4, 128))
    )
    states, outputs = [], []
    for qi, ki, vi, gi, bi in zip(q, k, v, gate, beta.float().sigmoid()):
        state = state * gi.exp()[:, None, :]
        delta = (vi - (state * ki[:, None, :]).sum(-1)) * bi[:, None]
        state = state + delta[:, :, None] * ki[:, None, :]
        outputs.append((state * qi[:, None, :]).sum(-1) * 128**-0.5)
        states.append(state)
    return torch.stack(outputs), torch.stack(states)


def _check(actual, expected):
    error = torch.linalg.vector_norm(actual.float() - expected)
    assert error < 0.01 * torch.linalg.vector_norm(expected)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA KDA kernels")
@pytest.mark.parametrize("backend", ["triton", "flashkda"])
@pytest.mark.parametrize("conv_dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_bailing_kda_mixed_prefill_then_decode(
    dist_init, workspace_init, backend, conv_dtype
):
    from tests.v1.attention.utils import create_vllm_config

    if backend == "flashkda" and current_platform.get_device_capability().major not in (
        9,
        10,
        12,
    ):
        pytest.skip("FlashKDA requires SM90, SM10x or SM12x")

    torch.manual_seed(42)
    cfg = create_vllm_config(dtype="bfloat16", max_num_seqs=8)
    cfg.additional_config = {"kda_prefill_backend": backend}
    cfg.cache_config.enable_prefix_caching = True
    cfg.cache_config.mamba_cache_dtype = (
        "float32" if conv_dtype == torch.float32 else "bfloat16"
    )
    config = cfg.model_config.hf_config
    config.update(
        dict(
            hidden_size=64,
            num_attention_heads=4,
            head_dim=128,
            short_conv_kernel_size=4,
            no_kda_lora=True,
        )
    )
    device = torch.device("cuda")
    with (
        set_current_vllm_config(cfg),
        torch.device(device),
        set_default_torch_dtype(torch.bfloat16),
    ):
        layer = BailingMoeV3KimiDeltaAttention(
            config,
            model_config=cfg.model_config,
            cache_config=cfg.cache_config,
            prefix="model.layers.0.self_attn",
            num_speculative_tokens=1,
        )
    assert layer.kda_prefill_backend == backend
    assert layer.kda_decode_backend == "triton"  # TP8 has four local heads.
    weights = layer.conv1d.get_parameter("weight")
    assert isinstance(weights, BasevLLMParameter)
    # Q, K and V may arrive as [C, K] or [C, 1, K] checkpoint shards.
    for shard in (2, 0, 1):
        w = torch.zeros(512, 4, device=device)
        w[:, -1] = (1.0, -1.0, 0.5)[shard]
        weights.weight_loader(weights, w if shard == 1 else w.unsqueeze(1), shard)
    a_log = torch.empty(4, device=device).uniform_(-1, 0)
    checkpoint_a = a_log if backend == "triton" else a_log.view(1, 1, 4, 1)
    load_a_log = getattr(layer.A_log, "weight_loader", None)
    assert callable(load_a_log)
    load_a_log(layer.A_log, checkpoint_a)
    torch.testing.assert_close(layer.A_log, a_log.view(1, 1, 4, 1), rtol=0, atol=0)
    layer.dt_bias.uniform_(-1, 1)
    conv_shape, state_shape = layer.get_state_shape()
    conv = torch.zeros(5, *conv_shape, device=device, dtype=conv_dtype)
    state = torch.randn(5, *state_shape, device=device) * 0.01
    layer.kv_cache = (conv, state)
    null_state = state[NULL_BLOCK_ID].clone()

    def ids(*values):
        return torch.tensor(values, device=device, dtype=torch.int32)

    # Two speculative tokens use accepted slot 2, then 67 fresh prompt tokens
    # populate slot 3 and a prefix checkpoint at token 64 in slot 4.
    # A padded zero-length row must leave the reserved slot untouched.
    packed = torch.randn(70, 3 * 512 + 4, device=device, dtype=torch.bfloat16)
    qkv, beta = packed.split([3 * 512, 4], dim=-1)
    g = torch.randn(70, 4, 128, device=device, dtype=torch.bfloat16)
    spec, spec_states = _reference(qkv[:2], g[:2], beta[:2], layer, state[2])
    prompt, states = _reference(
        qkv[2:], g[2:], beta[2:], layer, torch.zeros_like(state[3])
    )
    nums, batch, offsets = compute_causal_conv1d_metadata(
        torch.tensor([0, 67, 67], dtype=torch.int32), device=device
    )
    meta = GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=67,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=1,
        num_spec_decode_tokens=2,
        num_actual_tokens=69,
        spec_sequence_masks=ids(1, 0, 0).bool(),
        spec_token_indx=ids(0, 1).long(),
        non_spec_token_indx=torch.arange(2, 69, device=device),
        spec_state_indices_tensor=ids(1, 2).view(1, 2),
        spec_query_start_loc=ids(0, 2),
        num_accepted_tokens=ids(2),
        non_spec_query_start_loc=ids(0, 67, 67),
        non_spec_state_indices_tensor=ids(3, NULL_BLOCK_ID),
        has_initial_state=ids(0, 0).bool(),
        checkpoint=MambaPrefillCheckpointMetadata(ids(64, 0), ids(4, NULL_BLOCK_ID)),
        nums_dict=nums,
        batch_ptr=batch,
        token_chunk_offset_ptr=offsets,
    )

    def run(meta, rows):
        out = torch.empty_like(g[rows]).unsqueeze(0)
        with (
            set_current_vllm_config(cfg),
            set_forward_context({layer.prefix: meta}, cfg),
        ):
            layer._forward(
                qkv[rows],
                g[rows].unsqueeze(0),
                beta[rows].unsqueeze(0),
                out,
            )
        return out[0]

    result = run(meta, slice(0, 69))
    torch.testing.assert_close(state[NULL_BLOCK_ID], null_state, rtol=0, atol=0)
    _check(result[:2], spec)
    _check(result[2:], prompt[:-1])
    _check(state[1:3], spec_states)
    _check(state[3], states[-2])
    _check(state[4], states[63])
    window = conv[4].T if is_conv_state_dim_first() else conv[4]
    torch.testing.assert_close(window[:3], qkv[63:66].to(conv_dtype), rtol=0, atol=0)

    # Resume the last three prompt tokens from the exported 64-token prefix.
    nums, batch, offsets = compute_causal_conv1d_metadata(
        torch.tensor([0, 3], dtype=torch.int32), device=device
    )
    resume = GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=3,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=3,
        non_spec_query_start_loc=ids(0, 3),
        non_spec_state_indices_tensor=ids(4),
        has_initial_state=ids(1).bool(),
        nums_dict=nums,
        batch_ptr=batch,
        token_chunk_offset_ptr=offsets,
    )
    _check(run(resume, slice(66, 69)), prompt[64:67])
    _check(state[4], states[66])

    decode = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=1,
        num_decode_tokens=1,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=1,
        non_spec_state_indices_tensor=ids(3),
        non_spec_query_start_loc=ids(0, 1),
    )
    _check(run(decode, slice(69, 70)), prompt[-1:])
    _check(state[3], states[-1])


def _decode_layer(cfg, heads, spec, backend, name):
    cfg.additional_config = {"kda_decode_backend": backend}
    config = cfg.model_config.hf_config
    config.update(
        dict(
            hidden_size=128,
            num_attention_heads=heads,
            head_dim=128,
            short_conv_kernel_size=4,
            no_kda_lora=True,
        )
    )
    device = torch.device("cuda")
    with (
        set_current_vllm_config(cfg),
        torch.device(device),
        set_default_torch_dtype(torch.bfloat16),
    ):
        return BailingMoeV3KimiDeltaAttention(
            config,
            model_config=cfg.model_config,
            cache_config=cfg.cache_config,
            prefix=f"model.layers.{name}.self_attn",
            num_speculative_tokens=spec,
        )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA graph capture")
@pytest.mark.parametrize("mode", [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL])
@torch.inference_mode()
def test_bailing_kda_graph_replay(dist_init, workspace_init, mode):
    """Replay uses the current request's slot, including on a piecewise break."""
    from tests.v1.attention.utils import create_vllm_config
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    torch.manual_seed(42)
    cfg = create_vllm_config(dtype="bfloat16", max_num_seqs=4)
    layer = _decode_layer(cfg, 4, 0, "triton", 0)
    for param in layer.parameters():
        param.uniform_(-0.2, 0.2)
    device = torch.device("cuda")
    finalize_model_weights(layer, device)
    initial = tuple(
        torch.randn(3, *shape, device=device, dtype=dtype) * 0.01
        for shape, dtype in zip(
            layer.get_state_shape(), layer.get_state_dtype(), strict=True
        )
    )
    layer.kv_cache = tuple(x.clone() for x in initial)
    hidden = torch.randn(1, 128, device=device, dtype=torch.bfloat16)
    pos = torch.zeros(1, device=device, dtype=torch.long)
    out = torch.empty_like(hidden)

    def metadata(slot):
        return GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=1,
            num_decode_tokens=1,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=1,
            non_spec_state_indices_tensor=torch.tensor(
                [slot], device=device, dtype=torch.int32
            ),
            non_spec_query_start_loc=torch.tensor(
                [0, 1], device=device, dtype=torch.int32
            ),
        )

    def context(meta):
        return set_forward_context(
            {layer.prefix: meta}, cfg, cudagraph_runtime_mode=mode
        )

    def reset():
        for active, saved in zip(layer.kv_cache, initial, strict=True):
            active.copy_(saved)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with set_current_vllm_config(cfg), torch.cuda.stream(stream):
        first, second = metadata(1), metadata(2)
        with context(first):
            for _ in range(3):
                layer(hidden, pos, out)
            capture = BreakableCUDAGraphCapture()
            with capture:
                layer(hidden, pos, out)
        assert capture.num_eager_breaks == int(mode == CUDAGraphMode.PIECEWISE)
        hidden.normal_()
        reset()
        with context(second):
            layer(hidden, pos, out)
            expected = out.clone()
            expected_state = tuple(x.clone() for x in layer.kv_cache)
            reset()
            out.fill_(torch.nan)
            if mode == CUDAGraphMode.FULL:
                # Full replay reads the static slot buffer populated by the runner.
                first.non_spec_state_indices_tensor.copy_(
                    second.non_spec_state_indices_tensor
                )
            capture.replay()
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            for active, saved in zip(layer.kv_cache, expected_state, strict=True):
                torch.testing.assert_close(active, saved, rtol=0, atol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA KDA kernels")
@pytest.mark.parametrize("heads,spec", [(4, 0), (8, 2), (16, 8)])
def test_bailing_flashinfer_fallback(dist_init, workspace_init, heads, spec):
    from tests.v1.attention.utils import create_vllm_config

    cfg = create_vllm_config(dtype="bfloat16", max_num_seqs=8)
    assert _decode_layer(cfg, heads, spec, "auto", 0).kda_decode_backend == "triton"
    with pytest.raises(ValueError, match="FlashInfer KDA decode requires"):
        _decode_layer(cfg, heads, spec, "flashinfer", 1)


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(100),
    reason="FlashInfer fused KDA requires SM10x",
)
@pytest.mark.parametrize("heads,spec", [(8, 0), (16, 0), (32, 0), (16, 2), (32, 2)])
@torch.inference_mode()
def test_bailing_flashinfer_matches_triton(dist_init, workspace_init, heads, spec):
    from tests.v1.attention.utils import create_vllm_config
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    torch.manual_seed(42)
    cfg = create_vllm_config(dtype="bfloat16", max_num_seqs=8)
    device = torch.device("cuda")
    layers = [
        _decode_layer(cfg, heads, spec, backend, i)
        for i, backend in enumerate(("triton", "auto"))
    ]
    ref, fused = layers
    assert ref.kda_decode_backend == "triton"
    assert fused.kda_decode_backend == "flashinfer"
    for param in ref.parameters():
        param.uniform_(-0.2, 0.2)
    fused.load_state_dict(ref.state_dict())
    finalize_model_weights(fused, device)

    def ids(*values):
        return torch.tensor(values, device=device, dtype=torch.int32)

    cache = tuple(
        torch.randn(7, *shape, device=device, dtype=dtype) * 0.1
        for shape, dtype in zip(
            ref.get_state_shape(), ref.get_state_dtype(), strict=True
        )
    )
    for layer in layers:
        layer.kv_cache = tuple(t.clone() for t in cache)

    if spec:
        meta = GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=2,
            num_spec_decode_tokens=6,
            num_actual_tokens=6,
            spec_sequence_masks=ids(1, 1).bool(),
            spec_query_start_loc=ids(0, 3, 6),
            spec_state_indices_tensor=ids(1, 2, 3, 4, 5, 6).view(2, 3),
            num_accepted_tokens=ids(1, 2),
        )
    else:
        # The paged block table can supply a strided column and a padding row.
        meta = GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=2,
            num_decode_tokens=2,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=3,
            non_spec_state_indices_tensor=ids(2, 6, 1, 5, NULL_BLOCK_ID, 4)[::2],
            non_spec_query_start_loc=ids(0, 1, 2, 2),
        )
    pos = torch.arange(meta.num_actual_tokens, device=device)
    for step in range(3):
        if step == 1:
            # Reload both derived weights before continuing from the live cache.
            ref.conv1d.get_parameter("weight").neg_()
            ref.o_norm.weight.mul_(0.5)
            fused.load_state_dict(ref.state_dict())
            finalize_model_weights(fused, device)
        hidden = torch.randn(len(pos), 128, device=device, dtype=torch.bfloat16)
        outputs = []
        for layer in layers:
            out = torch.empty_like(hidden)
            with (
                set_current_vllm_config(cfg),
                set_forward_context({layer.prefix: meta}, cfg),
            ):
                layer(hidden, pos, out)
            outputs.append(out)
        _check(outputs[1], outputs[0].float())
        torch.testing.assert_close(fused.kv_cache[0], ref.kv_cache[0], atol=0, rtol=0)
        _check(fused.kv_cache[1][1:], ref.kv_cache[1][1:])
        for actual, initial in zip(fused.kv_cache, cache, strict=True):
            torch.testing.assert_close(actual[0], initial[0], atol=0, rtol=0)


def test_empty_packed_decode():
    state = torch.ones(2, 4, 128, 128)
    out = torch.empty(1, 0, 4, 128)
    result, updated = fused_recurrent_kda_packed_decode(
        torch.empty(0, 3 * 512),
        torch.empty_like(out),
        torch.empty(1, 0, 4),
        torch.zeros(4),
        torch.zeros(512),
        -5.0,
        state,
        torch.empty(0, dtype=torch.int32),
        out=out,
    )
    assert result is out and updated is state
    torch.testing.assert_close(updated, torch.ones_like(state))


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Triton KDA kernels")
@pytest.mark.parametrize("lower_bound", [-5.0, None])
@torch.inference_mode()
def test_strided_kda_decode(lower_bound):
    torch.manual_seed(42)
    with torch.device("cuda"):
        packed = torch.randn(3, 3 * 256 + 2, dtype=torch.bfloat16)
        mixed, beta = packed.split([3 * 256, 2], dim=-1)
        g = torch.randn(1, 3, 2, 128, dtype=torch.bfloat16)
        a, bias = torch.randn(2), torch.randn(2, 128)
        state = torch.randn(4, 2, 128, 128) * 0.1
        slots = torch.tensor([3, 0, 1], dtype=torch.int32)
        loc = torch.arange(4, dtype=torch.int32)

    q, k, v = [x.view_as(g) for x in mixed.chunk(3, dim=-1)]
    qf, kf = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
    logits = g.float() + bias
    scale = a[:, None].exp()
    if lower_bound is None:
        gate = -scale * F.softplus(logits)
    else:
        gate = lower_bound * torch.sigmoid(scale * logits)
    h = state[slots] * gate[0].exp().unsqueeze(-2)
    delta = v[0].float() - (h * kf[0].unsqueeze(-2)).sum(-1)
    delta *= beta.float().sigmoid().unsqueeze(-1)
    h += delta.unsqueeze(-1) * kf[0].unsqueeze(-2)
    expected = (h * qf[0].unsqueeze(-2)).sum(-1) * 128**-0.5
    expected[1].zero_()
    expected_state = state.clone()
    expected_state[3], expected_state[1] = h[0], h[2]

    for packed_decode in (True, False):
        buf = torch.full_like(g, torch.nan)
        args = (g, beta.unsqueeze(0), a, bias, lower_bound, state.clone())
        if packed_decode:
            out, cache = fused_recurrent_kda_packed_decode(mixed, *args, slots, out=buf)
        else:
            out, cache = fused_recurrent_kda(q, k, v, *args, loc, slots, out=buf)
        assert out is buf
        torch.testing.assert_close(out[0].float(), expected, atol=1e-5, rtol=0.005)
        torch.testing.assert_close(cache, expected_state, atol=1e-6, rtol=1e-5)


def test_kda_state_uses_checkpoint_head_dim_with_native_config(tmp_path):
    from transformers import BailingHybridConfig

    from vllm.config import CacheConfig, DeviceConfig, ModelConfig, VllmConfig
    from vllm.models.bailing_v3 import BailingMoeV3ForCausalLM

    BailingHybridConfig(
        architectures=["BailingMoeV3ForCausalLM"],
        head_dim=128,
        qk_rope_head_dim=64,
        num_attention_heads=16,
    ).save_pretrained(tmp_path)
    vllm_config = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), skip_tokenizer_init=True),
        device_config=DeviceConfig("cpu"),
        cache_config=CacheConfig(enable_prefix_caching=False),
    )

    shapes = BailingMoeV3ForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    assert shapes == ((3, 3 * 16 * 128), (16, 128, 128))
