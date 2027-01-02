# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.model_executor.layers.mamba.mamba_utils import (
    get_conv_state_layout,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.short_conv import ShortConv
from vllm.platforms import current_platform
from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionMetadata
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

if not current_platform.is_cuda_alike():
    pytest.skip("ShortConv checkpoints need the Triton path", allow_module_level=True)

DIM, L_CACHE, PREFIX = 64, 3, "short_conv"


@pytest.fixture(autouse=True)
def mock_dist():
    with (
        patch(
            "vllm.model_executor.layers.linear.get_tensor_model_parallel_rank",
            return_value=0,
        ),
        patch(
            "vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size",
            return_value=1,
        ),
        patch(
            "vllm.distributed.parallel_state.model_parallel_is_initialized",
            return_value=True,
        ),
        patch(
            "vllm.distributed.parallel_state.get_tp_group",
            return_value=MagicMock(rank_in_group=0),
        ),
    ):
        yield


def _forward(
    layer,
    vllm_config,
    hidden,
    num_decodes,
    prefill_lens,
    slots,
    ckpt,
    has_init=None,
    output=None,
):
    """Run one step: `num_decodes` decode tokens, then the prefills."""
    device = hidden.device
    qsl_p = torch.tensor([0, *prefill_lens], dtype=torch.int32).cumsum(0)
    nums_dict = batch_ptr = offset_ptr = None
    if prefill_lens:
        nums_dict, batch_ptr, offset_ptr = compute_causal_conv1d_metadata(
            qsl_p.to(torch.int32), device=device
        )
    num_prefills = len(prefill_lens)
    if has_init is None:
        has_init = [False] * num_prefills
    metadata = ShortConvAttentionMetadata(
        num_prefills=num_prefills,
        num_prefill_tokens=sum(prefill_lens),
        num_decodes=num_decodes,
        num_decode_tokens=num_decodes,
        num_reqs=num_decodes + num_prefills,
        has_initial_states_p=torch.tensor(has_init, dtype=torch.bool, device=device),
        query_start_loc_p=qsl_p.to(torch.int32).to(device),
        state_indices_tensor_p=torch.tensor(
            slots[num_decodes:], dtype=torch.int32, device=device
        ),
        state_indices_tensor_d=torch.tensor(
            slots[:num_decodes], dtype=torch.int32, device=device
        ).view(-1, 1),
        query_start_loc_d=None,
        num_accepted_tokens=None,
        seq_lens=torch.tensor([1] * num_decodes + list(prefill_lens), device=device),
        nums_dict=nums_dict,
        batch_ptr=batch_ptr,
        token_chunk_offset_ptr=offset_ptr,
        checkpoint=ckpt,
    )
    output = torch.empty_like(hidden) if output is None else output
    with set_forward_context({PREFIX: metadata}, vllm_config):
        layer.forward_cuda(hidden, output)


@pytest.fixture(params=["SD", "DS"])
def conv_layout(request, monkeypatch):
    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", request.param)
    get_conv_state_layout.cache_clear()
    yield
    get_conv_state_layout.cache_clear()


@pytest.mark.usefixtures("conv_layout")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefill_exports_conv_window_at_checkpoint(dtype):
    """A checkpoint holds the conv state of the prefill stopped at its offset.

    A decode leads the batch, so the prefills' inputs start after its token.
    Nothing else in the cache changes.
    """
    device = torch.device(current_platform.device_type)
    vllm_config = VllmConfig(compilation_config=CompilationConfig())
    config = SimpleNamespace(conv_L_cache=L_CACHE, conv_bias=False)
    with set_current_vllm_config(vllm_config):
        layer = ShortConv(config=config, dim=DIM, layer_idx=0, prefix=PREFIX)
    layer.to(device=device, dtype=dtype)
    torch.manual_seed(0)
    for p in layer.parameters():
        torch.nn.init.normal_(p)

    dim_first = is_conv_state_dim_first()
    shape = (8, DIM, L_CACHE - 1) if dim_first else (8, L_CACHE - 1, DIM)
    initial = torch.randn(shape, device=device, dtype=dtype)
    layer.kv_cache = (initial.clone(),)

    def run(hidden, num_decodes, prefill_lens, slots, ckpt=None):
        layer.kv_cache[0].copy_(initial)
        _forward(layer, vllm_config, hidden, num_decodes, prefill_lens, slots, ckpt)
        state = layer.kv_cache[0].clone()
        return state if dim_first else state.transpose(-1, -2)

    prefill_lens, offsets, ckpt_slots = [200, 130], [64, 128], [5, 6]
    hidden = torch.randn(1 + sum(prefill_lens), DIM, device=device, dtype=dtype)
    ckpt = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor(offsets, dtype=torch.int32, device=device),
        state_indices=torch.tensor(ckpt_slots, dtype=torch.int32, device=device),
        offsets=offsets,
    )
    without_checkpoint = run(hidden, 1, prefill_lens, [1, 2, 3])
    with_checkpoint = run(hidden, 1, prefill_lens, [1, 2, 3], ckpt)

    starts = [1, 1 + prefill_lens[0]]
    for start, offset, slot in zip(starts, offsets, ckpt_slots):
        stopped = run(hidden[start : start + offset], 0, [offset], [7])
        torch.testing.assert_close(with_checkpoint[slot], stopped[7])
        with_checkpoint[slot] = without_checkpoint[slot]
    torch.testing.assert_close(with_checkpoint, without_checkpoint, rtol=0, atol=0)


def _bits(t):
    # int16/int32 view: unlike torch.equal, tells +0 from -0
    return t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)


def _layer(vllm_config, l_cache, dtype, device):
    config = SimpleNamespace(conv_L_cache=l_cache, conv_bias=False)
    with set_current_vllm_config(vllm_config):
        layer = ShortConv(config=config, dim=DIM, layer_idx=0, prefix=PREFIX)
    layer.to(device=device, dtype=dtype)
    torch.manual_seed(0)
    for p in layer.parameters():
        torch.nn.init.normal_(p)
    return layer


@pytest.mark.usefixtures("conv_layout")
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("l_cache", [2, 4, 7])
def test_fused_prefill_gates_match_unfused(l_cache, cache_dtype, monkeypatch):
    """bf16 model: three steps (prefill-only; decode + chunked and new
    prefills with mixed initial states; decode-only), fused against unfused.

    Outputs and the whole conv cache agree bit for bit after every step. A
    float32 conv cache takes the unfused path and still runs.
    """
    device = torch.device(current_platform.device_type)
    vllm_config = VllmConfig(compilation_config=CompilationConfig())
    layer = _layer(vllm_config, l_cache, torch.bfloat16, device)
    dim_first = is_conv_state_dim_first()
    shape = (8, DIM, l_cache - 1) if dim_first else (8, l_cache - 1, DIM)
    initial = torch.randn(shape, device=device).to(cache_dtype)

    import vllm.model_executor.layers.mamba.short_conv as short_conv_mod

    gated_calls = []
    conv_fn = short_conv_mod.causal_conv1d_fn

    def spy(*args, **kwargs):
        gated_calls.append(kwargs.get("gate_b") is not None)
        return conv_fn(*args, **kwargs)

    monkeypatch.setattr(short_conv_mod, "causal_conv1d_fn", spy)
    steps = [  # (num_decodes, prefill_lens, slots, has_init)
        (0, [200, 7, 130], [1, 2, 3], [False, False, False]),
        (1, [50, 9, 33], [1, 2, 3, 4], [True, True, False]),
        (4, [], [1, 2, 3, 4], []),
    ]
    outputs = {}
    for fused in (True, False):
        if not fused:
            monkeypatch.setattr(
                ShortConv, "_fuse_prefill_gates", staticmethod(lambda *a: False)
            )
        layer.kv_cache = (initial.clone(),)
        torch.manual_seed(1)
        outs = []
        for num_decodes, lens, slots, has_init in steps:
            hidden = torch.randn(
                num_decodes + sum(lens), DIM, device=device, dtype=torch.bfloat16
            )
            output = torch.empty_like(hidden)
            _forward(
                layer,
                vllm_config,
                hidden,
                num_decodes,
                lens,
                slots,
                None,
                has_init=has_init,
                output=output,
            )
            outs.append((output.clone(), layer.kv_cache[0].clone()))
        outputs[fused] = outs
    fused_used = gated_calls[: len(gated_calls) // 2]
    expect_fused = current_platform.is_cuda() and cache_dtype == torch.bfloat16
    assert fused_used == [expect_fused] * 2
    assert not any(gated_calls[len(gated_calls) // 2 :])
    for (o_f, s_f), (o_u, s_u) in zip(outputs[True], outputs[False]):
        assert torch.equal(_bits(o_f), _bits(o_u))
        assert torch.equal(_bits(s_f), _bits(s_u))
