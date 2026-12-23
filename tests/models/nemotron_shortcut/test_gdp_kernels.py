# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP prefill (the mixer's `gdp_prefill`), FlashInfer's decode/verify kernel
and the MTP verify's CUDA recurrence in the mixer's argument layout, against the
recurrence: per token the state decays once, takes `num_householder` beta-gated
delta steps, and is read out with the query."""

import threading

import pytest
import torch
import torch.nn.functional as F

from tests.config_utils import create_test_model_config
from tests.utils import multi_gpu_only
from vllm.config import SpeculativeConfig, get_current_vllm_config
from vllm.config.mamba import MambaConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointExporter,
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.models.nemotron_shortcut.nvidia import (
    gdp,
    gdp_prefill_fast,
    gdp_recur,
    gdp_series,
)
from vllm.models.nemotron_shortcut.nvidia.gdp import (
    NemotronShortcutGDPMixer,
    gdp_prefill,
    gdp_state_dtype,
    missing_gdp_kernels,
    plan_gdp_checkpoint_split,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

from .utils import build, make_config

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not any(current_platform.is_device_capability(cap) for cap in (90, 100, 103))
    or bool(missing_gdp_kernels()),
    reason="needs FlashInfer's GDP kernels on SM90 or SM10x",
)
KEY, VALUE = 128, 64  # the head widths the decode kernel serves


@pytest.fixture(autouse=True)
def _forward_context(dist_init, workspace_init):
    with torch.inference_mode(), set_forward_context(None, get_current_vllm_config()):
        yield


def _mixer(
    heads: int, num_householder: int = 2, prefix: str = "gdp"
) -> NemotronShortcutGDPMixer:
    config = make_config(
        gdp_num_heads=heads,
        gdp_num_groups=heads,
        gdp_head_dim=VALUE,
        gdp_key_head_dim=KEY,
        gdp_num_householder=num_householder,
    )
    return build(lambda: NemotronShortcutGDPMixer(config, prefix=prefix))


def _normalize(x: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    x = x.to(dtype)
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)


def _step(mixer, state, q, k, v, a, b, l2norm: bool = True):
    """One token of the recurrence over `state` [rows, heads, VALUE, KEY], in
    the state's dtype."""
    dtype = state.dtype

    def norm(x: torch.Tensor) -> torch.Tensor:
        return _normalize(x, dtype) if l2norm else x.to(dtype)

    A_log, dt_bias = mixer.A_log.to(dtype), mixer.dt_bias.to(dtype)
    decay = (-A_log.exp() * F.softplus(a.to(dtype) + dt_bias)).exp()
    state *= decay[:, :, None, None]
    for j in range(mixer.num_householder):
        key = norm(k[:, j])
        residual = v[:, j].to(dtype) - (state * key[:, :, None]).sum(-1)
        beta = b[:, j].to(dtype).sigmoid()[:, :, None]
        state += (beta * residual)[:, :, :, None] * key[:, :, None]
    return (state * norm(q)[:, :, None]).sum(-1) / KEY**0.5


@pytest.mark.parametrize("heads", [4, 10, 24])
@pytest.mark.parametrize("width", [1, 4, 8, 16])
@pytest.mark.parametrize("batch", [1, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_decode_kernel_matches_recurrence_and_scatter(width, batch, heads, dtype):
    """Decode and verify keep every accepted token's state snapshot, skip
    unallocated (-1) slots and leave the other slots alone, also in a graph.
    An FP16 pool rounds each stored snapshot to nearest."""
    from flashinfer.cake_gdp import cake_gated_delta_product_mtp

    mixer = _mixer(heads)
    device = mixer.A_log.device
    torch.manual_seed(123)
    heads, n = mixer.num_heads, mixer.num_householder
    q = torch.randn(batch, width, heads, KEY, device=device, dtype=torch.bfloat16)
    k = torch.randn(batch, width, n, heads, KEY, device=device, dtype=q.dtype)
    v = torch.randn(batch, width, n, heads, VALUE, device=device, dtype=q.dtype)
    a = torch.randn(batch, width, heads, device=device, dtype=q.dtype)
    b = torch.randn(batch, width, n, heads, device=device, dtype=q.dtype)
    pool = torch.randn(batch * (width + 1) + 1, heads, VALUE, KEY, device=device)
    pool = pool.to(dtype)
    original = pool.clone()
    read = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    slots = torch.arange(
        batch + 1, batch * (width + 1) + 1, device=device, dtype=torch.int32
    ).reshape(batch, width)
    slots[-1, -1] = -1  # an unallocated snapshot, as in a ragged window
    state = original[read.long()].float()
    expected_pool = original.to(torch.float32, copy=True)
    expected = torch.empty_like(v[:, :, 0], dtype=torch.float32)
    for t in range(width):
        expected[:, t] = _step(
            mixer, state, q[:, t], k[:, t], v[:, t], a[:, t], b[:, t]
        )
        valid = slots[:, t] >= 0
        expected_pool[slots[valid, t].long()] = state[valid]

    def run(out):
        return cake_gated_delta_product_mtp(
            q,
            k,
            v,
            pool,
            read,
            mixer.A_log.float(),
            a,
            mixer.dt_bias.float(),
            b,
            output=out,
            ssm_state_indices=slots,
            disable_state_update=False,
            use_qk_l2norm=True,
        )

    out = torch.full_like(v[:, :, 0], float("nan"))
    actual, returned_pool = run(out)
    assert actual.data_ptr() == out.data_ptr()
    assert returned_pool.data_ptr() == pool.data_ptr()
    # FP16 adds the store's rounding, half a unit in the last place.
    pool_tol = dict(atol=2e-4, rtol=2e-3 if dtype == torch.float32 else 3e-3)
    torch.testing.assert_close(actual.float(), expected, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(pool.float(), expected_pool, **pool_tol)
    torch.testing.assert_close(pool[0], original[0], atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(out)
    pool.copy_(original)
    graph.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(out.float(), expected, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(pool.float(), expected_pool, **pool_tol)


@pytest.mark.parametrize("drafts", [(3, 1, 0, 3), (0, 0)])
def test_ragged_verify_runs_without_sync_and_in_a_graph(drafts):
    """Rows with fewer drafts than the MTP width (budget-trimmed, or none at all)
    verify without a GPU-to-CPU sync and under graph capture; the replay
    matches the eager result."""
    mixer = _mixer(4).to(torch.bfloat16)
    device = mixer.A_log.device
    torch.manual_seed(5)
    width, batch = 4, len(drafts)
    lens = [d + 1 for d in drafts]
    tokens, slots = sum(lens), batch * width + 1
    conv_len = mixer.conv_kernel_size - 1 + width - 1
    conv = torch.randn(slots, conv_len, mixer.conv_dim, device=device).bfloat16()
    conv = conv.transpose(-1, -2).contiguous() if is_conv_state_dim_first() else conv
    conv_view = conv if is_conv_state_dim_first() else conv.transpose(-1, -2)
    ssm = torch.randn(slots, mixer.num_heads, VALUE, KEY, device=device) * 0.1
    metadata = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=batch,
        num_spec_decode_tokens=tokens,
        num_actual_tokens=tokens,
        spec_query_start_loc=torch.tensor([0, *lens], device=device)
        .cumsum(0)
        .to(torch.int32),
        spec_state_indices_tensor=torch.arange(
            1, slots, device=device, dtype=torch.int32
        ).view(batch, width),
        num_accepted_tokens=torch.ones(batch, device=device, dtype=torch.int32),
    )
    vkq = torch.randn(tokens, mixer.conv_dim, device=device).bfloat16()
    b = torch.randn(tokens, mixer.num_householder * mixer.num_heads, device=device)
    a = torch.randn(tokens, mixer.num_heads, device=device).bfloat16()
    weights = mixer.conv1d.weight.view(mixer.conv1d.weight.size(0), -1)
    # The branch updates both states, and the conv writes its output over vkq.
    original = [t.clone() for t in (conv, ssm, vkq)]

    def run():
        return mixer._spec_branch(
            metadata, vkq, b.bfloat16(), a, weights, conv_view, ssm
        )

    torch.cuda.set_sync_debug_mode("error")
    try:
        eager = run().clone()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    eager_states = conv.clone(), ssm.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for t, saved in zip((conv, ssm, vkq), original):
        t.copy_(saved)
    graph.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(captured, eager, atol=0, rtol=0)
    torch.testing.assert_close(conv, eager_states[0], atol=0, rtol=0)
    torch.testing.assert_close(ssm, eager_states[1], atol=0, rtol=0)


@pytest.mark.parametrize("width", [1, 4])
def test_fp16_decode_replay_skips_padded_rows(width):
    """A real row becomes padding at replay, for decode and MTP verification."""
    cfg = get_current_vllm_config()
    cfg.cache_config.enable_prefix_caching = True
    cfg.cache_config.mamba_ssm_cache_dtype = "float16"
    cfg.mamba_config = MambaConfig(
        backend="flashinfer",
        enable_stochastic_rounding=True,
        stochastic_rounding_philox_rounds=5,
    )
    if width > 1:
        cfg.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=width - 1
        )
    mixer = _mixer(4, num_householder=3).bfloat16()
    assert mixer.get_cache_checkpoint_alignment() is None
    tokens = 2 * width
    with torch.device(mixer.A_log.device):
        conv = torch.randn(
            tokens + 1, mixer.conv_kernel_size + width - 2, mixer.conv_dim
        ).bfloat16()
        if is_conv_state_dim_first():
            conv = conv.transpose(1, 2).contiguous()
        state = torch.zeros(
            tokens + 1, mixer.num_heads, VALUE, KEY, dtype=torch.float16
        )
        mixer.kv_cache = (conv, state)
        slots = torch.arange(1, tokens + 1, dtype=torch.int32).view(2, width)
        starts = torch.arange(3, dtype=torch.int32) * width
        if width == 1:
            meta = GDNAttentionMetadata(
                0,
                0,
                2,
                2,
                0,
                0,
                tokens,
                non_spec_query_start_loc=starts,
                non_spec_state_indices_tensor=slots[:, 0],
            )
        else:
            meta = GDNAttentionMetadata(
                0,
                0,
                0,
                0,
                2,
                tokens,
                tokens,
                spec_query_start_loc=starts,
                spec_state_indices_tensor=slots,
                spec_sequence_masks=torch.ones(2, dtype=torch.bool),
                spec_token_indx=torch.arange(tokens, dtype=torch.int32),
                num_accepted_tokens=torch.ones(2, dtype=torch.int32),
            )
        inputs = [
            torch.randn(tokens, dim).bfloat16()
            for dim in (
                mixer.conv_dim,
                mixer.num_householder * mixer.num_heads,
                mixer.num_heads,
            )
        ]
        out = torch.empty(tokens, mixer.num_heads, VALUE, dtype=torch.bfloat16)

    with set_forward_context({"gdp": meta}, cfg):
        torch.ops.vllm.nemotron_shortcut_gdp(*inputs, out, "gdp")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            torch.ops.vllm.nemotron_shortcut_gdp(*inputs, out, "gdp")
    slots[1].zero_()
    state.zero_()
    out.fill_(float("nan"))
    graph.replay()
    assert torch.isfinite(out).all() and not out[width:].count_nonzero()
    assert not state[0].count_nonzero() and not state[width + 1 :].count_nonzero()
    assert state[width].count_nonzero()


@pytest.mark.parametrize(
    "capability,prefill_dtype,warmup_plans",
    [(90, "float32", 0), (100, "float16", 0), (100, "float32", 1)],
)
def test_prefill_registers_warmup_only_for_cudnn(
    monkeypatch, capability, prefill_dtype, warmup_plans
):
    cfg = get_current_vllm_config()
    monkeypatch.setattr(cfg, "model_config", create_test_model_config())
    monkeypatch.setattr(
        cfg, "additional_config", {"gdp_prefill_state_dtype": prefill_dtype}
    )
    monkeypatch.setattr(
        current_platform,
        "is_device_capability",
        lambda expected: expected == capability,
    )
    registry = JitWarmupRegistry(cfg)
    with registry.activate():
        _mixer(4, num_householder=3)
    assert len(registry) == warmup_plans


@pytest.mark.skipif(
    current_platform.is_device_capability(90), reason="CAKE shape limit on SM100/103"
)
def test_fp16_prefill_rejects_unsupported_householder_count(monkeypatch):
    cfg = get_current_vllm_config()
    monkeypatch.setattr(
        cfg, "additional_config", {"gdp_prefill_state_dtype": "float16"}
    )
    with pytest.raises(ValueError, match="gdp_num_householder=3"):
        _mixer(4, num_householder=2)


@pytest.mark.parametrize("num_decodes", [0, 1])
@pytest.mark.parametrize(
    "prefill_dtype,cache_dtype", [("float32", "float16"), ("float16", "float32")]
)
def test_mixed_prefill_state_handoff(
    prefill_dtype, cache_dtype, num_decodes, monkeypatch
):
    """The decode slot contains the prefill checkpoint in the cache dtype."""
    cfg = get_current_vllm_config()
    cfg.cache_config.enable_prefix_caching = True
    cfg.additional_config = {"gdp_prefill_state_dtype": prefill_dtype}
    cfg.cache_config.mamba_ssm_cache_dtype = cache_dtype
    mixer = _mixer(4, num_householder=3).bfloat16()
    cfg.cache_config.mamba_ssm_cache_dtype = prefill_dtype
    reference = _mixer(4, num_householder=3, prefix="gdp_reference").bfloat16()
    cfg.cache_config.mamba_ssm_cache_dtype = cache_dtype

    device = mixer.A_log.device
    conv = torch.randn(5, mixer.conv_dim, 3, device=device, dtype=torch.bfloat16)
    if not is_conv_state_dim_first():
        conv = conv.transpose(-1, -2).contiguous()
    cache_type = getattr(torch, cache_dtype)
    state = torch.randn(5, mixer.num_heads, VALUE, KEY, device=device) * 0.1
    state = state.to(cache_type)
    mixer.kv_cache = (conv.clone(), state.clone())
    reference.kv_cache = (conv.clone(), state.to(getattr(torch, prefill_dtype)))
    slots = torch.tensor([3, 1], device=device, dtype=torch.int32)
    lengths = (1, 6) if num_decodes else (11, 6)
    num_tokens = sum(lengths)
    starts = torch.tensor([0, lengths[0], num_tokens], dtype=torch.int32, device="cpu")
    nums, batch_ptr, chunk_offsets = compute_causal_conv1d_metadata(
        starts, device=device
    )
    prefill = GDNAttentionMetadata(
        2 - num_decodes,
        num_tokens - num_decodes,
        num_decodes,
        num_decodes,
        0,
        0,
        num_tokens,
        has_initial_state=torch.tensor([True, False], device=device),
        non_spec_query_start_loc=starts.to(device),
        non_spec_query_start_loc_cpu=starts,
        non_spec_state_indices_tensor=slots,
        nums_dict=nums,
        batch_ptr=batch_ptr,
        token_chunk_offset_ptr=chunk_offsets,
    )
    if (
        not num_decodes
        and prefill_dtype == "float32"
        and not current_platform.is_device_capability(90)
    ):
        assert mixer.get_cache_checkpoint_alignment() == 1
        prefill.checkpoint = MambaPrefillCheckpointMetadata(
            checkpoint_offsets=torch.tensor([5, 0], device=device, dtype=torch.int32),
            state_indices=torch.tensor([2, 0], device=device, dtype=torch.int32),
            offsets=[5, 0],
            query_lens=list(lengths),
        )

    def run(layer, metadata, inputs):
        out = torch.empty(
            metadata.num_actual_tokens,
            mixer.num_heads,
            VALUE,
            device=device,
            dtype=torch.bfloat16,
        )
        with set_forward_context({layer.prefix: metadata}, cfg):
            torch.ops.vllm.nemotron_shortcut_gdp(
                *(x.clone() for x in inputs), out, layer.prefix
            )
        return out

    inputs = [
        torch.randn(num_tokens + 2, width, device=device, dtype=torch.bfloat16)
        for width in (
            mixer.conv_dim,
            mixer.num_householder * mixer.num_heads,
            mixer.num_heads,
        )
    ]
    prefill_inputs = [x[:num_tokens] for x in inputs]
    actual = run(mixer, prefill, prefill_inputs)

    def unexpected_copy(*args, **kwargs):
        pytest.fail("matching prefill and cache dtypes must bypass state conversion")

    with monkeypatch.context() as m:
        m.setattr(gdp, "_copy_mixed_prefill_state", unexpected_copy)
        expected = run(reference, prefill, prefill_inputs)
    torch.testing.assert_close(actual, expected)
    actual_conv, actual_state = mixer.kv_cache
    expected_conv, expected_state = reference.kv_cache
    torch.testing.assert_close(actual_conv, expected_conv, rtol=0, atol=0)
    if cache_type == torch.float32:
        # Every selected row has been through the FP16 prefill store.
        torch.testing.assert_close(
            actual_state[slots], actual_state[slots].half().float(), rtol=0, atol=0
        )
    exported = torch.tensor(
        [3, 1, 2] if prefill.checkpoint is not None else [3, 1], device=device
    )
    torch.testing.assert_close(
        actual_state[exported], expected_state[exported].to(cache_type)
    )
    torch.testing.assert_close(actual_state[::4], state[::4], rtol=0, atol=0)

    decode = GDNAttentionMetadata(
        0,
        0,
        2,
        2,
        0,
        0,
        2,
        non_spec_query_start_loc=torch.arange(3, device=device, dtype=torch.int32),
        non_spec_state_indices_tensor=slots,
    )
    decode_inputs = [x[num_tokens:] for x in inputs]
    actual = run(mixer, decode, decode_inputs)
    mixer.kv_cache = (expected_conv, expected_state.to(cache_type))
    expected = run(mixer, decode, decode_inputs)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("cache_dtype", [torch.float16, torch.float32])
def test_mixed_prefill_state_copy_skips_padding(cache_dtype):
    from vllm.models.nemotron_shortcut.nvidia.gdp import _copy_mixed_prefill_state

    device = torch.device("cuda")
    backing = torch.randn(5, 4, 8, 16, dtype=cache_dtype, device=device)
    cache = backing[:, :3]
    dtype = torch.float32 if cache_dtype == torch.float16 else torch.float16
    state = torch.empty(4, 3, 8, 16, dtype=dtype, device=device)
    slots = torch.tensor([[-1, 0], [1, 0], [0, 0], [3, 0]], device=device)[:, 0]
    has_state = torch.tensor([True, False, True, True], device=device)
    pdl = current_platform.is_arch_support_pdl()
    _copy_mixed_prefill_state(cache, state, slots, has_initial_state=has_state, pdl=pdl)
    expected = torch.zeros_like(state)
    expected[3].copy_(cache[3])
    assert torch.equal(state, expected)

    state.normal_()
    expected = backing.clone()
    expected[1, :3].copy_(state[1])
    expected[3, :3].copy_(state[3])
    _copy_mixed_prefill_state(cache, state, slots, pdl=pdl)
    assert torch.equal(backing, expected)


@pytest.mark.parametrize("heads", [4, 24])
@pytest.mark.parametrize(
    "lengths,fp16,philox_rounds",
    [
        ((1,), False, 0),
        ((7, 130), False, 0),
        ((64, 1, 200), False, 0),
        ((1, 7, 0), True, 7),
        ((1, 7, 0), True, 0),
    ],
)
def test_prefill_kernel_matches_recurrence(lengths, heads, fp16, philox_rounds):
    """Prefill over packed sequences of different lengths, from initial
    states, with each token's Householder steps on dim 1."""
    mixer = _mixer(heads, num_householder=3 if fp16 else 2)
    device = mixer.A_log.device
    torch.manual_seed(7)
    heads, n, tokens = mixer.num_heads, mixer.num_householder, sum(lengths)
    q = _normalize(torch.randn(tokens, heads, KEY, device=device)).bfloat16()
    k = _normalize(torch.randn(tokens, n, heads, KEY, device=device)).bfloat16()
    v = torch.randn(tokens, n, heads, VALUE, device=device, dtype=torch.bfloat16)
    a = torch.randn(tokens, heads, device=device, dtype=torch.bfloat16)
    b = torch.randn(tokens, n, heads, device=device, dtype=torch.bfloat16)
    starts_cpu = torch.tensor([0, *lengths], device="cpu").cumsum(0, dtype=torch.int32)
    starts = starts_cpu.to(device)
    decay = -mixer.A_log.float().exp() * F.softplus(a.float() + mixer.dt_bias)
    inputs = q, k, v, decay, b.float().sigmoid()
    if fp16:
        # A cached row, a new row with dirty storage, and padding.
        conv, dtype = gdp_state_dtype(q.dtype, "bfloat16", "float16")
        assert conv == q.dtype and dtype == torch.float16
        read = torch.tensor([3, -1, -1], device=device, dtype=torch.int32)
        write = torch.tensor([3, 1, -1], device=device, dtype=torch.int32)
        backing = torch.randn(5, heads + 1, VALUE, KEY, device=device, dtype=dtype)
        backing.mul_(0.1)
        pool = backing[:, :heads]
        original = backing.clone()
        initial = pool[write[:2]].float()
        initial[1].zero_()

        def run():
            return gdp_prefill(
                *inputs,
                pool,
                starts,
                cu_seqlens_cpu=starts_cpu,
                slots=(read, write),
                philox_rounds=philox_rounds,
            )

        _, returned = run()
        assert returned.data_ptr() == pool.data_ptr()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, _ = run()
        backing.copy_(original)
        graph.replay()
        first = pool.clone()
        backing.copy_(original)
        graph.replay()
        # Stochastic rounding draws a new seed per replay. 0 rounds to nearest.
        for slot in (1, 3):
            assert torch.equal(first[slot], pool[slot]) == (philox_rounds == 0)
        assert torch.equal(backing[::2], original[::2])
        assert torch.equal(backing[:, heads], original[:, heads])
        last = pool[write[:2]].float()
    else:
        initial = torch.randn(len(lengths), heads, VALUE, KEY, device=device) * 0.1
        out, last = gdp_prefill(
            *inputs, initial.clone(), starts, cu_seqlens_cpu=starts_cpu
        )
    expected = torch.empty(tokens, heads, VALUE, device=device)
    for request, (start, stop) in enumerate(zip(starts_cpu[:-1], starts_cpu[1:])):
        if start == stop:
            continue
        state = initial[request : request + 1].clone()
        for t in range(int(start), int(stop)):
            row = slice(t, t + 1)
            expected[row] = _step(
                mixer, state, q[row], k[row], v[row], a[row], b[row], l2norm=False
            )
        # The kernel sums in chunks, the reference token by token: over 200
        # tokens a few state entries drift by ~2.5e-3.
        torch.testing.assert_close(last[request], state[0], atol=5e-3, rtol=2e-2)
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)


@multi_gpu_only(num_gpus=2)
def test_prefill_replay_keeps_devices_apart():
    """Two GPUs in one process run a prefill of the same layout, each on its
    default stream, whose handle is 0 on every device. Each device records
    its own FlashInfer call and replays it, with that call's bits. The test
    enters each default stream itself: an earlier test in the process may have
    made another stream current (vLLM's current_stream() does)."""
    from flashinfer.gdp_prefill import chunk_gated_delta_product

    lengths, heads, n = (5, 67), 4, 2
    tokens = sum(lengths)
    for index in (0, 1):
        device = torch.device("cuda", index)
        with (
            torch.accelerator.device_index(index),
            torch.cuda.stream(torch.cuda.default_stream(device)),
        ):
            assert torch.cuda.current_stream().cuda_stream == 0
            torch.manual_seed(index)
            q = _normalize(torch.randn(tokens, heads, KEY, device=device)).bfloat16()
            k = _normalize(torch.randn(tokens * n, heads, KEY, device=device))
            k = k.bfloat16()
            v = torch.randn(tokens * n, heads, VALUE, device=device).bfloat16()
            g = torch.rand(tokens, heads, device=device) * 0.5 + 0.5
            beta = torch.rand(tokens * n, heads, device=device)
            initial = torch.randn(len(lengths), heads, VALUE, KEY, device=device)
            initial = initial * 0.1
            starts = torch.tensor([0, *lengths], device=device).cumsum(0)
            starts = starts.to(torch.int32)
            ref_out, ref_last = chunk_gated_delta_product(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                num_householder=n,
                initial_state=initial,
                output_final_state=True,
                cu_seqlens=starts,
                use_qk_l2norm_in_kernel=False,
            )
            before = dict(gdp_prefill_fast.STATS)
            for _ in range(4):
                out, last = gdp_prefill_fast.gdp_prefill(
                    q, k, v, g, beta, n, initial, starts
                )
                torch.accelerator.synchronize()
                assert out.device == device and last.device == device
                assert torch.equal(out, ref_out)
                assert torch.equal(last, ref_last)
            assert gdp_prefill_fast.STATS["recorded"] == before["recorded"] + 1
            assert gdp_prefill_fast.STATS["fast"] > before["fast"]


def test_prefill_recording_leaves_other_threads_and_cudnn_alone(monkeypatch):
    """The prefill replay records a layout by wrapping cuDNN's shared plan
    functions for one FlashInfer call. Another thread's call of the same layout
    made inside that window passes straight through the wrappers: it keeps its
    own bits and is not recorded. Once the recording ends, every function it
    wrapped is cuDNN's own again, and the replay gives the call's bits."""
    from cudnn import cpp_launcher
    from cudnn.linear_attention.frost.engine import FrostLaPlan
    from flashinfer.gdp_prefill import chunk_gated_delta_product

    monkeypatch.setattr(gdp_prefill_fast, "_REPLAYS", {})
    monkeypatch.setattr(gdp_prefill_fast, "_SEEN", set())
    lengths, heads, n = (5, 67), 4, 2
    tokens, device = sum(lengths), torch.device("cuda")

    def inputs(seed: int) -> tuple:
        torch.manual_seed(seed)
        q = _normalize(torch.randn(tokens, heads, KEY, device=device)).bfloat16()
        k = _normalize(torch.randn(tokens * n, heads, KEY, device=device))
        v = torch.randn(tokens * n, heads, VALUE, device=device).bfloat16()
        g = torch.rand(tokens, heads, device=device) * 0.5 + 0.5
        beta = torch.rand(tokens * n, heads, device=device)
        initial = torch.randn(len(lengths), heads, VALUE, KEY, device=device) * 0.1
        starts = torch.tensor([0, *lengths], device=device).cumsum(0).int()
        return q, k.bfloat16(), v, g, beta, n, initial, starts

    def flashinfer_call(x: tuple) -> tuple[torch.Tensor, torch.Tensor]:
        q, k, v, g, beta, n, initial, starts = x
        return chunk_gated_delta_product(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            num_householder=n,
            initial_state=initial,
            output_final_state=True,
            cu_seqlens=starts,
            use_qk_l2norm_in_kernel=False,
        )

    mine, other = inputs(0), inputs(1)
    expected_mine, expected_other = flashinfer_call(mine), flashinfer_call(other)
    execute = FrostLaPlan.__dict__["execute"]
    recorder, plans, other_results = threading.get_ident(), [], []

    real_map = gdp_prefill_fast._map

    def keep_plan(rec: dict):
        plans.append(rec.get("plan"))
        return real_map(rec)

    real_launch = cpp_launcher.launch

    def launch(fn, *args):
        # The recording thread's launch, every wrapper in place: the other
        # thread's call of the layout runs to its end now.
        recording = FrostLaPlan.__dict__["execute"] is not execute
        if recording and not other_results and threading.get_ident() == recorder:
            worker = threading.Thread(
                target=lambda: other_results.append(flashinfer_call(other))
            )
            worker.start()
            worker.join()
        return real_launch(fn, *args)

    monkeypatch.setattr(gdp_prefill_fast, "_map", keep_plan)
    monkeypatch.setattr(cpp_launcher, "launch", launch)
    before = dict(gdp_prefill_fast.STATS)
    for _ in range(3):  # seen, recorded, replayed
        out, last = gdp_prefill_fast.gdp_prefill(*mine)
        torch.accelerator.synchronize()
        assert torch.equal(out, expected_mine[0])
        assert torch.equal(last, expected_mine[1])
    assert len(other_results) == 1, "the other thread's call did not overlap"
    for actual, expected in zip(other_results[0], expected_other):
        assert torch.equal(actual, expected)
    stats = gdp_prefill_fast.STATS
    assert stats["recorded"] == before["recorded"] + 1
    assert stats["fresh_plan"] == before["fresh_plan"]
    assert stats["fast"] == before["fast"] + 1
    assert FrostLaPlan.__dict__["execute"] is execute
    (plan,) = plans
    assert "run" not in vars(plan)
    warmup = plan.warmup_launch[0] if plan.warmup_launch is not None else None
    for function in (plan.chain_launch, warmup):
        assert "_record" not in getattr(function, "__qualname__", "")


def test_prefill_replay_raises_on_a_call_it_cannot_map(monkeypatch):
    """A recorded call whose cuDNN launch reads an operand the replay does not
    pass raises; the layout does not stay on FlashInfer's call. Here the
    replay is made not to know the final state, which every launch writes.
    cuDNN's plan functions are its own again after the error."""
    from cudnn.linear_attention.frost.engine import FrostLaPlan

    monkeypatch.setattr(gdp_prefill_fast, "_REPLAYS", {})
    monkeypatch.setattr(gdp_prefill_fast, "_SEEN", set())
    roles = gdp_prefill_fast._ROLES
    assert roles[-1] == "index_final_state"
    monkeypatch.setattr(gdp_prefill_fast, "_ROLES", roles[:-1])
    lengths, heads, n = (5, 67), 4, 2
    tokens, device = sum(lengths), torch.device("cuda")
    torch.manual_seed(0)
    q = _normalize(torch.randn(tokens, heads, KEY, device=device)).bfloat16()
    k = _normalize(torch.randn(tokens * n, heads, KEY, device=device)).bfloat16()
    v = torch.randn(tokens * n, heads, VALUE, device=device).bfloat16()
    g = torch.rand(tokens, heads, device=device) * 0.5 + 0.5
    beta = torch.rand(tokens * n, heads, device=device)
    initial = torch.randn(len(lengths), heads, VALUE, KEY, device=device) * 0.1
    starts = torch.tensor([0, *lengths], device=device).cumsum(0).int()
    args = (q, k, v, g, beta, n, initial, starts)
    execute = FrostLaPlan.__dict__["execute"]
    gdp_prefill_fast.gdp_prefill(*args)  # the layout's first call
    with pytest.raises(RuntimeError, match="operand the replay does not pass"):
        gdp_prefill_fast.gdp_prefill(*args)
    assert FrostLaPlan.__dict__["execute"] is execute
    assert not gdp_prefill_fast._REPLAYS


def test_prefill_replay_records_a_built_plan_only():
    """A call that ran its cuDNN plan for the first time (cuDNN builds the
    plan's launch in that run) gives no replay: the layout is recorded on its
    next call. Any other call without exactly one plan and one launch
    raises."""
    assert gdp_prefill_fast._map({"executes": 1, "fresh": True}) is None
    for rec in ({"executes": 2, "fresh": True}, {"executes": 1}, {"executes": 0}):
        with pytest.raises(RuntimeError, match="exactly one of each"):
            gdp_prefill_fast._map(rec)


@pytest.mark.parametrize("heads", [4, 10])
@pytest.mark.parametrize("width", [1, 2, 6])
@pytest.mark.parametrize("batch", [1, 40])
def test_cuda_recurrence_matches_recurrence(width, batch, heads):
    """The MTP verify's CUDA recurrence against the recurrence in float64, as
    close as FlashInfer's kernel, with its slot handling; every tile and a
    graph replay give the same bits, a single write slot gets the last
    snapshot, and a row with a negative read slot is skipped."""
    from flashinfer.cake_gdp import cake_gated_delta_product_mtp

    # The shapes and the platform decide; nothing is probed.
    assert gdp_recur.supported(3, KEY, VALUE)
    mixer = _mixer(heads, num_householder=3)
    device = mixer.A_log.device
    torch.manual_seed(321)
    heads, n = mixer.num_heads, mixer.num_householder
    q = torch.randn(batch, width, heads, KEY, device=device, dtype=torch.bfloat16)
    k = torch.randn(batch, width, n, heads, KEY, device=device, dtype=q.dtype)
    v = torch.randn(batch, width, n, heads, VALUE, device=device, dtype=q.dtype)
    a = torch.randn(batch, width, heads, device=device, dtype=q.dtype)
    b = torch.randn(batch, width, n, heads, device=device, dtype=q.dtype)
    original = torch.randn(batch * (width + 1) + 1, heads, VALUE, KEY, device=device)
    read = torch.arange(1, batch + 1, device=device, dtype=torch.int32)
    slots = torch.arange(
        batch + 1, batch * (width + 1) + 1, device=device, dtype=torch.int32
    ).reshape(batch, width)
    slots[-1, -1] = -1  # an unallocated snapshot, as in a ragged window
    state = original[read.long()].double()
    expected_pool = original.double()
    expected = torch.empty(batch, width, heads, VALUE, device=device).double()
    for t in range(width):
        expected[:, t] = _step(
            mixer, state, q[:, t], k[:, t], v[:, t], a[:, t], b[:, t]
        )
        valid = slots[:, t] >= 0
        expected_pool[slots[valid, t].long()] = state[valid]

    def run(kernel, read=read, slots=slots, **kwargs):
        pool = original.clone()
        out = torch.zeros(batch, width, heads, VALUE, device=device, dtype=q.dtype)
        kernel(
            q,
            k,
            v,
            pool,
            read,
            mixer.A_log.float(),
            a,
            mixer.dt_bias.float(),
            b,
            output=out,
            ssm_state_indices=slots,
            disable_state_update=False,
            use_qk_l2norm=True,
            **kwargs,
        )
        return out, pool

    out, pool = run(gdp_recur.gdp_recur_mtp_cuda)
    cake_out, cake_pool = run(cake_gated_delta_product_mtp)
    for actual, actual_pool in ((out, pool), (cake_out, cake_pool)):
        torch.testing.assert_close(actual.double(), expected, atol=2e-3, rtol=2e-2)
        torch.testing.assert_close(
            actual_pool.double(), expected_pool, atol=2e-4, rtol=2e-3
        )
    written = slots[slots >= 0].long()
    if written.numel():  # a single one-token row writes no snapshot
        error = (pool[written].double() - expected_pool[written]).abs().mean()
        cake_error = (cake_pool[written].double() - expected_pool[written]).abs().mean()
        assert error <= 1.5 * cake_error, (error, cake_error)

    # A row's arithmetic does not depend on the tile (rows per CTA, rows per
    # lane).
    lanes = gdp_recur.cake_lanes(width)
    for config in {(16, 1, lanes), (32, 2, lanes), (64, 2 if lanes == 4 else 4, lanes)}:
        tile_out, tile_pool = run(gdp_recur.gdp_recur_mtp_cuda, config=config)
        assert torch.equal(tile_out, out) and torch.equal(tile_pool, pool), config

    # One write slot (the read slot) instead of per-token snapshots: the
    # window's last state.
    final_out, final_pool = run(gdp_recur.gdp_recur_mtp_cuda, slots=None)
    assert torch.equal(final_out, out)
    full = slots[:, -1] >= 0
    assert torch.equal(final_pool[read[full].long()], pool[slots[full, -1].long()])

    # A negative read slot skips the row: no output, no state written.
    skipped = read.clone()
    skipped[0] = -1
    skip_out, skip_pool = run(gdp_recur.gdp_recur_mtp_cuda, read=skipped)
    assert torch.equal(skip_out[1:], out[1:]) and not skip_out[0].any()
    row0 = slots[0][slots[0] >= 0].long()
    assert torch.equal(skip_pool[row0], original[row0])

    graph_pool = original.clone()
    graph_out = torch.zeros_like(out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gdp_recur.gdp_recur_mtp_cuda(
            q,
            k,
            v,
            graph_pool,
            read,
            mixer.A_log.float(),
            a,
            mixer.dt_bias.float(),
            b,
            output=graph_out,
            ssm_state_indices=slots,
        )
    graph_pool.copy_(original)
    graph_out.zero_()
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(graph_out, out) and torch.equal(graph_pool, pool)


@pytest.mark.parametrize(
    "lengths,offsets,phase_ordered,cache_dtype",
    [
        ((300,), (100,), False, torch.float32),
        ((300,), (100,), False, torch.float16),
        ((200, 300, 150), (100, 0, 70), False, torch.float32),
        ((200, 300, 150), (100, 0, 70), False, torch.float16),
        ((90, 260), (0, 130), False, torch.float32),
        ((200, 300, 150), (100, 0, 70), True, torch.float32),
        ((200, 300, 150), (100, 0, 70), True, torch.float16),
        # Aligned checkpoints on rows too short for a cuDNN chain.
        ((200, 300, 150), (128, 0, 64), True, torch.float32),
        ((2100, 2304, 2048), (1024, 0, 1984), False, torch.float32),
        ((2100, 2304, 2048), (1024, 0, 1984), False, torch.float16),
    ],
)
def test_split_prefill_matches_two_passes(lengths, offsets, phase_ordered, cache_dtype):
    """Match an FP32 two-pass reference, including exported checkpoints.
    The two calls must match exactly. The whole-row path uses a different
    cuDNN plan, so we apply the prefill kernel's tolerance there."""
    mixer = _mixer(4, num_householder=3)
    device = mixer.A_log.device
    torch.manual_seed(sum(offsets))
    heads, n = mixer.num_heads, mixer.num_householder
    tokens, rows = sum(lengths), len(lengths)
    q = _normalize(torch.randn(tokens, heads, KEY, device=device)).bfloat16()
    k = _normalize(torch.randn(tokens, n, heads, KEY, device=device)).bfloat16()
    v = torch.randn(tokens, n, heads, VALUE, device=device, dtype=torch.bfloat16)
    g = torch.rand(tokens, heads, device=device) * 0.5 + 0.5
    beta = torch.rand(tokens, n, heads, device=device)
    raw = torch.randn(tokens, mixer.conv_dim, device=device, dtype=torch.bfloat16)
    ssm = (torch.randn(2 * rows + 1, heads, VALUE, KEY, device=device) * 0.1).to(
        cache_dtype
    )
    conv = torch.zeros(2 * rows + 1, mixer.conv_dim, 3, device=device)
    conv = conv.to(torch.bfloat16)
    slots = torch.arange(1, rows + 1, device=device, dtype=torch.int32)
    checkpoint = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor(offsets, device=device, dtype=torch.int32),
        # Rows without a checkpoint point at the null block.
        state_indices=torch.tensor(
            [rows + 1 + i if o else 0 for i, o in enumerate(offsets)],
            device=device,
            dtype=torch.int32,
        ),
        offsets=list(offsets),
        query_lens=list(lengths),
    )
    starts = [0, *torch.tensor(lengths).cumsum(0).tolist()]
    cu_seqlens = torch.tensor(starts, device=device, dtype=torch.int32)
    initial = ssm[slots.long()].float()

    # Keep the reference tail in FP32 and round the published states below.
    def run(token_ranges, init):
        index = torch.cat(
            [torch.arange(lo, hi, device=device) for lo, hi in token_ranges]
        )
        lens = [hi - lo for lo, hi in token_ranges]
        cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], device=device)
        out, last = gdp_prefill_fast.gdp_prefill(
            q.index_select(0, index),
            k.index_select(0, index).flatten(0, 1),
            v.index_select(0, index).flatten(0, 1),
            g.index_select(0, index),
            beta.index_select(0, index).flatten(0, 1),
            n,
            init,
            cu.to(torch.int32),
        )
        return index, out, last

    expected_ssm, expected_conv = ssm.float().clone(), conv.clone()
    expected_out = torch.empty(tokens, heads, VALUE, device=device, dtype=q.dtype)
    ranges_a = [
        (lo, lo + (o or hi - lo))
        for (lo, hi), o in zip(zip(starts, starts[1:]), offsets)
    ]
    index, out, last_a = run(ranges_a, initial)
    expected_out[index] = out
    expected_ssm[slots.long()] = last_a
    MambaPrefillCheckpointExporter(state_len=3).export(
        checkpoint,
        raw_qkv=raw,
        conv_state=expected_conv,
        cu_seqlens=cu_seqlens,
        recurrent_checkpoint=last_a,
        recurrent_state=expected_ssm,
    )
    tails = [i for i, o in enumerate(offsets) if o]
    ranges_b = [(starts[i] + offsets[i], starts[i + 1]) for i in tails]
    index, out, last_b = run(
        ranges_b, expected_ssm[checkpoint.state_indices[tails].long()].clone()
    )
    expected_out[index] = out
    expected_ssm[slots[tails].long()] = last_b
    expected_ssm = expected_ssm.to(cache_dtype)

    split = plan_gdp_checkpoint_split(list(offsets), list(lengths), device)
    on_cadence = all(o % gdp_series.CADENCE_TOKENS == 0 for o in offsets)
    assert split is not None and (split.series_rows is not None) == on_cadence
    # The whole-row series call takes the split only where cuDNN chains it.
    series = on_cadence and gdp_series.chains(rows, tokens, heads, n, device)
    if phase_ordered:
        assert mixer._phase_ordered_split(split, rows, tokens, heads) is split
        assert split.phase_rows is not None
        ordered = []
        for tensor in (q, k, v, g, beta):
            output = tensor.new_full(
                (split.num_phase_rows, *tensor.shape[1:]), float("nan")
            )
            output[split.phase_rows] = tensor
            ordered.append(output)
        q, k, v, g, beta = ordered
    counts = dict(gdp_series._COUNTS)
    actual_ssm, actual_conv = ssm.clone(), conv.clone()
    actual_out = mixer._split_prefill(
        split,
        checkpoint,
        raw_vkq=raw,
        query=q,
        key=k,
        value=v,
        g=g,
        beta=beta,
        initial_state=initial.clone(),
        conv_state=actual_conv,
        ssm_state=actual_ssm,
        state_indices=slots,
        query_start_loc=cu_seqlens,
        out=None,
        phase_ordered=phase_ordered,
    )
    # The path the split took, by the series' own count.
    kind = "series" if series else ("no_chain" if on_cadence else "off_cadence")
    after = dict(gdp_series._COUNTS)
    assert after == {**counts, kind: counts[kind] + 1}, after
    if series:
        torch.testing.assert_close(
            actual_out.float(), expected_out.float(), atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(actual_ssm, expected_ssm, atol=5e-3, rtol=2e-2)
    else:
        assert torch.equal(actual_out, expected_out)
        assert torch.equal(actual_ssm, expected_ssm)
    # The conv windows are copies of the input on either path.
    assert torch.equal(actual_conv, expected_conv)
