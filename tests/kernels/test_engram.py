# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import bisect
import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
)
from vllm.model_executor.model_loader.reload import (
    finish_reload,
    record_metadata_for_reloading,
    start_reload,
)
from vllm.models.deepseek_v41.amd import engram as rocm_engram_ops
from vllm.models.deepseek_v41.amd.engram import RocmEngram
from vllm.models.deepseek_v41.common import engram as engram_ops
from vllm.models.deepseek_v41.common.engram import (
    Engram,
    EngramLayout,
    NgramHashState,
    ParallelEngramEmbedding,
)
from vllm.models.deepseek_v41.quant_config import DeepseekV4FP8Config
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
from vllm.utils.torch_utils import set_default_torch_dtype


def _reference_engram_post_wkv(
    hidden_states,
    kv,
    q_weight,
    k_weight,
    token_mask,
    eps,
    clamp_value,
    kv_start,
):
    num_tokens, hc_mult, dim = hidden_states.shape
    source = torch.arange(num_tokens, device=kv.device) + kv_start
    valid = source < kv.shape[0]
    local_kv = kv.new_zeros(num_tokens, kv.shape[1])
    local_kv[valid] = kv[source[valid]]

    key = local_kv[:, : hc_mult * dim].float().view(num_tokens, hc_mult, dim)
    value = local_kv[:, hc_mult * dim :].float()
    h = hidden_states.float()
    weight = q_weight.float() * k_weight.float()
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps
    )
    dot = (h * weight * key).sum(-1) * rstd * dim**-0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot))
    if token_mask is not None:
        local_mask = torch.zeros(num_tokens, dtype=torch.bool, device=kv.device)
        local_mask[valid] = token_mask[source[valid]]
        gate = gate.masked_fill(~local_mask.unsqueeze(-1), 0)
    return (h + gate.unsqueeze(-1) * value.unsqueeze(-2)).to(hidden_states.dtype)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
@pytest.mark.parametrize(
    "num_tokens,num_kv_tokens,hc_mult,dim,tp_size,tp_rank,use_mask",
    [
        (1, 1, 4, 5120, 1, 0, False),
        (3, 5, 4, 96, 2, 0, True),
        (3, 5, 2, 257, 2, 1, False),
        (3, 5, 4, 96, 2, 1, True),
        (1, 1, 4, 96, 4, 3, True),
        (0, 0, 4, 96, 4, 0, False),
    ],
)
def test_fused_engram_post_wkv_matches_reference(
    num_tokens,
    num_kv_tokens,
    hc_mult,
    dim,
    tp_size,
    tp_rank,
    use_mask,
    monkeypatch,
):
    """Preserve gate math, WKV layout, masking, and SP padding semantics."""
    torch.manual_seed(0)
    device = "cuda"
    hidden_states = torch.randn(
        num_tokens, hc_mult, dim, dtype=torch.bfloat16, device=device
    )
    kv = torch.randn(
        num_kv_tokens,
        (hc_mult + 1) * dim,
        dtype=torch.bfloat16,
        device=device,
    )
    q_weight = torch.randn(hc_mult, dim, dtype=torch.bfloat16, device=device)
    k_weight = torch.randn(hc_mult, dim, dtype=torch.bfloat16, device=device)
    token_mask = None
    if use_mask:
        token_mask = torch.arange(num_kv_tokens, device=device) % 2 == 0
    eps = 1e-20
    clamp_value = 1e-6
    use_sequence_parallel = tp_size > 1
    shard_size = (num_kv_tokens + tp_size - 1) // tp_size
    kv_start = tp_rank * shard_size if use_sequence_parallel else 0

    expected = _reference_engram_post_wkv(
        hidden_states,
        kv,
        q_weight,
        k_weight,
        token_mask,
        eps,
        clamp_value,
        kv_start,
    )
    monkeypatch.setattr(
        engram_ops, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    monkeypatch.setattr(engram_ops, "get_tensor_model_parallel_rank", lambda: tp_rank)

    module = Engram.__new__(Engram)
    torch.nn.Module.__init__(module)
    module.dim = dim
    module.hc_mult = hc_mult
    module.eps = eps
    module.clamp_value = clamp_value
    module.use_sequence_parallel = use_sequence_parallel
    module.embed_tokens = torch.nn.Identity()
    # `forward` reads rows staged by `prepare_embeddings`, so inject kv there.
    module.embed_tokens.tp_size = module.embed_tokens.n_hash_cols = 1
    module.embed_tokens.dp_size = 1
    module.staged_rows = kv.unsqueeze(1)
    if use_sequence_parallel:
        padded = torch.nn.functional.pad(kv, (0, 0, 0, (-num_kv_tokens) % tp_size))
        module.staged_rows = padded[
            tp_rank * shard_size : (tp_rank + 1) * shard_size
        ].unsqueeze(1)
    module.wkv = torch.nn.Identity()

    def check_local_projection(_, args):
        assert args[0].shape[0] == num_tokens

    module.wkv.register_forward_pre_hook(check_local_projection)
    module.q_weight = torch.nn.Parameter(q_weight, requires_grad=False)
    module.k_weight = torch.nn.Parameter(k_weight, requires_grad=False)

    actual = module(hidden_states, kv.unsqueeze(1), token_mask)

    assert actual.shape == hidden_states.shape
    assert actual.dtype == hidden_states.dtype
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="GPU required")
@pytest.mark.parametrize(
    "num_tokens,hc_mult,dim,tp_size,use_mask",
    [
        (5, 4, 5120, 4, True),
        (3, 4, 5120, 2, False),
        (1, 4, 96, 4, False),
        (7, 2, 96, 2, True),
        (0, 4, 96, 4, False),
    ],
)
def test_sharded_engram_post_wkv_matches_reference(
    num_tokens, hc_mult, dim, tp_size, use_mask, monkeypatch
):
    """Each rank's dim slice of the keys and value, exchanged as value slices
    plus gate partial sums, gives the full-projection update on every rank."""
    torch.manual_seed(0)
    device = "cuda"
    hidden_states = torch.randn(
        num_tokens, hc_mult, dim, dtype=torch.bfloat16, device=device
    )
    kv = torch.randn(
        num_tokens, (hc_mult + 1) * dim, dtype=torch.bfloat16, device=device
    )
    q_weight = torch.randn(hc_mult, dim, dtype=torch.bfloat16, device=device)
    k_weight = torch.randn(hc_mult, dim, dtype=torch.bfloat16, device=device)
    token_mask = None
    if use_mask:
        token_mask = torch.arange(num_tokens, device=device) % 2 == 0
    eps = 1e-20
    clamp_value = 1e-6
    expected = _reference_engram_post_wkv(
        hidden_states, kv, q_weight, k_weight, token_mask, eps, clamp_value, 0
    )

    module = RocmEngram.__new__(RocmEngram)
    torch.nn.Module.__init__(module)
    module.dim = dim
    module.hc_mult = hc_mult
    module.eps = eps
    module.clamp_value = clamp_value
    module.kv_shards = tp_size
    module.q_weight = torch.nn.Parameter(q_weight, requires_grad=False)
    module.k_weight = torch.nn.Parameter(k_weight, requires_grad=False)

    # MergedColumnParallelLinear's layout: rank r holds columns
    # [r * width, (r + 1) * width) of every key and of the value.
    width = dim // tp_size
    parts = kv.view(num_tokens, hc_mult + 1, tp_size, width)
    local_kv = [
        parts[:, :, rank].reshape(num_tokens, (hc_mult + 1) * width)
        for rank in range(tp_size)
    ]

    sent: list[torch.Tensor] = []

    def record(x, dim):
        assert dim == 0
        sent.append(x.clone())
        return torch.cat([x] * tp_size)

    def exchange(x, dim):
        assert dim == 0 and len(sent) == tp_size
        return torch.cat(sent)

    for gather in (record, exchange):
        monkeypatch.setattr(rocm_engram_ops, "tensor_model_parallel_all_gather", gather)
        for rank in range(tp_size):
            monkeypatch.setattr(
                rocm_engram_ops,
                "get_tensor_model_parallel_rank",
                lambda rank=rank: rank,
            )
            actual = module._post_wkv(
                hidden_states, local_kv[rank], token_mask, num_tokens
            )
            if gather is exchange:
                assert actual.shape == hidden_states.shape
                torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


def _checkpoint_tensor(param: torch.Tensor) -> torch.Tensor:
    if param.dtype == torch.float8_e4m3fn:
        return (torch.randn(param.shape) * 4).to(param.dtype)
    if param.dtype in (torch.uint8, torch.float8_e8m0fnu):
        return torch.randint(118, 124, param.shape, dtype=torch.uint8).view(param.dtype)
    return (torch.randn(param.shape) * 0.05).to(param.dtype)


@pytest.mark.skipif(
    not rocm_engram_ops._shards_engram_gate(),
    reason="sharded Engram gate platforms only",
)
@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("quantized", [False, True])
def test_sharded_engram_loads_and_matches_tp1(tp_size, quantized, monkeypatch):
    """The model's `wkv`, loaded from one fused checkpoint weight on each rank,
    lays out the columns the gate kernels read and matches TP1."""
    num_tokens, hc_mult, dim = 6, 4, 256
    config = SimpleNamespace(hidden_size=dim, hc_mult=hc_mult, rms_norm_eps=1e-6)
    layout = SimpleNamespace(max_ngram_size=3, n_heads=2, head_dim=64)
    n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
    quant_config = None
    if quantized:
        quant_config = DeepseekV4FP8Config.from_config(
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
            }
        )

    torch.manual_seed(0)
    hidden_states = torch.randn(
        num_tokens, hc_mult, dim, dtype=torch.bfloat16, device="cuda"
    )
    rows = torch.randn(
        num_tokens, n_hash_cols, layout.head_dim, dtype=torch.bfloat16, device="cuda"
    )
    q_weight = torch.randn(hc_mult, dim, dtype=torch.bfloat16, device="cuda")
    k_weight = torch.randn(hc_mult, dim, dtype=torch.bfloat16, device="cuda")
    hash_ids = torch.zeros(num_tokens, n_hash_cols, dtype=torch.int32, device="cuda")
    token_mask = torch.arange(num_tokens, device="cuda") % 3 != 1

    monkeypatch.setattr(RocmEngram, "_create_embedding", lambda *args: None)
    monkeypatch.setattr(RocmEngram, "_init_staging", lambda *args: None)
    monkeypatch.setattr(RocmEngram, "embed", lambda self, hash_ids: rows)

    def set_rank(size, rank):
        tp = SimpleNamespace(world_size=size, rank_in_group=rank)
        monkeypatch.setattr(parallel_state, "_TP", tp)

    def build(size, rank, checkpoint=None):
        set_rank(size, rank)
        with (
            set_current_vllm_config(VllmConfig()),
            set_default_torch_dtype(torch.bfloat16),
            torch.device("cuda"),
        ):
            engram = RocmEngram(config, quant_config, layout, 0, False, "engram")
        params = dict(engram.wkv.named_parameters())
        if checkpoint is None:
            checkpoint = {name: _checkpoint_tensor(p) for name, p in params.items()}
        for name, param in params.items():
            param.weight_loader(param, checkpoint[name].cuda())
        engram.wkv.quant_method.process_weights_after_loading(engram.wkv)
        engram.q_weight.data.copy_(q_weight)
        engram.k_weight.data.copy_(k_weight)
        return engram, checkpoint

    reference, checkpoint = build(1, 0)
    assert reference.kv_shards == 1
    expected_kv = reference.wkv(rows.flatten(-2))
    expected = reference(hidden_states, hash_ids, token_mask)

    width = dim // tp_size
    parts = expected_kv.view(num_tokens, hc_mult + 1, tp_size, width)
    ranks = [build(tp_size, rank, checkpoint)[0] for rank in range(tp_size)]
    for rank, engram in enumerate(ranks):
        assert engram.kv_shards == tp_size
        set_rank(tp_size, rank)
        torch.testing.assert_close(
            engram.wkv(rows.flatten(-2)),
            parts[:, :, rank].flatten(1),
            rtol=1e-2,
            atol=1e-2,
        )

    sent: list[torch.Tensor] = []

    def record(x, dim):
        sent.append(x.clone())
        return torch.cat([x] * tp_size)

    def exchange(x, dim):
        return torch.cat(sent)

    for gather in (record, exchange):
        monkeypatch.setattr(rocm_engram_ops, "tensor_model_parallel_all_gather", gather)
        for rank, engram in enumerate(ranks):
            set_rank(tp_size, rank)
            actual = engram(hidden_states, hash_ids, token_mask)
            if gather is exchange:
                torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


def _hash_state() -> NgramHashState:
    state = NgramHashState.__new__(NgramHashState)
    torch.nn.Module.__init__(state)
    state.swa_cache_module = torch.nn.Module()
    state.swa_cache_module.kv_cache = torch.empty(0)
    return state


@pytest.mark.parametrize("num_tokens", [0, 7])
def test_engram_dummy_hashes_have_no_valid_rows(num_tokens):
    """Dummy forwards take part in DP lookups without any valid table IDs."""
    state = _hash_state()
    state.multipliers = torch.empty(2, 4, dtype=torch.int64)
    state.primes = torch.empty(2, 3, 8, dtype=torch.int64)

    hashes, keep = state.dummy_hashes(torch.arange(num_tokens))

    assert hashes.shape == (num_tokens, 2, 24)
    assert hashes.dtype == torch.int32
    assert torch.all(hashes == engram_ops.DEAD_ID)
    assert keep.shape == (num_tokens,) and keep.dtype == torch.bool
    assert not keep.any()


def test_engram_ensure_cache_gates_on_kv_binding():
    """Hashing is skipped while the KV cache is unbound (the profile run)."""
    state = _hash_state()
    assert not state.ensure_cache()
    state.swa_cache_module.kv_cache = torch.empty(4, 64, 1)
    assert state.ensure_cache()
    state.swa_cache_module.kv_cache = torch.empty(0)
    assert not state.ensure_cache()


def _reference_hashes(
    ids,
    positions,
    starts,
    dead,
    window,
    window_dead,
    token_map,
    multipliers,
    primes,
    offsets,
):
    """Scalar n-gram oracle reading history from the chunk, then the window."""
    result = []
    for i, position in enumerate(positions):
        req = min(bisect.bisect_right(starts[1:], i), len(window) - 1)
        chunk_start = positions[starts[req]]
        history, blocked = [], False
        for shift in range(4):
            lookback = position - shift
            if lookback >= chunk_start:
                source = -1 if dead[i - shift] else token_map[ids[i - shift]]
            else:
                col = chunk_start - 1 - lookback
                token = window[req][col]
                if token < 0:
                    source = 0
                else:
                    source = -1 if window_dead[req][col] else token_map[token]
            blocked |= lookback < 0 or source == -1
            history.append(0 if blocked else source)
        layers = []
        for layer, row in enumerate(multipliers):
            rolling, hashes = history[0] * row[0], []
            for j, head_primes in enumerate(primes[layer], start=1):
                rolling ^= history[j] * row[j]
                for head, prime in enumerate(head_primes):
                    col = (j - 1) * len(head_primes) + head
                    hashes.append(rolling % prime + offsets[layer][col])
            layers.append(hashes)
        result.append(layers)
    return torch.tensor(result, dtype=torch.int32)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
@pytest.mark.parametrize("query_len", [1, 17, 257])
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("strided_positions", [False, True])
@pytest.mark.parametrize("large_hashes", [False, True])
def test_engram_hash_replay(query_len, capture, strided_positions, large_hashes):
    """Follow tokens, positions, dead masks and windows as they change across replay."""
    num_tokens = 2 * query_len + 3
    starts = [0, query_len, 2 * query_len]

    def tensor(data, dtype=torch.int64):
        return torch.tensor(data, dtype=dtype, device="cuda")

    input_ids = tensor([0] * num_tokens)
    positions = tensor([0] * (num_tokens * (2 if strided_positions else 1)))
    if strided_positions:
        positions = positions[::2]
    dead_mask = tensor([False] * num_tokens, torch.bool)
    token_map = [i * 3091 if large_hashes else i % 7 for i in range(32)]
    multipliers = (
        engram_ops.compute_hash_multipliers((1, 14), 4, 99092).tolist()
        if large_hashes
        else [[3, 5, 7, 9], [11, 13, 15, 17]]
    )
    primes = (
        [
            [
                [16000057 + 2 * (layer * 24 + j * 8 + h) for h in range(8)]
                for j in range(3)
            ]
            for layer in range(2)
        ]
        if large_hashes
        else [[[19], [23], [29]]] * 2
    )
    offsets = []
    for layer in primes:
        row, offset = [], 0
        for heads in layer:
            for prime in heads:
                row.append(offset)
                offset += prime
        offsets.append(row)
    state = NgramHashState.__new__(NgramHashState)
    torch.nn.Module.__init__(state)
    state.token_map = tensor(token_map, torch.int32)
    state.multipliers = tensor(multipliers)
    state.primes = tensor(primes)
    state.offsets = tensor(offsets)
    state.pad_id = 0
    lookback = tensor([[-1] * 3] * 2, torch.int32)
    lookback_dead = torch.zeros_like(lookback, dtype=torch.bool)
    args = (
        input_ids,
        positions,
        tensor(starts, torch.int32),
        dead_mask,
        lookback,
        lookback_dead,
    )
    op = state
    graph = None
    if capture:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                op(*args)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = op(*args)
        torch.cuda.current_stream().wait_stream(stream)

    for step in range(3):
        ids = [(i + 3 * step) % 32 for i in range(num_tokens)]
        pos = list(range(step * query_len, (step + 1) * query_len)) * 2 + [0] * 3
        dead = [(i + step) % 5 == 0 for i in range(num_tokens)]
        # The second request's oldest window token is unknown on the middle step.
        window = [
            [
                -1 if (step, req, col) == (1, 1, 2) else (7 * step + req + col) % 32
                for col in range(3)
            ]
            for req in range(2)
        ]
        window_dead = [
            [(step + req + col) % 4 == 0 for col in range(3)] for req in range(2)
        ]
        input_ids.copy_(tensor(ids))
        positions.copy_(tensor(pos))
        dead_mask.copy_(tensor(dead, torch.bool))
        lookback.copy_(tensor(window, torch.int32))
        lookback_dead.copy_(tensor(window_dead, torch.bool))
        if graph is None:
            output = op(*args)
        else:
            graph.replay()
        real = 2 * query_len
        expected = _reference_hashes(
            ids[:real],
            pos[:real],
            starts,
            dead,
            window,
            window_dead,
            token_map,
            multipliers,
            primes,
            offsets,
        )
        torch.testing.assert_close(output[:real].cpu(), expected, rtol=0, atol=0)

    empty_output = state(
        input_ids[:0], positions[:0], args[2], dead_mask[:0], *args[4:]
    )
    assert empty_output.shape == (0, 2, len(offsets[0]))


def _hash_ids(requests, tables_meta, capture=False):
    """Run the op on a batch of (token_ids, start, window) requests; `window`
    is the runner's [depth] lookback for that request (None = all unknown).
    Token IDs 14 and 22 stand in for image tokens that break n-grams.
    Returns one [len(token_ids), ...] hash tensor per request."""
    token_map, multipliers, primes, offsets = tables_meta
    depth = multipliers.shape[1] - 1

    def tensor(data, dtype=torch.int64):
        return torch.tensor(data, dtype=dtype, device="cuda")

    input_ids, positions, windows, starts = [], [], [], [0]
    for token_ids, start, window in requests:
        input_ids += token_ids
        positions += list(range(start, start + len(token_ids)))
        windows.append(window or [-1] * depth)
        starts.append(starts[-1] + len(token_ids))
    window = tensor(windows, torch.int32)
    state = _hash_state()
    state.token_map = token_map
    state.multipliers = multipliers
    state.primes = primes
    state.offsets = offsets
    state.pad_id = 0
    input_tensor = tensor(input_ids, torch.int32)
    args = (
        input_tensor,
        tensor(positions),
        tensor(starts, torch.int32),
        (input_tensor == 14) | (input_tensor == 22),
        window,
        (window == 14) | (window == 22),
    )
    out = state(*args)
    if capture:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = state(*args)
        graph.replay()
    return [out[a:b] for a, b in zip(starts, starts[1:])]


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
@pytest.mark.parametrize("capture", [False, True])
def test_lookback_window_reproduces_single_instance(capture):
    """Decoding on a fresh instance whose prompt KV came from elsewhere (P/D,
    offload) must hash like the instance that processed the whole sequence,
    with two requests batched and chunks of 1-2 tokens so in-batch and window
    lookbacks mix within one step. Without a window the first decode token
    hashes padding instead (negative control)."""
    tables_meta = (
        torch.arange(50, dtype=torch.int32, device="cuda"),
        torch.tensor([[3, 5, 7, 9]], device="cuda"),
        torch.tensor([[[97, 89], [83, 79], [73, 71]]], device="cuda"),
        torch.tensor([[0, 97, 186, 269, 348, 421]], device="cuda"),
    )
    depth = 3
    prompts = [[11, 12, 13, 14, 15, 16], [31, 32, 33, 34, 35]]
    decodes = [[21, 22, 23, 24], [41, 42, 43, 44]]
    chunk_sizes = [1, 2, 1]

    reference = _hash_ids(
        [(p + d, 0, None) for p, d in zip(prompts, decodes)], tables_meta
    )

    histories = [list(p) for p in prompts]
    consumed = 0
    for chunk in chunk_sizes:
        batch = []
        for history, decode in zip(histories, decodes):
            start = len(history)
            tokens = decode[consumed : consumed + chunk]
            window = [history[start - 1 - j] for j in range(depth)]
            batch.append((tokens, start, window))
        got = _hash_ids(batch, tables_meta, capture=capture)
        for req, (tokens, start, _) in enumerate(batch):
            assert torch.equal(got[req], reference[req][start : start + chunk]), (
                f"request {req} chunk at {start}"
            )
            histories[req] += tokens
        consumed += chunk

    unseeded = _hash_ids([(decodes[0][:1], len(prompts[0]), None)], tables_meta)
    assert not torch.equal(unseeded[0][0], reference[0][len(prompts[0])])


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
@pytest.mark.parametrize("pcp", [False, True])
def test_v2_model_state_gathers_lookback_window(pcp):
    """The window is gathered on device from the runner's token history."""
    from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState

    depth, max_num_reqs, max_model_len = 3, 6, 16
    state = DeepseekV41ModelState.__new__(DeepseekV41ModelState)
    state.rope_state = None
    state.supports_mm_inputs = False
    state.prompt_embeds_state = None
    state.lookback_token_ids = torch.full(
        (max_num_reqs, depth), -1, dtype=torch.int32, device="cuda"
    )

    all_token_ids = torch.zeros(max_num_reqs, max_model_len, dtype=torch.int32)
    all_token_ids[2, :8] = torch.tensor([11, 12, 13, 14, 15, 16, 21, 22])
    all_token_ids[0, :5] = torch.arange(1, 6)
    req_states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(
            gpu=torch.tensor([0, 9, 8, 6], dtype=torch.int32, device="cuda")
        ),
        all_token_ids=SimpleNamespace(gpu=all_token_ids.cuda()),
    )
    # Batch rows -> request state rows: a request two decode steps in, a fresh
    # request, and one at the end of a 5-token prompt.
    input_batch = SimpleNamespace(
        idx_mapping=torch.tensor(
            [2, 0, 3, 2] if pcp else [2, 0, 3], dtype=torch.int64, device="cuda"
        ),
        query_start_loc=torch.arange(5 if pcp else 4, dtype=torch.int32, device="cuda"),
        positions=torch.tensor([8, 0, 6, 5] if pcp else [8, 0, 6], device="cuda"),
    )
    window = state.prepare_inputs(input_batch, req_states)["lookback_token_ids"]
    assert window is not None
    expected = [
        [22, 21, 16],
        [-1, -1, -1],
        [0, 0, 0],
    ]
    if pcp:
        # The second PCP chunk of request 2 starts at 5, not at its global 8.
        expected.append([15, 14, 13])
    expected.extend([[-1] * depth] * (max_num_reqs - len(expected)))
    assert window.cpu().tolist() == expected
    # Graph capture runs on the dummy inputs and replays read the same buffer.
    dummy = state.prepare_dummy_inputs(num_reqs=3, num_tokens=3)["lookback_token_ids"]
    assert dummy is window and torch.all(dummy == -1)


def _reference_lookup(weight, scale_inv, ids, start, end, block=32):
    """The torch expression the fused kernel replaces."""
    mask = (ids < start) | (ids >= end)
    local = (ids - start).masked_fill(mask, 0).long()
    values = torch.nn.functional.embedding(local, weight)
    scales = torch.nn.functional.embedding(local, scale_inv)
    scales = (scales.to(torch.int32) << 23).view(torch.float32)
    values = values.float().unflatten(-1, (-1, block))
    values = (values * scales.unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
    return values.masked_fill(mask.unsqueeze(-1), 0)


_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _decode_e2m1(packed):
    """[rows, dim // 2] uint8 -> [rows, dim] fp32; even column in the low nibble."""
    lut = torch.tensor(_E2M1_VALUES, device=packed.device)
    nibbles = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2).long()
    return torch.where(nibbles & 0x8 != 0, -1.0, 1.0) * lut[nibbles & 0x7]


def _make_embedding(cpu_offload, rows=4096, dim=256, block=32, packed_fp4=False):
    layer = ParallelEngramEmbedding.__new__(ParallelEngramEmbedding)
    torch.nn.Module.__init__(layer)
    layer.packed_fp4 = packed_fp4
    layer.dim, layer.block_size, layer.tp_size = dim, block, 1
    layer.dp_size = 1
    layer.n_hash_cols = layer.part_n_hash_cols = 24
    layer.head_start = 0
    layer.cpu_offload = cpu_offload
    layer.dp_shared_memory = False
    layer.peer_rows = 0
    layer.part_num_embeddings = rows
    # A window strictly inside the table, so unowned rows are exercised too.
    layer.vocab_start_idx, layer.vocab_end_idx = rows // 4, rows // 4 + rows // 2
    layer._views = layer._view_src = None
    layer._num_sms = torch.cuda.get_device_properties(
        torch.accelerator.current_device_index()
    ).multi_processor_count
    kwargs = (
        {"device": "cpu", "pin_memory": True} if cpu_offload else {"device": "cuda"}
    )
    owned = layer.vocab_end_idx - layer.vocab_start_idx
    if packed_fp4:
        layer.weight = torch.empty(owned, dim // 2, dtype=torch.uint8, **kwargs)
    else:
        layer.weight = torch.empty(owned, dim, dtype=torch.float8_e4m3fn, **kwargs)
    layer.weight_scale_inv = torch.empty(
        owned, dim // block, dtype=torch.uint8, **kwargs
    )
    torch.manual_seed(0)
    if packed_fp4:
        # Every byte value, so all 16 nibbles appear in both halves.
        layer.weight.copy_(torch.randint(0, 256, (owned, dim // 2), dtype=torch.uint8))
    else:
        layer.weight.copy_((torch.randn(owned, dim) * 4).to(torch.float8_e4m3fn))
    layer.weight_scale_inv.copy_(
        torch.randint(120, 134, (owned, dim // block), dtype=torch.uint8)
    )
    return layer


@pytest.mark.parametrize(
    "cpu_offload,use_thp", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("packed_fp4", [False, True])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_engram_meta_initialization_does_not_allocate_host_tables(
    default_vllm_config, cpu_offload, use_thp, packed_fp4
):
    """Encoder-only language-model placeholders must not allocate host storage."""
    with torch.device("meta"):
        layer = ParallelEngramEmbedding(
            36,
            64,
            (17, 19),
            cpu_offload=cpu_offload,
            use_thp=use_thp,
            packed_fp4=packed_fp4,
        )

    assert layer.weight.is_meta and layer.weight_scale_inv.is_meta
    assert layer.weight.shape == (36, 32 if packed_fp4 else 64)
    assert layer.weight_scale_inv.shape == (36, 2)
    assert layer.weight.dtype == (torch.uint8 if packed_fp4 else torch.float8_e4m3fn)
    assert layer.weight_scale_inv.dtype == torch.uint8


@pytest.mark.parametrize("cpu_offload", [False, True])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_engram_layerwise_reload_preserves_storage(
    default_vllm_config, monkeypatch, cpu_offload
):
    """Reload FP8 values and E8M0 scale bytes without replacing host/UVA storage."""
    monkeypatch.setenv("VLLM_RELOAD_MODE", "layerwise")
    with torch.device("cuda"):
        table = ParallelEngramEmbedding(36, 64, (17, 19), cpu_offload=cpu_offload)
        record_metadata_for_reloading(table)
    originals = {
        name: (param, param.data_ptr(), param.weight_loader)
        for name, param in table.named_parameters()
    }
    ids = torch.tensor([[0, 17], [16, 35]], dtype=torch.int32, device="cuda")
    out = torch.empty(2, 2, 64, dtype=torch.bfloat16, device="cuda")

    for value in (1, 2, 1):
        weight = torch.full((36, 64), value, dtype=torch.float32).to(
            torch.float8_e4m3fn
        )
        scales = torch.full((36, 2), 127 + value, dtype=torch.uint8)
        start_reload(table)
        for param in table.parameters():
            assert param.is_meta == (not cpu_offload)
        table.weight.weight_loader(table.weight, weight)
        table.weight_scale_inv.weight_loader(
            table.weight_scale_inv, scales.view(torch.float8_e8m0fnu)
        )
        finish_reload(table, model_config=None, device=torch.device("cuda"))

        for name, expected in (("weight", weight), ("weight_scale_inv", scales)):
            param = getattr(table, name)
            original, pointer, loader = originals[name]
            assert param is original
            assert param.data_ptr() == pointer
            assert param.weight_loader is loader
            if cpu_offload:
                assert param.device.type == "cpu" and param.is_pinned()
            assert torch.equal(
                param.view(torch.uint8).cpu(), expected.view(torch.uint8)
            )
        table.lookup(ids, out)
        expected = _reference_lookup(weight.cuda(), scales.cuda(), ids, 0, 36)
        assert torch.equal(out, expected)


@pytest.mark.parametrize(
    "tp_size,dp_size,n_heads", [(1, 4, 5), (2, 2, 5), (4, 1, 6), (8, 1, 6)]
)
def test_engram_rejects_empty_head_shards(tp_size, dp_size, n_heads, monkeypatch):
    """Reject empty owners before allocating weights or accessing CUDA."""
    monkeypatch.setattr(
        engram_ops, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    monkeypatch.setattr(engram_ops, "get_engram_dp_size", lambda: dp_size)
    monkeypatch.setattr(engram_ops, "get_tensor_model_parallel_rank", lambda: 0)
    with pytest.raises(AssertionError, match="ranks without hash heads"):
        # GPU tables at TP1 shard rows across DP instead of heads.
        ParallelEngramEmbedding(n_heads * 17, 64, (17,) * n_heads, cpu_offload=True)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
@pytest.mark.parametrize(
    "cpu_offload,sort_rows", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
def test_engram_head_shards_reconstruct_checkpoint(
    cpu_offload, sort_rows, tp_size, monkeypatch
):
    """Keep complete buckets and reconstruct head order, including TP padding,
    whether or not the host lookup sorts its rows by table offset."""
    if sort_rows:
        monkeypatch.setattr(
            engram_ops, "_engram_lookup_thresholds", lambda _: (0, None)
        )
    head_sizes = (17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73)
    num_rows, dim = sum(head_sizes), 64
    torch.manual_seed(0)
    weight = torch.randn(num_rows + 7, dim).to(torch.float8_e4m3fn)
    scales = torch.randint(120, 134, (num_rows + 7, dim // 32), dtype=torch.uint8)
    hashes = torch.empty(7, 2, len(head_sizes), dtype=torch.int32, device="cuda")
    start = 0
    for head, size in enumerate(head_sizes):
        hashes[:, :, head].random_(start, start + size)
        hashes[0, :, head] = start
        hashes[-1, :, head] = start + size - 1
        start += size
    ids = hashes[:, 1]
    expected = _reference_lookup(weight.cuda(), scales.cuda(), ids, 0, num_rows)
    monkeypatch.setattr(
        engram_ops, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    shards = []
    layers = []
    for rank in range(tp_size):
        monkeypatch.setattr(
            engram_ops, "get_tensor_model_parallel_rank", lambda rank=rank: rank
        )
        with torch.device("cuda"):
            layer = ParallelEngramEmbedding(
                num_rows + 7, dim, head_sizes, cpu_offload=cpu_offload
            )
        layer.weight.weight_loader(layer.weight, weight)
        layer.weight_scale_inv.weight_loader(
            layer.weight_scale_inv, scales.view(torch.float8_e8m0fnu)
        )
        out = torch.empty(
            len(ids),
            layer.part_n_hash_cols,
            dim,
            device="cuda",
            dtype=torch.bfloat16,
        )
        layer.lookup(ids, out)
        shards.append(out)
        layers.append(layer)
    gathered = torch.cat(shards, dim=1)
    torch.testing.assert_close(gathered[:, : len(head_sizes)], expected, rtol=0, atol=0)
    assert torch.count_nonzero(gathered[:, len(head_sizes) :]) == 0
    assert sum(layer.part_num_embeddings for layer in layers) == num_rows

    def gather(local, dim):
        torch.testing.assert_close(local, shards[0], rtol=0, atol=0)
        return torch.cat(shards, dim=dim)

    monkeypatch.setattr(engram_ops, "tensor_model_parallel_all_gather", gather)
    torch.testing.assert_close(layers[0](ids), expected, rtol=0, atol=0)
    module = Engram.__new__(Engram)
    torch.nn.Module.__init__(module)
    module.embed_tokens = layers[0]
    module.use_sequence_parallel = False
    module.staged_rows = torch.empty_like(shards[0])
    module.prepare_embeddings(ids)
    torch.testing.assert_close(module.embed(ids), expected, rtol=0, atol=0)
    # Slicing before head reordering must preserve padded heads and tokens.
    module.use_sequence_parallel = True
    chunk = (len(ids) + tp_size - 1) // tp_size
    padded = torch.nn.functional.pad(expected, (0, 0, 0, 0, 0, (-len(ids)) % tp_size))
    for rank in range(tp_size):
        monkeypatch.setattr(
            engram_ops, "get_tensor_model_parallel_rank", lambda rank=rank: rank
        )
        torch.testing.assert_close(
            module.embed(ids), padded[rank * chunk : (rank + 1) * chunk], rtol=0, atol=0
        )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA host prefetch")
@pytest.mark.parametrize("sort_rows", [False, True])
@pytest.mark.parametrize(
    "fmt", ["fp8", "software_fp8", "packed_fp8", "packed_fp8_wide", "packed_fp4"]
)
@pytest.mark.parametrize("mode", ["ready", "late", "wrong_hash"])
def test_engram_host_prefetch_matches_regular_lookup(sort_rows, fmt, mode):
    """Use staging only for matching rows; preserve the regular lookup bits."""
    from vllm.triton_utils import tl
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    torch.manual_seed(0)
    packed = fmt in ("packed_fp8", "packed_fp8_wide")
    packed_fp4 = fmt == "packed_fp4"
    # GPUs below SM89 decode E4M3 from uint8 rows.
    software_fp8 = fmt == "software_fp8"
    byte_rows = packed_fp4 or software_fp8
    word = tl.uint64 if fmt == "packed_fp8_wide" else tl.uint8
    rows, tokens, heads, dim = 4096, 17, 24, 256
    row_bytes = dim // 2 if packed_fp4 else dim
    weight = torch.empty(rows, row_bytes, dtype=torch.uint8, pin_memory=True)
    weight.random_(0, 256 if packed_fp4 else 120)
    scales = torch.empty(rows, dim // 32, dtype=torch.uint8, pin_memory=True)
    scales.random_(120, 134)
    ids = torch.randint(0, rows, (tokens, 2, heads), device="cuda", dtype=torch.int32)
    ids = ids[:, 1]  # Strided like one layer's slice of the hash matrix.
    ids[0, 0], ids[-1, -1] = -1, rows
    flat = ids.flatten()
    cpu_rows = flat.clamp(0, rows - 1).cpu().long()
    staged_u8 = weight[cpu_rows].cuda()
    staged = staged_u8 if byte_rows else staged_u8.view(torch.float8_e4m3fn)
    staged_scales = scales[cpu_rows].cuda()
    staged_hashes = flat.clone()
    ready = torch.tensor([int(mode != "late")], device="cuda", dtype=torch.int64)
    if mode == "late":
        staged_u8.zero_()
    elif mode == "wrong_hash":
        staged_hashes[::7] += 1
        staged_u8[::7] = 0

    ordered, destination = ids, ids
    if sort_rows:
        ordered, destination = flat.sort()
        destination = destination.int()
    width = dim + dim // 32 if packed else dim
    expected = torch.empty(
        tokens,
        heads,
        width,
        device="cuda",
        dtype=torch.uint8 if packed else torch.bfloat16,
    )
    actual = torch.empty_like(expected)
    weight_uva = get_accelerator_view_from_cpu_tensor(
        weight if byte_rows else weight.view(torch.float8_e4m3fn)
    )
    scales_uva = get_accelerator_view_from_cpu_tensor(scales)

    def lookup(out, **kwargs):
        engram_ops._engram_lookup_kernel[(4,)](
            weight_uva,
            scales_uva,
            ordered,
            destination,
            out,
            0,
            rows,
            flat.numel(),
            *ids.stride(),
            HEAD_START=0,
            LOCAL_HEADS=heads,
            TOTAL_HEADS=heads,
            DIM=dim,
            QUANT_BLOCK=32,
            BLOCK_R=16,
            GRID=4,
            SORTED=sort_rows,
            PACKED=packed,
            OUT_STRIDE=out.stride(0),
            WORD=word,
            PACKED_FP4=packed_fp4,
            SOFTWARE_FP8=software_fp8,
            **kwargs,
        )

    lookup(expected)
    torch.accelerator.synchronize()
    if mode == "ready":
        # A fallback-only implementation must fail even when outputs look correct.
        weight.zero_()
    lookup(
        actual,
        prefetch_values=staged,
        prefetch_scales=staged_scales,
        prefetch_ids=staged_hashes,
        prefetch_ready=ready,
        prefetch_token=1,
        prefetch_sorted=sort_rows,
    )
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_engram_host_prefetch_hashes_match_gpu():
    """Host prefetch stages the rows the GPU hashes to, across chunk lookback
    and prompt-start padding; hashes past the table stage nothing."""
    multipliers = engram_ops.compute_hash_multipliers((1,), 4, 50)
    primes = torch.tensor([[[97, 89], [83, 79], [73, 71]]])
    offsets = torch.tensor([[0, 97, 186, 269, 348, 421]])
    tables_meta = (
        torch.arange(50, dtype=torch.int32, device="cuda"),
        multipliers.cuda(),
        primes.cuda(),
        offsets.cuda(),
    )
    prompts = [list(range(30, 39)), list(range(40, 46)), list(range(23, 30))]
    starts, counts, back = [0, 4, 1], [5, 2, 6], 3
    requests = [
        (
            prompt[start : start + count],
            start,
            [prompt[start - 1 - j] if start > j else -1 for j in range(back)],
        )
        for prompt, start, count in zip(prompts, starts, counts)
    ]
    expected = torch.cat(_hash_ids(requests, tables_meta))[:, 0]
    expected = expected.flatten().cpu().numpy()

    histories = [np.array(prompt, np.int32) for prompt in prompts]
    window = engram_ops._prefetch_window(histories, starts, counts, back)
    assert engram_ops._prefetch_window(histories, [4], [6], back) is None
    rng = np.random.default_rng(0)
    weight = rng.integers(0, 256, (400, 8), dtype=np.uint8)
    scales = rng.integers(0, 256, (400, 1), dtype=np.uint8)
    values = np.zeros((expected.size, 8), np.uint8)
    staged_scales = np.zeros((expected.size, 1), np.uint8)
    hashes = np.zeros(expected.size, np.int32)
    counts_arr = np.array(counts, np.int64)
    base = engram_ops._prefetch_window_base(counts_arr, back)
    w_src, v_dst = engram_ops._as_u64_rows(weight, values)
    s_src, s_dst = engram_ops._as_u64_rows(scales, staged_scales)
    prepare = engram_ops._build_prefetch_gather()
    # Test multi-chunk gather (matching _upload's chunked H2D pipeline).
    mid = int(counts_arr.sum()) // 2
    for tok_start, tok_end in ((0, mid), (mid, int(counts_arr.sum()))):
        prepare(
            window,
            base,
            np.arange(50, dtype=np.int64),
            0,
            multipliers[0].numpy(),
            primes[0].numpy(),
            offsets[0].numpy(),
            w_src,
            s_src,
            v_dst,
            s_dst,
            hashes,
            tok_start,
            tok_end,
        )

    in_table = expected < len(weight)
    assert in_table.any() and not in_table.all()
    np.testing.assert_array_equal(hashes, np.where(in_table, expected, -1))
    np.testing.assert_array_equal(values[in_table], weight[expected[in_table]])
    np.testing.assert_array_equal(staged_scales[in_table], scales[expected[in_table]])


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA host prefetch")
def test_engram_host_prefetch_lifecycle():
    """Two layers over three chunked prompt steps reuse both staging slots and
    read only staged rows, bitwise equal to the regular lookup; close twice."""
    heads, ngram = 8, 4
    tables_meta = (
        torch.arange(50, dtype=torch.int32, device="cuda"),
        engram_ops.compute_hash_multipliers((1, 2), ngram, 50).cuda(),
        torch.full((2, ngram - 1, heads), 97, device="cuda"),
        (torch.arange((ngram - 1) * heads, device="cuda") * 97).repeat(2, 1),
    )
    state = _hash_state()
    state.token_map, state.multipliers, state.primes, state.offsets = tables_meta
    state.pad_id = 0
    layers = []
    for index in range(2):
        layer = Engram.__new__(Engram)
        torch.nn.Module.__init__(layer)
        layer.layer_hash_index, layer.use_sequence_parallel = index, False
        emb = layer.embed_tokens = _make_embedding(cpu_offload=True)
        # An unsharded table from hash 0; the last columns hash past its end.
        emb.vocab_start_idx, emb.vocab_end_idx = 0, emb.weight.shape[0]
        emb.row_bytes = emb.dim
        with torch.device("cuda"):
            layer._init_staging(16, emb.dim)
        layers.append(layer)
    prefetch = engram_ops.EngramHostPrefetch(
        torch.nn.ModuleList([state, *layers]), threads=2, max_graph_tokens=0
    )
    # _hash_ids treats tokens 14 and 22 as image tokens; avoid them.
    prompts = {"a": list(range(30, 42)), "b": [*range(23, 30), *range(40, 45)]}
    new_reqs = [
        SimpleNamespace(req_id=r, prefill_token_ids=p) for r, p in prompts.items()
    ]
    slots = []
    for step, bounds in enumerate(
        [((0, 5), (0, 4)), ((5, 9), (4, 8)), ((9, 12), (8, 12))]
    ):
        requests = [
            (p[s:e], s, [p[s - 1 - j] if s > j else -1 for j in range(ngram - 1)])
            for p, (s, e) in zip(prompts.values(), bounds)
        ]
        hashes = torch.cat(_hash_ids(requests, tables_meta))
        n = hashes.shape[0]
        expected = [torch.empty_like(layer.staged_rows[:n]) for layer in layers]
        for i, layer in enumerate(layers):
            layer.embed_tokens.lookup(hashes[:, i], expected[i])
        torch.accelerator.synchronize()

        prefetch.begin_step(
            SimpleNamespace(
                finished_req_ids=set(),
                preempted_req_ids=None,
                scheduled_new_reqs=new_reqs if step == 0 else [],
            )
        )
        batch = SimpleNamespace(
            num_tokens=n,
            num_scheduled_tokens=[e - s for s, e in bounds],
            idx_mapping_np=np.arange(2),
            req_ids=list(prompts),
        )
        prefetch.submit(batch, np.array([s for s, _ in bounds], np.int32))
        slot = prefetch.pending
        assert slot is not None and slot.future is not None
        slots.append(slot)
        slot.future.result()
        prefetch.stream.synchronize()

        # Zero the host tables, so any regular read would show up as zeros.
        tables = [layer.embed_tokens.weight.view(torch.uint8) for layer in layers]
        saved = [table.clone() for table in tables]
        for table in tables:
            table.zero_()
        for i, layer in enumerate(layers):
            layer.prepare_embeddings(hashes[:, i])
        actual = [layer.embed(hashes[:, i]) for i, layer in enumerate(layers)]
        torch.accelerator.synchronize()
        for table, original in zip(tables, saved):
            table.copy_(original)
        for got, want in zip(actual, expected):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))

    assert slots[0] is slots[2] and slots[1] is not slots[0]
    assert prefetch.stats["submitted"] == 3
    prefetch.close()
    prefetch.close()
    assert all(layer._host_prefetch is None for layer in layers)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
def test_engram_lookup_reuses_jit_across_token_shapes():
    """Runtime token counts and launch grids share one JIT variant per tile
    size, on either side of the 128-row tile threshold on any SM count."""
    layer = _make_embedding(cpu_offload=False)
    kernel = engram_ops._engram_lookup_kernel
    kernel_cache = kernel.device_caches[torch.accelerator.current_device_index()][0]
    kernel_cache.clear()

    cache_sizes = []
    for background in (False, True):
        grid = layer._num_sms // 2 if background else layer._num_sms
        # The fewest tokens whose rows fill the grid with 128-row tiles.
        large = -(-128 * grid // 24)
        for num_tokens in (1, 7, large - 1, large, 2 * large):
            ids = torch.zeros(num_tokens, 24, dtype=torch.int32, device="cuda")
            out = torch.empty(
                num_tokens,
                24,
                layer.dim,
                dtype=torch.bfloat16,
                device="cuda",
            )
            layer.lookup(ids, out, background=background)
            cache_sizes.append(len(kernel_cache))

    # 16-row tiles, then 128-row tiles; the background grid adds neither.
    assert cache_sizes == [1, 1, 1, 2, 2] + [2] * 5


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
@pytest.mark.parametrize("cpu_offload", [False, True])
@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("packed", [False, True])
# 1024 tokens fill the grid with 128-row tiles.
@pytest.mark.parametrize("num_tokens", [1, 7, 256, 1024])
def test_engram_lookup_matches_torch(cpu_offload, background, packed, num_tokens):
    """The fused gather must be bit-exact with the torch dequant path it
    replaces, from HBM and from pinned host memory alike, and must contribute
    zeros for rows another TP rank owns."""
    layer = _make_embedding(cpu_offload)
    cols, rows = 24, layer.part_num_embeddings
    ids = torch.randint(0, rows, (num_tokens, cols), dtype=torch.int32, device="cuda")
    expected = _reference_lookup(
        layer.weight.cuda(),
        layer.weight_scale_inv.cuda(),
        ids,
        layer.vocab_start_idx,
        layer.vocab_end_idx,
    )
    width = layer.dim + layer.dim // 32 if packed else layer.dim
    dtype = torch.uint8 if packed else torch.bfloat16
    out = torch.empty(num_tokens, cols, width, dtype=dtype, device="cuda")
    layer.lookup(ids, out, background=background)
    if packed:
        values = out[..., : layer.dim].view(torch.float8_e4m3fn)
        out = dequant_mxfp8_to_bf16(values, out[..., layer.dim :])
    assert torch.equal(out, expected)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
@pytest.mark.parametrize("use_thp", [False, True])
@pytest.mark.parametrize("register_fails", [False, True])
def test_engram_use_thp_lookup_and_fallback(monkeypatch, register_fails, use_thp):
    """Huge-page tables and their pinned fallback both give exact lookup rows."""
    monkeypatch.setattr(engram_ops, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(engram_ops, "get_tensor_model_parallel_rank", lambda: 0)
    if register_fails:
        monkeypatch.setattr(
            torch.cuda.cudart(), "cudaHostRegister", lambda *_: SimpleNamespace(value=1)
        )
    rows, dim = 32769, 64
    with torch.device("cuda"):
        layer = ParallelEngramEmbedding(
            rows, dim, (rows,), cpu_offload=True, use_thp=use_thp
        )
    assert layer.weight.is_pinned() and layer.weight_scale_inv.is_pinned()
    same_storage = layer.weight.untyped_storage().data_ptr() == (
        layer.weight_scale_inv.untyped_storage().data_ptr()
    )
    registered = (use_thp or current_platform.is_rocm()) and not register_fails
    assert same_storage == registered
    layer.weight.data.fill_(2)
    layer.weight_scale_inv.data.fill_(127)
    ids = torch.tensor(
        [[0], [rows - 1], [-1], [rows]], device="cuda", dtype=torch.int32
    )
    out = torch.empty(4, 1, dim, device="cuda", dtype=torch.bfloat16)
    layer.lookup(ids, out, background=True)
    expected = torch.zeros_like(out)
    expected[:2] = 2
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_engram_shared_prefetch_stream_waits_per_layer(monkeypatch):
    """Consuming a layer must not wait for later layers on the shared stream."""
    stream = torch.cuda.Stream()
    modules = []
    for _ in range(2):
        module = Engram.__new__(Engram)
        torch.nn.Module.__init__(module)
        module._prefetch_stream = stream
        module.embed_tokens = _make_embedding(cpu_offload=True)
        module.use_sequence_parallel = False
        with torch.device("cuda"):
            module._init_staging(8, module.embed_tokens.dim)
        assert module._prefetch_stream is stream
        modules.append(module)
    hashes = torch.randint(1024, 3072, (8, 2, 24), device="cuda", dtype=torch.int32)
    modules[0].prepare_embeddings(hashes[:, 0])
    modules[1].prepare_embeddings(hashes[:, 1])

    # Independent CUDA streams can serialize; check the requested dependency
    # instead of assuming the second lookup is still running at a given time.
    waits = []
    wait_event = torch.cuda.Stream.wait_event

    def record_wait_event(consumer, event):
        waits.append((consumer, event))
        return wait_event(consumer, event)

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda.Stream, "wait_event", record_wait_event)
        rows = modules[0].embed(hashes[:, 0])

    assert modules[0]._prefetch_done is not None
    assert waits == [(torch.cuda.current_stream(), modules[0]._prefetch_done)]
    torch.cuda.current_stream().synchronize()
    layer = modules[0].embed_tokens
    expected = _reference_lookup(
        layer.weight.cuda(),
        layer.weight_scale_inv.cuda(),
        hashes[:, 0],
        layer.vocab_start_idx,
        layer.vocab_end_idx,
    )
    torch.testing.assert_close(rows, expected, rtol=0, atol=0)
    torch.accelerator.synchronize()


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
@pytest.mark.parametrize("cpu_offload", [False, True])
@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 7, 256])
def test_engram_mxfp4_lookup_matches_torch(cpu_offload, background, num_tokens):
    """Packed E2M1 rows with UE8M0 scales must dequantize bit-exactly like the
    torch reference, from HBM and from pinned host memory, with zeros for rows
    another TP rank owns."""
    layer = _make_embedding(cpu_offload, packed_fp4=True)
    cols, rows = 24, layer.part_num_embeddings
    ids = torch.randint(0, rows, (num_tokens, cols), dtype=torch.int32, device="cuda")
    expected = _reference_lookup(
        _decode_e2m1(layer.weight.cuda()),
        layer.weight_scale_inv.cuda(),
        ids,
        layer.vocab_start_idx,
        layer.vocab_end_idx,
    )
    out = torch.empty(num_tokens, cols, layer.dim, dtype=torch.bfloat16, device="cuda")
    layer.lookup(ids, out, background=background)
    assert torch.equal(out, expected)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
@pytest.mark.parametrize(
    "cpu_offload,use_thp", [(False, False), (True, False), (True, True)]
)
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_engram_packed_weight_is_half_width_uint8(
    default_vllm_config, cpu_offload, use_thp
):
    dim, head_sizes = 256, (31,) * 24
    with torch.device("cuda"):
        layer = ParallelEngramEmbedding(
            sum(head_sizes),
            dim,
            head_sizes,
            cpu_offload=cpu_offload,
            use_thp=use_thp,
            packed_fp4=True,
        )
    assert layer.weight.shape == (layer.part_num_embeddings, dim // 2)
    assert layer.weight.dtype == torch.uint8
    indices = torch.zeros(1, len(head_sizes), dtype=torch.int32, device="cuda")
    out = torch.full(
        (1, len(head_sizes) * (dim + dim // 32)), 42, dtype=torch.uint8, device="cuda"
    )
    with pytest.raises(ValueError, match="packed FP8 output"):
        layer.lookup(indices, out)
    assert torch.all(out == 42)


@pytest.mark.parametrize(
    "quant_config,expected",
    [
        (None, False),
        ({"engram_embed_quant": "fp8"}, False),
        ({"engram_embed_quant": "mxfp4"}, True),
        (
            {
                "engram_embed_quant": "mxfp4",
                "engram_embed_block_size": 32,
                "engram_embed_scale_dtype": "ue8m0",
                "engram_embed_layers": [1, 14],
            },
            True,
        ),
        ({"engram_embed_quant": "nvfp4"}, "engram_embed_quant"),
        (
            {"engram_embed_quant": "mxfp4", "engram_embed_block_size": 16},
            "engram_embed_block_size",
        ),
        (
            {"engram_embed_quant": "mxfp4", "engram_embed_scale_dtype": "float32"},
            "engram_embed_scale_dtype",
        ),
        (
            {"engram_embed_quant": "mxfp4", "engram_embed_layers": [1]},
            "engram_embed_layers",
        ),
    ],
)
def test_engram_embedding_format_follows_checkpoint_config(quant_config, expected):
    """Resolve storage before allocation and reject unsupported checkpoint layouts."""
    config = DeepseekV41Config(
        text_config={
            "engram_layer_ids": [1, 14],
            "engram_num_embeddings": [72, 72],
            "engram_max_ngram_size": 2,
            "engram_n_heads": 4,
            "engram_head_dim": 32,
            "engram_compressed_vocab_size": 32,
            "engram_pad_token_id": 0,
            "engram_vocab_size": 3,
        },
        quantization_config=quant_config,
    )
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            EngramLayout(config)
    else:
        layout = EngramLayout(config)
        assert layout.packed_fp4 is expected
        assert layout.row_bytes == (16 if expected else 32)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
@pytest.mark.parametrize("cpu_offload", [None, False])
def test_engram_constructor_honors_offload(monkeypatch, cpu_offload):
    """Default offload uses pinned storage and the given stream; False uses HBM."""
    from vllm.config import EngramConfig

    config = SimpleNamespace(hidden_size=16, hc_mult=1, rms_norm_eps=1e-6)
    layout = SimpleNamespace(
        num_embeddings=(72,),
        head_dim=32,
        max_ngram_size=2,
        n_heads=24,
        primes=(((3,) * 24,),),
        packed_fp4=False,
    )
    vllm_config = SimpleNamespace(
        engram_config=EngramConfig()
        if cpu_offload is None
        else EngramConfig(cpu_offload=cpu_offload),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
    )
    offloaded = vllm_config.engram_config.cpu_offload
    monkeypatch.setattr(engram_ops, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(engram_ops, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(engram_ops, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        engram_ops, "ColumnParallelLinear", lambda *a, **k: torch.nn.Identity()
    )
    stream = torch.cuda.Stream()
    with torch.device("cuda"):
        module = Engram(
            config, None, layout, 0, False, "engram", prefetch_stream=stream
        )
    layer = module.embed_tokens
    if offloaded:
        assert layer.weight.device.type == "cpu" and layer.weight.is_pinned()
    else:
        assert layer.weight.device.type == "cuda"
    layer.weight.data.copy_(torch.randn(layer.weight.shape).to(torch.float8_e4m3fn))
    layer.weight_scale_inv.data.fill_(127)
    streams = []
    lookup = layer.lookup

    def track_lookup(ids, out, background=False):
        streams.append(torch.cuda.current_stream())
        lookup(ids, out, background=background)

    monkeypatch.setattr(layer, "lookup", track_lookup)
    main = torch.cuda.current_stream()
    ids = torch.randint(
        layer.vocab_start_idx,
        layer.vocab_end_idx,
        (8, 24),
        device="cuda",
        dtype=torch.int32,
    )
    module.prepare_embeddings(ids)
    expected = _reference_lookup(
        layer.weight.cuda(),
        layer.weight_scale_inv.cuda(),
        ids,
        layer.vocab_start_idx,
        layer.vocab_end_idx,
    )
    torch.testing.assert_close(module.embed(ids), expected, atol=0, rtol=0)
    if offloaded:
        assert streams == [stream]
    else:
        assert streams == [main]


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
@pytest.mark.parametrize(
    "cpu_offload,delay",
    [(False, None), (True, None), (True, "producer"), (True, "lookup")],
)
@pytest.mark.parametrize("capture", ["eager", "full", "breakable"])
def test_engram_prepared_rows_survive_graph_breaks(cpu_offload, capture, delay):
    """Temporary lookup IDs survive allocator reuse and graph replay."""
    _run_engram_prepared_rows(cpu_offload, capture, delay=delay)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.parametrize(
    "missing_dependency", ["record_stream", "producer_wait", "consumer_wait"]
)
def test_engram_prefetch_detects_missing_dependency(monkeypatch, missing_dependency):
    """Negative controls must expose incorrect rows when a dependency is removed."""
    if (
        missing_dependency == "record_stream"
        and torch.cuda.memory.get_allocator_backend() != "native"
    ):
        pytest.skip(
            "The allocator reuse negative control requires the native allocator"
        )

    def start(self, hash_ids, rows):
        stream = self._prefetch_stream
        if missing_dependency != "producer_wait":
            stream.wait_stream(torch.cuda.current_stream())
        if missing_dependency != "record_stream":
            hash_ids.record_stream(stream)
        with torch.cuda.stream(stream):
            self.embed_tokens.lookup(hash_ids, rows, background=True)
            self._prefetch_done.record(stream)

    def finish(self, event):
        pass

    monkeypatch.setattr(Engram, "_start_prefetch", start)
    if missing_dependency == "consumer_wait":
        monkeypatch.setattr(Engram, "_finish_prefetch", finish)
    delay = "producer" if missing_dependency == "producer_wait" else "lookup"
    try:
        with pytest.raises(
            AssertionError, match=r"Tensor-likes are not (?:equal|close)!"
        ):
            _run_engram_prepared_rows(True, "eager", delay=delay)
    finally:
        torch.accelerator.synchronize()


def _run_engram_prepared_rows(
    cpu_offload, capture, tp_size=1, rank=0, use_sequence_parallel=False, delay=None
):
    from vllm.compilation.breakable_cudagraph import (
        BreakableCUDAGraphCapture,
        eager_break_during_capture,
    )

    layer = _make_embedding(cpu_offload)
    if delay == "lookup":
        lookup = layer.lookup

        def delayed_lookup(indices, out, background=False):
            torch.cuda._sleep(2_000_000)
            lookup(indices, out, background=background)

        layer.lookup = delayed_lookup
    cols, num_tokens = (23, 65) if use_sequence_parallel else (24, 64)
    layer.n_hash_cols = cols
    layer.tp_size = tp_size
    layer.part_n_hash_cols = (cols + tp_size - 1) // tp_size
    layer.head_start = rank * layer.part_n_hash_cols
    engram = Engram.__new__(Engram)
    torch.nn.Module.__init__(engram)
    engram.embed_tokens = layer
    engram._prefetch_stream = torch.cuda.Stream() if cpu_offload else None
    engram._prefetch_done = torch.cuda.Event() if cpu_offload else None
    # Exercise the production eager boundaries even when the test process
    # imported Engram before breakable graphs were enabled.
    if capture == "breakable":
        import vllm.envs as envs

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(envs, "VLLM_USE_BREAKABLE_CUDAGRAPH", True)
            for name in ("_start_prefetch", "_finish_prefetch"):
                fn = eager_break_during_capture(inspect.unwrap(getattr(Engram, name)))
                setattr(engram, name, fn.__get__(engram, Engram))
    engram.use_sequence_parallel = use_sequence_parallel
    engram.staged_rows = torch.empty(
        num_tokens,
        layer.part_n_hash_cols,
        layer.dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    # Match the non-contiguous per-layer slice of the model hash tensor.
    hashes = torch.randint(
        0,
        layer.part_num_embeddings,
        (num_tokens, 2, cols),
        dtype=torch.int32,
        device="cuda",
    )
    src = hashes[:, 1]
    local_tokens = (
        (num_tokens + tp_size - 1) // tp_size if use_sequence_parallel else num_tokens
    )
    out = torch.empty(
        local_tokens, cols, layer.dim, dtype=torch.bfloat16, device="cuda"
    )
    embed = engram.embed
    if capture == "compiled":
        embed = torch.compile(embed, backend="eager", fullgraph=True, dynamic=True)

    def step(cap=None):
        if delay == "producer":
            torch.cuda._sleep(2_000_000)
        # Drop the last reference to a non-contiguous input after launching lookup.
        engram.prepare_embeddings(hashes.clone()[:, 1])
        # Exercise same-size allocator reuse before consuming the prefetched rows.
        torch.empty_like(hashes).fill_(layer.part_num_embeddings - 1)
        if cap is not None:
            cap.add_eager(lambda: None)
        out.copy_(embed(src))

    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        step()
    torch.cuda.current_stream().wait_stream(warmup)

    graph = None
    if capture == "full":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
    elif capture == "breakable":
        graph = BreakableCUDAGraphCapture()
        with torch.cuda.stream(warmup), graph:
            step(graph)
        torch.cuda.current_stream().wait_stream(warmup)
        assert graph.num_eager_breaks == (3 if cpu_offload else 1)

    for _ in range(3):
        # Eager prefill can overwrite staging rows between decode replays.
        hashes.random_(0, layer.part_num_embeddings)
        step()
        hashes.random_(0, layer.part_num_embeddings)
        if graph is None:
            step()
        else:
            graph.replay()
        expected = _reference_lookup(
            layer.weight.cuda(),
            layer.weight_scale_inv.cuda(),
            src,
            layer.vocab_start_idx,
            layer.vocab_end_idx,
        )
        if use_sequence_parallel:
            expected = torch.nn.functional.pad(
                expected, (0, 0, 0, 0, 0, (-num_tokens) % tp_size)
            )[rank * local_tokens : (rank + 1) * local_tokens]
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


def _engram_tp_worker(rank, tp_size, port):
    from tests.utils import init_test_distributed_environment
    from vllm.distributed import cleanup_dist_env_and_memory

    torch.accelerator.set_device_index(rank)
    init_test_distributed_environment(tp_size, 1, rank, str(port), local_rank=rank)
    try:
        for cpu_offload in (False, True):
            for sp in (False, True):
                for capture in ("eager", "compiled", "full", "breakable"):
                    _run_engram_prepared_rows(cpu_offload, capture, tp_size, rank, sp)
    finally:
        cleanup_dist_env_and_memory()


@pytest.mark.distributed(num_gpus=2)
@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm required"
)
def test_engram_head_collectives_survive_graph_breaks():
    """All-gather preserves head order and local SP tokens across graph replay."""
    from vllm.utils.network_utils import get_open_port

    if torch.accelerator.device_count() < 2:
        pytest.skip("Requires two GPUs")
    torch.multiprocessing.spawn(_engram_tp_worker, args=(2, get_open_port()), nprocs=2)
