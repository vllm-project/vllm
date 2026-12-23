# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's AITER MXFP4 experts, which hand each route's unnormalized GEMM2 row to
the per-expert RMSNorm hook, score prompts like its BF16 Triton experts on the
same expert weights."""

import json
import os
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import ray
import torch
from safetensors.torch import load_file, save_file

from tests.models.ergo.test_mega_moe import (
    CONFIG,
    ENGINE_ARGS,
    MEAN_GAP,
    SAMPLING_PARAMS,
    _assert_close,
    _prompt_logprobs,
    _spawned,
    _spawned_multi_gpu_test,
    _write_checkpoint,
)
from tests.models.utils import check_logprobs_close
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from tests.utils import multi_gpu_marks, multi_process_parallel
from vllm.inputs import TokensPrompt
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams


def _aiter_experts() -> tuple[str, str | None, dict] | None:
    """This GPU's AITER MXFP4 experts for Ergo, their activation format and the
    engine args both arms need."""
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950, on_gfx1250

        if on_gfx950():
            return "ErgoAiterMxfp4Experts", None, {}
        if on_gfx1250():
            # The default, ROCM_ATTN, raises a hardware exception on gfx1250.
            return (
                "AiterTritonMxfp4Mxfp8Experts",
                "mxfp8",
                {"attention_backend": "TRITON_ATTN"},
            )
    return None


AITER_EXPERTS = _aiter_experts()
pytestmark = pytest.mark.skipif(
    AITER_EXPERTS is None, reason="gfx950 or gfx1250 ROCm only"
)

# amd_kernels' fused EP and its replicated shared expert run only with gfx950's
# AITER experts.
gfx950_only = pytest.mark.skipif(
    AITER_EXPERTS is None or AITER_EXPERTS[0] != "ErgoAiterMxfp4Experts",
    reason="gfx950 ROCm only",
)

_FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _mxfp4_grid_weight(shape: torch.Size, g: torch.Generator) -> torch.Tensor:
    """`[E, in, out]` BF16 weights that MXFP4 represents exactly: every 32-wide
    block along `in` is a power-of-two scale times E2M1 values, one of them
    ±6, so online quantization picks that scale and loses nothing."""
    num_experts, k, n = shape
    values = _FP4_GRID[torch.randint(len(_FP4_GRID), (num_experts, k, n), generator=g)]
    values.view(num_experts, k // 32, 32, n)[:, :, 0] = 6.0
    signs = torch.randint(2, (num_experts, k, n), generator=g) * 2 - 1
    # Roughly unit-variance outputs, as in the BF16 checkpoint.
    scale = 2.0 ** torch.randint(-6, -4, (num_experts, k // 32, 1, n), generator=g)
    blocks = (values * signs).view(num_experts, k // 32, 32, n) * scale
    return blocks.view(shape).to(torch.bfloat16)


def _write_mxfp4_grid_checkpoint(path: Path) -> list[list[int]]:
    prompts = _write_checkpoint(path)
    file = str(path / "model.safetensors")
    state = load_file(file)
    g = torch.Generator().manual_seed(1)
    for name, weight in state.items():
        if name.endswith(("feed_forward.up_proj", "feed_forward.down_proj")):
            state[name] = _mxfp4_grid_weight(weight.shape, g)
    save_file(state, file)
    return prompts


def _experts_types(model) -> set[str]:
    from vllm.models.ergo.amd.moe import ErgoMoE

    return {
        type(m.experts.routed_experts.quant_method.moe_kernel.fused_experts).__name__
        for m in model.modules()
        if isinstance(m, ErgoMoE)
    }


@pytest.mark.parametrize(
    "tp_size", [1, pytest.param(2, marks=multi_gpu_marks(num_gpus=2))]
)
@_spawned
def test_aiter_mxfp4_matches_triton_experts(
    vllm_runner, tmp_path: Path, monkeypatch, tp_size
):
    # `apply_model` sends a function to the workers.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    prompts = [
        TokensPrompt(prompt_token_ids=p) for p in _write_mxfp4_grid_checkpoint(tmp_path)
    ]
    assert AITER_EXPERTS is not None
    aiter_experts, activation, device_args = AITER_EXPERTS
    arms = {
        "TritonExperts": dict(moe_backend="triton"),
        aiter_experts: dict(
            moe_backend="aiter",
            quantization="online",
            quantization_config={"moe": {"weight": "mxfp4", "activation": activation}},
        ),
    }
    bf16_args = {k: v for k, v in ENGINE_ARGS.items() if "quantization" not in k}
    bf16_args |= device_args
    outputs = {}
    for experts, args in arms.items():
        with vllm_runner(
            str(tmp_path),
            tensor_parallel_size=tp_size,
            enable_expert_parallel=True,
            **(bf16_args | args),
        ) as llm:
            types = llm.llm.apply_model(_experts_types)
            assert all(t == {experts} for t in types), types
            outputs[experts] = _prompt_logprobs(
                llm.llm.generate(prompts, SAMPLING_PARAMS)
            )
    # MXFP8 activations alone move the BF16 Triton arm by a mean of 0.08-0.09.
    mean_gap = MEAN_GAP if activation is None else 0.15
    _assert_close(outputs["TritonExperts"], outputs[aiter_experts], mean_gap=mean_gap)


_calls = {"attention": 0, "moe": 0, "pull": 0}


def _count_calls(model) -> None:
    """Counts this worker's `sp_reduce_scatter_fp32` calls in Ergo's attention and
    in its MoE, and its Ulysses peer-pull exchanges to tokens, from here on."""
    from vllm.models.ergo.amd import attention, moe

    for name, module in (("attention", attention), ("moe", moe)):
        _calls[name] = 0
        reduce_scatter = module.sp_reduce_scatter_fp32

        def counted(x: torch.Tensor, name=name, reduce_scatter=reduce_scatter):
            _calls[name] += 1
            return reduce_scatter(x)

        module.sp_reduce_scatter_fp32 = counted
    _calls["pull"] = 0
    exchange = model.model.layers[0].attention.ulysses_exchange
    if exchange is not None:
        pull_tokens = exchange.pull_tokens

        def pulled(num_tokens: int, rows: int) -> torch.Tensor:
            _calls["pull"] += 1
            return pull_tokens(num_tokens, rows)

        exchange.pull_tokens = pulled


def _num_calls(model) -> dict[str, int]:
    return dict(_calls)


def _ulysses_weights_built(model) -> bool:
    from vllm.models.ergo.amd.attention import ErgoAttention

    return all(
        m.ulysses_weights is not None
        for m in model.modules()
        if isinstance(m, ErgoAttention)
    )


def _set_ulysses_min_tokens(model, min_tokens: int) -> None:
    from vllm.models.ergo.amd.attention import ErgoAttention

    for m in model.modules():
        if isinstance(m, ErgoAttention):
            m.ulysses_min_tokens = min_tokens


def _reload_refills_ulysses_weights(worker) -> bool:
    """Reload one layer's O weight, doubled, in kernel format; whether the
    Ulysses O weight holds it."""
    from vllm.distributed import get_tensor_model_parallel_rank

    model = worker.model_runner.get_model()
    attn = model.model.layers[0].attention
    (name,) = [n for n, p in model.named_parameters() if p is attn.wo.weight]
    worker.reload_weights([(name, 2 * attn.wo.weight)], is_checkpoint_format=False)
    tp_size = attn.ulysses_weights[1].shape[1] // attn.wo.weight.shape[1]
    shard = attn.ulysses_weights[1].chunk(tp_size, dim=1)
    return torch.equal(shard[get_tensor_model_parallel_rank()], attn.wo.weight)


@_spawned_multi_gpu_test(num_gpus=2)
def test_sequence_parallel_matches_all_reduce(vllm_runner, tmp_path: Path, monkeypatch):
    """TP2 + EP scores prompts the same with every forward token-sharded
    (reduce-scatter / all-gather), with and without Ulysses attention, as with
    the all-reduced residual stream, including a five-token prompt run alone,
    which leaves rank 1 a padding row. The sharded decode steps, with and
    without Ulysses attention, decode the same captured in CUDA graphs as run
    eagerly (with Ulysses prefill above the captured sizes), a weight reload
    refills the Ulysses weights, and steps below `ULYSSES_MIN_TOKENS` keep the
    all-gather and reduce-scatter. Ulysses attention exchanges through the
    symmetric-memory peer pull."""
    # `apply_model` sends a function to the workers.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "NONE")
    prompts = [
        TokensPrompt(prompt_token_ids=p) for p in _write_mxfp4_grid_checkpoint(tmp_path)
    ]
    (odd,) = [p for p in prompts if len(p["prompt_token_ids"]) == 5]
    first_token = SamplingParams(
        max_tokens=1, temperature=0.0, logprobs=0, detokenize=False
    )
    greedy = SamplingParams(max_tokens=4, temperature=0.0, logprobs=0, detokenize=False)
    assert AITER_EXPERTS is not None
    _, activation, device_args = AITER_EXPERTS
    args = {k: v for k, v in ENGINE_ARGS.items() if "quantization" not in k} | dict(
        moe_backend="aiter",
        quantization="online",
        quantization_config={"moe": {"weight": "mxfp4", "activation": activation}},
        **device_args,
    )
    graphs = dict(compilation_config={"cudagraph_capture_sizes": [len(prompts)]})
    outputs, first, decoded = {}, {}, {}
    arms = {
        "all_reduce": (0, True, "off", False),
        "sharded": (1, True, "off", False),
        "ulysses": (1, True, "full", False),
        "ulysses_below_min": (1, True, "full", True),
        "graphs": (1, False, "off", False),
        "ulysses_graphs": (1, False, "full", False),
    }
    for arm, (min_tokens, eager, ulysses, below_min) in arms.items():
        monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", str(min_tokens))
        with vllm_runner(
            str(tmp_path),
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            # Eager forwards run in Python, so the counts below see them.
            enforce_eager=eager,
            additional_config={"ulysses_prefill": ulysses},
            **args,
            **({} if eager else graphs),
        ) as llm:
            built = llm.llm.apply_model(_ulysses_weights_built)
            assert built == [ulysses == "full"] * 2, built
            if min_tokens and not below_min:
                # Prefill runs Ulysses; decode steps, captured or not, stay below.
                set_min = partial(_set_ulysses_min_tokens, min_tokens=len(prompts) + 1)
                llm.llm.apply_model(set_min)
                decoded[ulysses, eager] = _greedy(llm.llm.generate(prompts, greedy))
            if not eager:
                continue
            if not below_min:
                llm.llm.apply_model(partial(_set_ulysses_min_tokens, min_tokens=0))
            llm.llm.apply_model(_count_calls)
            outputs[arm] = _prompt_logprobs(llm.llm.generate(prompts, SAMPLING_PARAMS))
            (out,) = llm.llm.generate([odd], first_token)[0].outputs
            first[arm] = (out.token_ids[0], out.logprobs[0][out.token_ids[0]])
            calls = llm.llm.apply_model(_num_calls)
            assert len(calls) == 2, calls
            attention_sharded = min_tokens > 0 and (ulysses == "off" or below_min)
            for n in calls:
                assert (n["moe"] > 0) is (min_tokens > 0), calls
                assert (n["attention"] > 0) is attention_sharded, calls
            if ulysses == "full" and not below_min:
                assert all(n["pull"] > 0 for n in calls), calls
                refilled = llm.llm.collective_rpc(_reload_refills_ulysses_weights)
                assert refilled == [True] * 2, refilled
    ref_token, ref = first["all_reduce"]
    for arm in ("sharded", "ulysses", "ulysses_below_min"):
        _assert_close(outputs["all_reduce"], outputs[arm])
        assert first[arm][0] == ref_token, first
        _assert_close(
            torch.tensor([ref.logprob]), torch.tensor([first[arm][1].logprob])
        )
    for ulysses in ("off", "full"):
        (eager_ids, eager_lps), (graph_ids, graph_lps) = (
            decoded[ulysses, eager] for eager in (True, False)
        )
        assert eager_ids == graph_ids, decoded
        _assert_close(eager_lps, graph_lps)


def _greedy(request_outputs) -> tuple[list[list[int]], torch.Tensor]:
    """The generated tokens of every prompt and their logprobs."""
    outs = [o.outputs[0] for o in request_outputs]
    logprobs = [lp[t].logprob for o in outs for lp, t in zip(o.logprobs, o.token_ids)]
    return [list(o.token_ids) for o in outs], torch.tensor(logprobs)


@ray.remote(num_gpus=1, max_calls=1)
def _sp_reduce_scatter_fp32_rank(monkeypatch, tp_size, pp_size, rank, port) -> None:
    from tests.utils import cuda_communicator, init_test_distributed_environment
    from vllm.distributed import ensure_model_parallel_initialized, get_tp_group
    from vllm.models.ergo.amd.ops import sequence_parallel

    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.delenv("HIP_VISIBLE_DEVICES", raising=False)
        device = torch.device("cuda", rank)
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        comm = cuda_communicator(get_tp_group())
        aiter = os.environ["VLLM_ROCM_USE_AITER"] == "1"
        assert comm.use_aiter_tp_all_gather == aiter
        reduced: list[tuple[str, torch.dtype]] = []

        def spy(path, reduce_scatter):
            def wrapped(inp, *args, **kwargs):
                reduced.append((path, inp.dtype))
                return reduce_scatter(inp, *args, **kwargs)

            return wrapped

        m.setattr(
            sequence_parallel,
            "sp_reduce_scatter",
            spy("rccl", sequence_parallel.sp_reduce_scatter),
        )
        if aiter:
            assert comm.aiter_ar_comm is not None
            aiter_comm = comm.aiter_ar_comm
            rs = spy("aiter", aiter_comm.custom_reduce_scatter)
            m.setattr(aiter_comm, "custom_reduce_scatter", rs)

        rows = 64 * tp_size
        partials = [
            1 + torch.rand(rows, 256, generator=torch.Generator().manual_seed(r))
            for r in range(tp_size)
        ]
        partials = [p.bfloat16() for p in partials]
        # Sums of up to 8 values in [1, 2) are exact in FP32, so FP32
        # accumulation rounds once, to the BF16 nearest the exact sum.
        expected = torch.stack(partials).double().sum(0).bfloat16()
        expected = expected.chunk(tp_size)[rank].to(device)
        out = sequence_parallel.sp_reduce_scatter_fp32(partials[rank].to(device))
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        # One reduce-scatter: AITER's of the BF16 partials, or RCCL's of FP32 copies.
        path = ("aiter", torch.bfloat16) if aiter else ("rccl", torch.float32)
        assert reduced == [path], reduced


@pytest.mark.parametrize("aiter", [False, True], ids=["fp32_copies", "aiter"])
@pytest.mark.parametrize(
    "tp_size", [pytest.param(n, marks=multi_gpu_marks(num_gpus=n)) for n in (2, 4, 8)]
)
def test_sp_reduce_scatter_fp32_rounds_once(monkeypatch, tp_size: int, aiter: bool):
    """The sequence-parallel reduce-scatter sums the BF16 partials in FP32 and
    rounds once, on AITER's reduce-scatter and on FP32 copies elsewhere. From 4
    ranks up, rounding the running sum to BF16 at every hop misses on a large
    share of these elements."""
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", str(int(aiter)))
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_CUSTOM_AR", "1")
    multi_process_parallel(monkeypatch, tp_size, 1, _sp_reduce_scatter_fp32_rank)


class _SkewedBarrier:
    """A symmetric-memory handle whose barrier, when `late`, delays this rank's
    next pull on the GPU."""

    def __init__(self, handle) -> None:
        self.handle, self.late = handle, False

    def barrier(self) -> None:
        self.handle.barrier()
        if self.late:
            torch.cuda._sleep(1_000_000)


@ray.remote(num_gpus=1, max_calls=1)
def _ulysses_peer_pull_rank(monkeypatch, tp_size, pp_size, rank, port) -> None:
    from tests.utils import init_test_distributed_environment
    from vllm.distributed import ensure_model_parallel_initialized
    from vllm.models.ergo.amd import attention
    from vllm.models.ergo.amd.ops.ulysses_exchange import UlyssesExchange
    from vllm.utils.math_utils import cdiv

    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.delenv("HIP_VISIBLE_DEVICES", raising=False)
        device = torch.device("cuda", rank)
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        g = torch.Generator(device).manual_seed(rank)
        max_tokens = 128 * tp_size
        # Larger steps before smaller ones leave stale rows past the step's
        # tokens in the buffer; most sizes pad the last rank.
        sizes = (max_tokens, max_tokens - 3, 5, 16 * tp_size + 1, 1, 37)
        sizes += (16 * tp_size, max_tokens - tp_size)
        # Ergo's heads a rank.
        ones = torch.ones(128, device=device)
        exchange = UlyssesExchange.build(
            max_tokens, 64 // tp_size, 8 // tp_size, ones, None, torch.bfloat16
        )
        assert exchange is not None
        barrier = _SkewedBarrier(exchange.handle)
        m.setattr(exchange, "handle", barrier)
        exchanged = []
        for layer, num_tokens in enumerate(sizes):
            rows = cdiv(num_tokens, tp_size)
            if layer % tp_size == rank:
                # This layer's inputs arrive late on one rank.
                torch.cuda._sleep(1_000_000)
            # Another rank reads late, after its barriers.
            barrier.late = (layer + 1) % tp_size == rank
            x = torch.randn(
                rows, tp_size * exchange.qkv_cols, generator=g, device=device
            ).bfloat16()
            exchange.q_buffer[:rows].copy_(x)
            heads = exchange.pull_heads(rows)
            attn_out = torch.randn(
                num_tokens, exchange.o_cols, generator=g, device=device
            ).bfloat16()
            exchange.o_buffer[:num_tokens].copy_(attn_out)
            tokens = exchange.pull_tokens(num_tokens, rows)
            exchanged.append((x, heads, attn_out, tokens))
        for x, heads, attn_out, tokens in exchanged:
            rows = x.shape[0]
            torch.testing.assert_close(heads, attention._to_heads(x), atol=0, rtol=0)
            torch.testing.assert_close(
                tokens, attention._to_tokens(attn_out, rows), atol=0, rtol=0
            )


@pytest.mark.parametrize(
    "tp_size", [pytest.param(n, marks=multi_gpu_marks(num_gpus=n)) for n in (2, 4, 8)]
)
@pytest.mark.timeout(600)
def test_ulysses_peer_pull_matches_rccl(monkeypatch, tp_size: int):
    """The Ulysses exchanges' symmetric-memory peer pull returns RCCL's outputs
    bit for bit, padding rows included, over alternating QKV and O exchanges
    with stale rows in its buffer and rank skew (GPU sleeps inject the skew)
    both before the inputs are staged and between a barrier and the pull it
    releases."""
    multi_process_parallel(monkeypatch, tp_size, 1, _ulysses_peer_pull_rank)


def _qk_norm_rope(qkv, heads, kv_heads, q_weight, k_weight, eps, positions, cos_sin):
    """Ergo's QK norm and RoPE of `[n, q | k | v]` in float64, without V."""
    n, dim = qkv.shape[0], q_weight.shape[0]
    qk = qkv[:, : (heads + kv_heads) * dim].double().view(n, heads + kv_heads, dim)
    weight = torch.stack([q_weight] * heads + [k_weight] * kv_heads).double()
    qk = qk / (qk.square().mean(-1, keepdim=True) + eps).sqrt() * weight
    if cos_sin is not None:
        cos, sin = cos_sin[positions].double()[:, None].chunk(2, -1)
        even, odd = qk[..., 0::2], qk[..., 1::2]
        qk = torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1)
    return qk.reshape(n, -1)


@ray.remote(num_gpus=1, max_calls=1)
def _ulysses_normed_pull_rank(monkeypatch, tp_size, pp_size, rank, port) -> None:
    from tests.utils import init_test_distributed_environment
    from vllm.distributed import ensure_model_parallel_initialized
    from vllm.models.ergo.amd.ops.ulysses_exchange import UlyssesExchange
    from vllm.utils.math_utils import cdiv

    # Ergo's heads a rank.
    heads, kv_heads, dim = 64 // tp_size, 8 // tp_size, 128
    cols = (heads + 2 * kv_heads) * dim
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.delenv("HIP_VISIBLE_DEVICES", raising=False)
        device = torch.device("cuda", rank)
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        max_tokens = 256 * tp_size
        # The same draws on every rank.
        g = torch.Generator(device).manual_seed(0)
        randn = partial(torch.randn, generator=g, device=device)
        angles = torch.arange(5000, device=device)[:, None] / 1e4 ** (
            torch.arange(0, dim, 2, device=device) / dim
        )
        rope = torch.cat([angles.cos(), angles.sin()], 1)
        exchange = UlyssesExchange.build(
            max_tokens, heads, kv_heads, rope.new_ones(dim), rope, torch.bfloat16
        )
        assert exchange is not None
        barrier = _SkewedBarrier(exchange.handle)
        m.setattr(exchange, "handle", barrier)
        steps = []
        cases = [
            (num_tokens, local)
            for num_tokens in (max_tokens, max_tokens - 3, 5 * tp_size + 1)
            for local in (True, False)
        ]
        for layer, (num_tokens, local) in enumerate(cases):
            rows = cdiv(num_tokens, tp_size)
            x = (randn(rows * tp_size, tp_size * cols) * 3).bfloat16()
            positions = torch.randint(
                0, 5000, (num_tokens,), generator=g, device=device
            )
            weights = (randn(dim).abs() + 0.5, randn(dim).abs() + 0.5)
            args = (*weights, 1e-12, positions, rope if local else None)
            # `[blocks, 1 head, 32 rows, K | V]`, and a slot or none (-1) a row.
            stored = local and kv_heads == 1
            cache = torch.full((max_tokens // 16, 1, 32, 2 * dim), 7.0, device=device)
            cache = cache.bfloat16()
            k_cache, v_cache = cache.transpose(1, 2).split(dim, -1)
            slots = torch.randperm(2 * max_tokens, generator=g, device=device)
            slots = slots[:num_tokens]
            slots[::7] = -1
            views = (k_cache, v_cache, slots, 32, *k_cache.stride()[:2])
            if layer % tp_size == rank:
                # This layer's inputs arrive late on one rank.
                torch.cuda._sleep(1_000_000)
            # Another rank reads late, after its barriers.
            barrier.late = (layer + 1) % tp_size == rank
            exchange.q_buffer[:rows].copy_(x[rank * rows : (rank + 1) * rows])
            q, k, v = exchange.pull_heads_normed(rows, *args, views if stored else None)
            # The regions' barriers pair up, as in a layer.
            exchange.pull_tokens(num_tokens, rows)
            mine = x[:num_tokens, rank * cols : (rank + 1) * cols]
            steps.append((args, mine, q, k, v, cache, slots, stored))
        for args, mine, q, k, v, cache, slots, stored in steps:
            # One BF16 rounding of an FP32 result.
            torch.testing.assert_close(
                torch.cat([q, k], 1).double(),
                _qk_norm_rope(mine, heads, kv_heads, *args),
                rtol=2**-8,
                atol=1e-5,
            )
            torch.testing.assert_close(v, mine[:, -kv_heads * dim :], rtol=0, atol=0)
            expected = torch.full_like(cache, 7.0).view(-1, 2 * dim)
            if stored:
                held = slots >= 0
                expected[slots[held]] = torch.cat([k, v], 1)[held]
            torch.testing.assert_close(
                cache.reshape(-1, 2 * dim), expected, rtol=0, atol=0
            )


@pytest.mark.parametrize(
    "tp_size", [pytest.param(n, marks=multi_gpu_marks(num_gpus=n)) for n in (2, 4, 8)]
)
@pytest.mark.timeout(600)
def test_ulysses_normed_pull_matches_float64(monkeypatch, tp_size: int):
    """The QKV pull with QK norm and RoPE in its launch matches the exchange,
    norm and rotation in float64 up to one BF16 rounding, and stores the K and V
    it returns in the KV cache rows of their slots alone; with and without RoPE
    and the store, with padding rows and with rank skew."""
    multi_process_parallel(monkeypatch, tp_size, 1, _ulysses_normed_pull_rank)


# One layer whose context K/V columns a rank at TP2 (K and V of one 128-wide head)
# are as many as the tiny target's QKV columns.
_DRAFT_CONFIG: dict[str, Any] = {
    "architectures": ["DSparkDraftModel"],
    "model_type": "qwen3",
    "hidden_size": CONFIG["hidden_size"],
    "intermediate_size": 512,
    "num_hidden_layers": 1,
    "layer_types": ["sliding_attention"],
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "hidden_act": "silu",
    "sliding_window": 32768,
    "use_sliding_window": True,
    "max_window_layers": 1,
    "max_position_embeddings": 32768,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "vocab_size": CONFIG["vocab_size"],
    "draft_vocab_size": CONFIG["vocab_size"],
    "tie_word_embeddings": False,
    "dtype": "bfloat16",
    "block_size": 3,
    "markov_rank": 16,
    "markov_head_type": "vanilla",
    "num_target_layers": CONFIG["num_hidden_layers"],
    "dflash_config": {
        "projector_type": "dspark",
        "mask_token_id": 4,
        "target_layer_ids": [0, 2],
    },
}


def _write_draft_checkpoint(path: Path) -> None:
    hidden, inner = _DRAFT_CONFIG["hidden_size"], _DRAFT_CONFIG["intermediate_size"]
    vocab, rank = _DRAFT_CONFIG["vocab_size"], _DRAFT_CONFIG["markov_rank"]
    shapes = {
        "fc.weight": (hidden, 2 * hidden),
        "hidden_norm.weight": (hidden,),
        "norm.weight": (hidden,),
        "markov_head.markov_w1.weight": (vocab, rank),
        "markov_head.markov_w2.weight": (vocab, rank),
        "layers.0.input_layernorm.weight": (hidden,),
        "layers.0.post_attention_layernorm.weight": (hidden,),
        "layers.0.self_attn.q_norm.weight": (128,),
        "layers.0.self_attn.k_norm.weight": (128,),
        "layers.0.mlp.down_proj.weight": (hidden, inner),
        "layers.0.mlp.gate_proj.weight": (inner, hidden),
        "layers.0.mlp.up_proj.weight": (inner, hidden),
    }
    for proj in "qkvo":
        shapes[f"layers.0.self_attn.{proj}_proj.weight"] = (256, hidden)
    g = torch.Generator().manual_seed(2)
    state = {
        name: (torch.randn(shape, generator=g) * shape[-1] ** -0.5).bfloat16()
        if len(shape) == 2
        else (1 + 0.1 * torch.randn(shape, generator=g)).bfloat16()
        for name, shape in shapes.items()
    }
    path.mkdir()
    (path / "config.json").write_text(json.dumps(_DRAFT_CONFIG))
    save_file(state, str(path / "model.safetensors"))


_context_stores = 0
_sampled_errors: list[torch.Tensor] = []  # [2, rows] a step


def _watch_sharded_steps(worker) -> None:
    """Counts the steps whose draft context K/V come from the token shards. Where
    the last layer runs on the sampled rows, records how far each row's experts'
    input and output are from the whole layer's on the same inputs, which the step
    then goes on with."""
    from vllm.models.ergo.amd.akr_spec import ShardedContext
    from vllm.models.ergo.amd.model import ErgoDecoderLayer
    from vllm.models.ergo.amd.ops.sequence_parallel import sp_select_rows

    store, forward = ShardedContext.store, ErgoDecoderLayer.forward_sampled
    plan = worker.model_runner.model.model.plan

    def counted_store(self, *args) -> None:
        global _context_stores
        _context_stores += 1
        store(self, *args)

    def compared_forward(self, positions, residual, attention_input, next_norm, rows):
        ffn_inputs = []
        hook = self.feed_forward.register_forward_pre_hook(
            lambda _, args: ffn_inputs.append(args[0].clone())
        )
        # First, so that it reads the K/V it stored itself.
        out = forward(self, positions, residual, attention_input, next_norm, rows)[1]
        step = plan.for_step(positions.shape[0])
        whole = self(positions, residual, attention_input, next_norm, step=step)
        hook.remove()
        residual, expected = (sp_select_rows(x, rows.rows) for x in whole)
        expected_input = sp_select_rows(ffn_inputs[1], rows.rows)
        errors = [
            (x.float() - y.float()).norm(dim=-1) / y.float().norm(dim=-1)
            for x, y in ((ffn_inputs[0], expected_input), (out, expected))
        ]
        _sampled_errors.append(torch.stack(errors))
        return residual, expected

    ShardedContext.store = counted_store
    ErgoDecoderLayer.forward_sampled = compared_forward


def _reload_refills_context_weights(worker) -> bool:
    """Double the draft's context weights and finish as a weight update does;
    whether the full copies hold the doubled weights of every rank."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

    draft = worker.model_runner.get_draft_model()
    context = draft.sharded_context
    before = [context.fc.clone(), context.kv.clone()]
    for linear in (draft.model.fc, draft.model.layers[0].self_attn.qkv_proj):
        linear.weight.data.mul_(2)
    with set_current_vllm_config(worker.vllm_config):
        finalize_model_weights(draft)
    held = [context.fc, context.kv]
    return all(torch.equal(new, 2 * old) for new, old in zip(held, before))


def _save_draft_kv(worker, path: str) -> tuple[int, list[list[list[float]]]]:
    """Saves this rank's draft KV cache; what `_watch_sharded_steps` recorded."""
    from vllm.distributed import get_tensor_model_parallel_rank

    (layer,) = worker.model_runner.get_draft_model().model.layers
    kv_cache = layer.self_attn.attn.kv_cache.float().cpu()
    torch.save(kv_cache, f"{path}.{get_tensor_model_parallel_rank()}")
    return _context_stores, [e.tolist() for e in _sampled_errors]


@gfx950_only
@_spawned_multi_gpu_test(num_gpus=2)
def test_draft_context_from_token_shards_matches_gather(
    vllm_runner, tmp_path: Path, monkeypatch
):
    """With `ergo_draft_context_full_weights` the draft's KV cache, the decoded
    tokens and the prompt logprobs are those of all-gathered aux states: over a
    chunk alone, chunks beside decoding requests, padding rows, and a request
    with prompt logprobs beside others. A weight reload refills its weights. The
    last layer, whose cache is FP8 as Ergo is served, runs on the sampled rows
    alone, except beside a prompt shorter than a verify step's rows, and gives
    them the whole layer's output."""
    pytest.importorskip("amd_kernels")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    # An engine in this process holds all prompts before its first step, so both
    # arms group them into the same steps and give them the same cache blocks.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "NONE")
    # Steps past the captured sizes shard and run Ulysses attention.
    graph_tokens = 16
    monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", str(graph_tokens + 1))
    prompts = [
        TokensPrompt(prompt_token_ids=p) for p in _write_mxfp4_grid_checkpoint(tmp_path)
    ]
    _write_draft_checkpoint(tmp_path / "draft")
    greedy = SamplingParams(max_tokens=4, temperature=0.0, logprobs=5, detokenize=False)
    args = {k: v for k, v in ENGINE_ARGS.items() if "quantization" not in k}
    decoded, logprobs, watched = {}, {}, {}
    for full_weights in (False, True):
        with vllm_runner(
            str(tmp_path),
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            moe_backend="aiter",
            quantization="online",
            quantization_config={"moe": {"weight": "mxfp4", "activation": None}},
            additional_config={"ulysses_prefill": "full"},
            kernel_config={
                "amd_kernels": {"ergo_draft_context_full_weights": full_weights}
            },
            speculative_config={
                "method": "dspark",
                "model": str(tmp_path / "draft"),
                "num_speculative_tokens": 3,
            },
            kv_cache_dtype="fp8",
            kv_cache_dtype_skip_layers=["sliding_window"],
            compilation_config={"cudagraph_capture_sizes": [4, 8, graph_tokens]},
            max_num_seqs=4,
            enable_chunked_prefill=True,
            max_num_batched_tokens=64,
            kv_cache_memory_bytes=64 * 2**20,
            **args,
        ) as llm:
            llm.llm.apply_model(
                partial(_set_ulysses_min_tokens, min_tokens=graph_tokens + 1)
            )
            llm.llm.collective_rpc(_watch_sharded_steps)
            # Alone, the longest prompt takes two chunks; together, its second
            # chunk runs beside the other requests' decode steps.
            outs = llm.llm.generate(prompts[-1:], greedy)
            outs += llm.llm.generate(prompts, greedy)
            save = partial(_save_draft_kv, path=str(tmp_path / f"kv_{full_weights}"))
            watched[full_weights] = llm.llm.collective_rpc(save)
            mixed = [greedy, greedy, SAMPLING_PARAMS, greedy]
            scored = llm.llm.generate(prompts, mixed)
            logprobs[full_weights] = _prompt_logprobs(scored[2:3])
            decoded[full_weights] = [
                (list(o.outputs[0].token_ids), o.outputs[0].text, o.outputs[0].logprobs)
                for o in outs + scored[:2] + scored[3:]
            ]
            if full_weights:
                assert all(llm.llm.collective_rpc(_reload_refills_context_weights))
    # The first chunk alone, then both steps of the prompts run together.
    assert watched[False] == [(0, [])] * 2, watched
    for stores, sampled_errors in watched[True]:
        # A step that prefills the 1-token prompt runs the last layer whole.
        assert stores >= 3 and len(sampled_errors) >= stores - 1, watched
        ffn_input, output = torch.cat([torch.tensor(e) for e in sampled_errors], 1)
        # The two run different attention and experts kernels, whose rounding may
        # turn a near-tied expert and with it that row's output.
        assert ffn_input.max() < 0.03, sampled_errors
        assert (output < 0.03).sum() >= 0.75 * len(output), sampled_errors
    check_logprobs_close(
        outputs_0_lst=decoded[False],
        outputs_1_lst=decoded[True],
        name_0="gathered",
        name_1="shards",
    )
    _assert_close(logprobs[False], logprobs[True])
    for rank in range(2):
        gathered, shards = (
            torch.load(tmp_path / f"kv_{full_weights}.{rank}")
            for full_weights in (False, True)
        )
        assert gathered.norm() > 0
        assert (shards - gathered).norm() < 0.02 * gathered.norm()


@gfx950_only
@pytest.mark.parametrize("num_rows", [64, 333])
@override_parallel_groups(SingleRankGroup())
def test_replicated_shared_expert_mxfp8_matches_bf16(
    default_vllm_config, monkeypatch, tmp_path: Path, num_rows: int
):
    """The replicated prefill shared expert (`moe_fused_ep`) on Ergo's
    shared-expert shape: its MXFP8 copy (weights and activations) stays close
    to an FP32 reference, and the BF16 copy closer; online-MXFP8 linears' copy,
    gathered from their MXFP8 weights, equals the MXFP8 copy quantized from the
    same BF16 weights."""
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_LINEAR", "1")
    from vllm._aiter_ops import rocm_aiter_ops

    rocm_aiter_ops.refresh_env_variables()
    import json

    import vllm.model_executor.layers.utils  # noqa: F401  (registers the GEMM op)
    from tests.models.ergo.amd import mono_reference as M
    from vllm.config import ModelConfig
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.models.ergo.amd.ops.moe import ReplicatedSharedExpert
    from vllm.utils.torch_utils import set_default_torch_dtype

    # Online quantization reads the model dtype.
    (tmp_path / "config.json").write_text(json.dumps(M.CONFIG))
    default_vllm_config.model_config = ModelConfig(
        str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True
    )
    hidden, inter = 8192, 8192
    g = torch.Generator(device="cuda").manual_seed(0)

    def weight(out_features, in_features):
        w = torch.randn(out_features, in_features, generator=g, device="cuda")
        return (w * in_features**-0.5).bfloat16()

    w_up, w_down = weight(inter, hidden), weight(hidden, inter)

    def shared_linears(quant_config):
        linears = []
        for cls, k, n, w in (
            (ColumnParallelLinear, hidden, inter, w_up),
            (RowParallelLinear, inter, hidden, w_down),
        ):
            # A BF16 default dtype, as in a BF16 model, also lets the online
            # linears pick the kernels that keep their weights shuffled.
            with set_default_torch_dtype(torch.bfloat16):
                linear = cls(k, n, bias=False, quant_config=quant_config)
            # Online quantization creates the weight on the meta device.
            if linear.weight.is_meta:
                linear = linear.to_empty(device="cuda")
            linear = linear.cuda()
            linear.weight.data.copy_(w)
            linear.quant_method.process_weights_after_loading(linear)
            linears.append(linear)
        return linears

    def act(t: torch.Tensor) -> torch.Tensor:
        return torch.square(torch.relu(t))

    x = torch.randn(num_rows, hidden, generator=g, device="cuda").bfloat16()
    ref = act(x.float() @ w_up.float().t()) @ w_down.float().t()

    def rel_err(out: torch.Tensor) -> float:
        return ((out.float() - ref).norm() / ref.norm()).item()

    bf16_linears = shared_linears(None)
    mx = ReplicatedSharedExpert.prepare(*bf16_linears, act, prefer_mxfp8=True)
    bf = ReplicatedSharedExpert.prepare(*bf16_linears, act, prefer_mxfp8=False)
    online = ReplicatedSharedExpert.prepare(
        *shared_linears(
            OnlineQuantizationConfig(QuantizationConfigArgs(linear="mxfp8"))
        ),
        act,
        prefer_mxfp8=False,
    )
    assert mx is not None and bf is not None and online is not None
    mx_out = mx(x, act)
    torch.testing.assert_close(online(x, act), mx_out, atol=0, rtol=0)
    mx_err, bf_err = rel_err(mx_out), rel_err(bf(x, act))
    print(f"shared expert relative error: MXFP8 {mx_err:.4f}, BF16 {bf_err:.4f}")
    # Random weights: MXFP8 measures ~5.8% on gfx950, BF16 ~0.5%; a broken
    # quantize or shuffle path is near 100%.
    assert bf_err < 0.01, bf_err
    assert mx_err < 0.08, mx_err


_FUSED_EP_LOAD_FORMAT = "ergo_fused_ep_random"


def _register_fused_ep_loader() -> None:
    """Dummy loading with every weight in the checkpoint's ranges
    (`mono_reference._fill`) before post-load processing, as
    `test_mono_model` does. Registered when a worker imports this module."""
    from tests.models.ergo.amd import mono_reference as M
    from vllm.model_executor.model_loader import register_model_loader
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

    @register_model_loader(_FUSED_EP_LOAD_FORMAT)
    class _RandomWeightLoader(DummyModelLoader):
        def load_weights(self, model, model_config) -> None:
            from vllm.distributed import get_tensor_model_parallel_rank

            super().load_weights(model, model_config)
            rank = get_tensor_model_parallel_rank()
            for name, p in model.named_parameters():
                M._fill(name, p.data, rank)


_register_fused_ep_loader()


class FusedEpProbe:
    """Worker extension: whether every MoE layer has the fused-EP route, and
    how many fused-EP launches this rank ran, and on how many rows with no
    route, since the last check."""

    _calls: int = 0
    _unrouted: torch.Tensor | int = 0
    _counted: bool = False

    def fused_ep_layers(self) -> bool:
        from vllm.models.ergo.amd.moe import ErgoMoE
        from vllm.models.ergo.amd.ops.moe import AkrFusedEp

        model = self.model_runner.model  # ty: ignore[missing-attribute]
        if not FusedEpProbe._counted:
            call = AkrFusedEp.__call__

            def counted(self, x, topk_weights, topk_ids, eps):
                FusedEpProbe._calls += 1
                # kept on the device: the forward may not sync
                unrouted = (topk_ids < 0).all(1).sum()
                FusedEpProbe._unrouted = FusedEpProbe._unrouted + unrouted
                return call(self, x, topk_weights, topk_ids, eps)

            AkrFusedEp.__call__ = counted
            FusedEpProbe._counted = True
        FusedEpProbe._calls = FusedEpProbe._unrouted = 0
        layers = [m for m in model.modules() if isinstance(m, ErgoMoE)]
        return bool(layers) and all(m.akr_fused_ep is not None for m in layers)

    def fused_ep_calls(self) -> tuple[int, int]:
        return FusedEpProbe._calls, int(FusedEpProbe._unrouted)


# Ergo's released layout (MXFP4 experts, 256 experts: 32 a rank at EP8, the
# shape amd_kernels' fused EP kernel is built for), one dense and one MoE
# layer. Prompts of 613 tokens (below 1024, above any decode step), 1029 (129 rows
# a rank, not a multiple of 8) and 8201 (1026 rows a rank: past MAX_TOKENS =
# 1024, so chunked).
_FUSED_EP_PROMPT_LENS = (613, 1029, 8201)


@gfx950_only
@pytest.mark.parametrize(
    "quantization_config",
    [
        None,
        {"targets": {"*shared_up_proj": "mxfp8", "*shared_down_proj": "mxfp8"}},
    ],
    ids=["bf16_shared", "online_mxfp8_shared"],
)
@_spawned_multi_gpu_test(num_gpus=8)
def test_fused_ep_prefill_matches_staged(
    vllm_runner, tmp_path: Path, monkeypatch, quantization_config
):
    """TP8 + EP on Ergo's MoE shape: sharded prefill with `amd_kernels` fused
    EP and the replicated shared expert (BF16, or gathered from an online-MXFP8
    shared expert) scores prompts as the staged path (all-gather, experts,
    reduce-scatter) does."""
    from tests.models.ergo.amd import mono_reference as M

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "NONE")
    monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", "1")
    config = M.CONFIG | {"num_hidden_layers": 2, "max_position_embeddings": 16384}
    (tmp_path / "config.json").write_text(json.dumps(config))
    g = torch.Generator().manual_seed(0)
    prompts = [
        TokensPrompt(
            prompt_token_ids=torch.randint(
                2, config["vocab_size"], (n,), generator=g
            ).tolist()
        )
        for n in _FUSED_EP_PROMPT_LENS
    ]
    params = SamplingParams(
        max_tokens=1, temperature=0.0, prompt_logprobs=0, detokenize=False
    )
    outputs = {}
    for fused in (False, True):
        with vllm_runner(
            str(tmp_path),
            tensor_parallel_size=8,
            enable_expert_parallel=True,
            load_format=_FUSED_EP_LOAD_FORMAT,
            worker_extension_cls=f"{__name__}.FusedEpProbe",
            skip_tokenizer_init=True,
            moe_backend="aiter",
            quantization_config=quantization_config,
            kernel_config={"amd_kernels": {"ergo_fused_ep_prefill": fused}},
            max_model_len=8320,
            max_num_batched_tokens=8320,
            max_num_seqs=8,
            enable_prefix_caching=False,
            enforce_eager=True,
            gpu_memory_utilization=0.5,
        ) as llm:
            routed = llm.llm.collective_rpc("fused_ep_layers")
            assert routed == [fused] * 8, routed
            # One prompt a step: each step's rows a rank are its own case.
            outs = [llm.llm.generate([p], params)[0] for p in prompts]
            calls = llm.llm.collective_rpc("fused_ep_calls")
            assert all((n > 0) is fused for n, _ in calls), calls
            # the shards' padding rows (to a multiple of the 8 ranks) dispatch nothing
            unrouted = sum(u for _, u in calls)
            assert unrouted == fused * sum(-n % 8 for n in _FUSED_EP_PROMPT_LENS)
            outputs[fused] = _prompt_logprobs(outs)
    _assert_close(outputs[False], outputs[True])
