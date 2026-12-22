# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's AITER MXFP4 experts, which hand each route's unnormalized GEMM2 row to
the per-expert RMSNorm hook, score prompts like its BF16 Triton experts on the
same expert weights."""

import os
from functools import partial
from pathlib import Path

import pytest
import ray
import torch
from safetensors.torch import load_file, save_file

from tests.models.ergo.test_mega_moe import (
    ENGINE_ARGS,
    MEAN_GAP,
    SAMPLING_PARAMS,
    _assert_close,
    _prompt_logprobs,
    _spawned,
    _spawned_multi_gpu_test,
    _write_checkpoint,
)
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


_reduce_scatters = {"attention": 0, "moe": 0}


def _count_reduce_scatters(model) -> None:
    """Counts this worker's `sp_reduce_scatter_fp32` calls in Ergo's attention and
    in its MoE from here on."""
    from vllm.models.ergo.amd import attention, moe

    for name, module in (("attention", attention), ("moe", moe)):
        _reduce_scatters[name] = 0
        reduce_scatter = module.sp_reduce_scatter_fp32

        def counted(x: torch.Tensor, name=name, reduce_scatter=reduce_scatter):
            _reduce_scatters[name] += 1
            return reduce_scatter(x)

        module.sp_reduce_scatter_fp32 = counted


def _num_reduce_scatters(model) -> dict[str, int]:
    return dict(_reduce_scatters)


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
    all-gather and reduce-scatter."""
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
            llm.llm.apply_model(_count_reduce_scatters)
            outputs[arm] = _prompt_logprobs(llm.llm.generate(prompts, SAMPLING_PARAMS))
            (out,) = llm.llm.generate([odd], first_token)[0].outputs
            first[arm] = (out.token_ids[0], out.logprobs[0][out.token_ids[0]])
            calls = llm.llm.apply_model(_num_reduce_scatters)
            assert len(calls) == 2, calls
            attention_sharded = min_tokens > 0 and (ulysses == "off" or below_min)
            for n in calls:
                assert (n["moe"] > 0) is (min_tokens > 0), calls
                assert (n["attention"] > 0) is attention_sharded, calls
            if ulysses == "full" and not below_min:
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
# layer. Prompts of 1029 tokens (129 rows a rank, not a multiple of 8) and 8201
# (1026 rows a rank: past MAX_TOKENS = 1024, so chunked).
_FUSED_EP_PROMPT_LENS = (1029, 8201)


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
    import json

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


class EplbProbe(FusedEpProbe):
    """Worker extension: where the experts are, and whether every table that is
    indexed by an expert's label followed them, at the address captured graphs
    hold."""

    _loaded: list[dict[str, tuple[torch.Tensor, int]]] = []

    def _label_tables(self) -> list[dict[str, torch.Tensor]]:
        model = self.model_runner.model  # ty: ignore[missing-attribute]
        return [
            {
                "router": m.gate.weight.data,
                "bias": m.router_bias.data,
                "norm": m.akr_fused_ep.norm_scale,
                "router copy": m.akr_experts.routing.weight,
                "own norm": m.experts.routed_experts.expert_output_norm_scale.data,
            }
            for m in model.moe_ffns
        ]

    def keep_label_tables(self) -> None:
        EplbProbe._loaded = [
            {name: (t.clone(), t.data_ptr()) for name, t in tables.items()}
            for tables in self._label_tables()
        ]

    def placement(self) -> list[list]:
        """The expert in each slot, per MoE layer, and the tables that are stale
        or were replaced."""
        from amd_kernels.moe.router_sigmoid_bias_top8_e256_h8192.host import (
            shuffle_weight,
        )

        model = self.model_runner.model  # ty: ignore[missing-attribute]
        wrong = []
        for i, (m, now, loaded) in enumerate(
            zip(model.moe_ffns, self._label_tables(), EplbProbe._loaded)
        ):
            experts = model.slot_experts[i].to(now["router"].device)
            own = experts[m.akr_experts.offset :][: len(now["own norm"])]
            expected = {
                name: loaded[name][0][experts] for name in ("router", "bias", "norm")
            }
            expected["router copy"] = shuffle_weight(expected["router"])
            expected["own norm"] = loaded["norm"][0][own]
            for name, table in now.items():
                if not torch.equal(table, expected[name]):
                    wrong.append(f"layer {i}: {name} is stale")
                if table.data_ptr() != loaded[name][1]:
                    wrong.append(f"layer {i}: {name} was replaced")
        return [[row.tolist() for row in model.slot_experts], wrong]


@gfx950_only
@_spawned_multi_gpu_test(num_gpus=8)
def test_eplb_moves_experts_under_fused_ep(vllm_runner, tmp_path: Path, monkeypatch):
    """EPLB moves experts between the GPUs, several times, while fused EP serves
    prefill: every rank has the same placement, and everything indexed by an
    expert's label followed. Prompts then score as on a server that never moved
    one, on fused EP (1029, 8201 tokens) and on the unsharded path (64), and
    decode steps on the graph captured before the moves continue alike."""
    import json

    from tests.models.ergo.amd import mono_reference as M
    from tests.models.utils import check_logprobs_close

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "NONE")
    config = M.CONFIG | {"num_hidden_layers": 3, "max_position_embeddings": 16384}
    (tmp_path / "config.json").write_text(json.dumps(config))
    g = torch.Generator().manual_seed(0)
    prompts = [
        TokensPrompt(
            prompt_token_ids=torch.randint(
                2, config["vocab_size"], (n,), generator=g
            ).tolist()
        )
        for n in (*_FUSED_EP_PROMPT_LENS, 64)
    ]
    score = SamplingParams(
        max_tokens=1, temperature=0.0, prompt_logprobs=0, detokenize=False
    )
    decode = SamplingParams(
        max_tokens=8, temperature=0.0, logprobs=20, detokenize=False, ignore_eos=True
    )
    eplb = dict(
        enable_eplb=True,
        eplb_config={
            "policy": "lpt_2d",
            "max_moved_experts_per_layer": 4,
            "window_size": 4,
            "step_interval": 4,
            "communicator": "torch_gloo",
        },
    )
    scored, decoded = {}, {}
    for balanced in (False, True):
        with vllm_runner(
            str(tmp_path),
            tensor_parallel_size=8,
            enable_expert_parallel=True,
            load_format=_FUSED_EP_LOAD_FORMAT,
            worker_extension_cls=f"{__name__}.EplbProbe",
            skip_tokenizer_init=True,
            moe_backend="aiter",
            kernel_config={"amd_kernels": {"ergo_fused_ep_prefill": True}},
            compilation_config={"cudagraph_capture_sizes": [1]},
            max_model_len=8320,
            max_num_batched_tokens=8320,
            enable_prefix_caching=False,
            gpu_memory_utilization=0.5,
            **(eplb if balanced else {}),
        ) as llm:
            assert llm.llm.collective_rpc("fused_ep_layers") == [True] * 8
            if balanced:
                llm.llm.collective_rpc("keep_label_tables")
                home = list(range(config["num_experts"]))
                seen = [[home] for _ in range(config["num_hidden_layers"] - 1)]
                for _ in range(200):
                    llm.llm.generate([prompts[0]], score, use_tqdm=False)
                    ranks = llm.llm.collective_rpc("placement")
                    assert ranks == [[ranks[0][0], []]] * 8, [r[1] for r in ranks]
                    for past, row in zip(seen, ranks[0][0], strict=True):
                        if row != past[-1]:
                            past.append(row)
                    if min(map(len, seen)) > 2:
                        break
                assert min(map(len, seen)) > 2, "a layer did not move twice"
                assert all(sorted(past[-1]) == home for past in seen)
            scored[balanced] = [
                _prompt_logprobs(llm.llm.generate([p], score)) for p in prompts
            ]
            calls = llm.llm.collective_rpc("fused_ep_calls")
            assert all(n > 0 for n, _ in calls), calls
            outs = [llm.llm.generate([p], decode)[0].outputs[0] for p in prompts]
            decoded[balanced] = [(list(o.token_ids), "", o.logprobs) for o in outs]
    # The unsharded path scores the short prompt a little differently in every
    # pass, also without EPLB; fused EP repeats its results.
    for mean_gap, off, on in zip((0.01, 0.01, 0.2), scored[False], scored[True]):
        _assert_close(off, on, mean_gap=mean_gap)
    check_logprobs_close(
        outputs_0_lst=decoded[False],
        outputs_1_lst=decoded[True],
        name_0="fixed",
        name_1="moved",
    )
