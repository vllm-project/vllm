# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's AITER MXFP4 experts, which hand each route's unnormalized GEMM2 row to
the per-expert RMSNorm hook, score prompts like its BF16 Triton experts on the
same expert weights."""

import gc
import inspect
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.models.ergo.test_mega_moe import (
    ENGINE_ARGS,
    SAMPLING_PARAMS,
    _assert_close,
    _prompt_logprobs,
    _spawned,
    _spawned_multi_gpu_test,
    _write_checkpoint,
)
from tests.utils import multi_gpu_marks
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.inputs import TokensPrompt
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Static
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


pytestmark = pytest.mark.skipif(not _on_gfx950(), reason="gfx950 ROCm only")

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
    arms = {
        "TritonExperts": dict(moe_backend="triton"),
        "ErgoAiterMxfp4Experts": dict(
            moe_backend="aiter",
            quantization="online",
            quantization_config={"moe": {"weight": "mxfp4", "activation": None}},
        ),
    }
    bf16_args = {k: v for k, v in ENGINE_ARGS.items() if "quantization" not in k}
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
    _assert_close(outputs["TritonExperts"], outputs["ErgoAiterMxfp4Experts"])


_reduce_scatters = [0]


def _count_reduce_scatters(model) -> None:
    """Counts this worker's `sp_reduce_scatter` calls in Ergo's attention and
    MoE from here on."""
    from vllm.models.ergo.amd import attention, moe

    _reduce_scatters[0] = 0
    for module in (attention, moe):
        reduce_scatter = module.sp_reduce_scatter

        def counted(x: torch.Tensor, reduce_scatter=reduce_scatter) -> torch.Tensor:
            _reduce_scatters[0] += 1
            return reduce_scatter(x)

        module.sp_reduce_scatter = counted


def _num_reduce_scatters(model) -> int:
    return _reduce_scatters[0]


@_spawned_multi_gpu_test(num_gpus=2)
def test_sequence_parallel_matches_all_reduce(vllm_runner, tmp_path: Path, monkeypatch):
    """TP2 + EP scores prompts the same with every forward token-sharded
    (reduce-scatter / all-gather) as with the all-reduced residual stream,
    including a five-token prompt run alone, which leaves rank 1 a padding
    row. The sharded decode steps decode the same captured in CUDA graphs as
    run eagerly."""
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
    args = {k: v for k, v in ENGINE_ARGS.items() if "quantization" not in k} | dict(
        moe_backend="aiter",
        quantization="online",
        quantization_config={"moe": {"weight": "mxfp4", "activation": None}},
    )
    graphs = dict(compilation_config={"cudagraph_capture_sizes": [len(prompts)]})
    outputs, first, decoded = {}, {}, {}
    for min_tokens, eager in ((0, True), (1, True), (1, False)):
        monkeypatch.setenv("VLLM_RESIDUAL_SP_MIN_TOKENS", str(min_tokens))
        with vllm_runner(
            str(tmp_path),
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            # Eager forwards run in Python, so the counts below see them.
            enforce_eager=eager,
            **args,
            **({} if eager else graphs),
        ) as llm:
            if min_tokens:
                decoded[eager] = _greedy(llm.llm.generate(prompts, greedy))
            if not eager:
                continue
            llm.llm.apply_model(_count_reduce_scatters)
            outputs[min_tokens] = _prompt_logprobs(
                llm.llm.generate(prompts, SAMPLING_PARAMS)
            )
            (out,) = llm.llm.generate([odd], first_token)[0].outputs
            first[min_tokens] = (out.token_ids[0], out.logprobs[0][out.token_ids[0]])
            calls = llm.llm.apply_model(_num_reduce_scatters)
            assert len(calls) == 2, calls
            assert all((n > 0) is (min_tokens > 0) for n in calls), calls
    _assert_close(outputs[0], outputs[1])
    assert first[0][0] == first[1][0], first
    _assert_close(
        torch.tensor([first[0][1].logprob]), torch.tensor([first[1][1].logprob])
    )
    assert decoded[True][0] == decoded[False][0], decoded
    _assert_close(decoded[True][1], decoded[False][1])


def _greedy(request_outputs) -> tuple[list[list[int]], torch.Tensor]:
    """The generated tokens of every prompt and their logprobs."""
    outs = [o.outputs[0] for o in request_outputs]
    logprobs = [lp[t].logprob for o in outs for lp, t in zip(o.logprobs, o.token_ids)]
    return [list(o.token_ids) for o in outs], torch.tensor(logprobs)


class _FakeEpGroup:
    def __init__(self, world_size: int) -> None:
        self.world_size, self.rank_in_group = world_size, 0
        self.cpu_group = object()

    def all_gather(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        return torch.cat([x] * self.world_size, dim)


def _mega_vllm_config(max_num_batched_tokens: int = 8192) -> SimpleNamespace:
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens)
    )


def _skip_without_ergo_mega_moe() -> None:
    v2 = pytest.importorskip("aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2")
    if "post_gemm2_rms_per_expert" not in inspect.signature(v2.MegaMoEV2).parameters:
        pytest.skip("AITER MegaMoEV2 without the Ergo options")


def test_mega_moe_weights_pass_aiter_w1_checks(monkeypatch):
    """`from_experts` passes the AITER experts' gate-only W1 in place, and a
    copy of its scales in the gate/up shuffle (Ergo's 256 scale columns),
    with the shuffle tags MegaMoEV2 checks at construction and on each bind."""
    _skip_without_ergo_mega_moe()
    from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2
    from aiter.ops.shuffle import shuffle_scale_a16w4

    from vllm.models.ergo.amd import mega_moe

    monkeypatch.setattr(mega_moe, "get_ep_group", lambda: _FakeEpGroup(1))
    num_experts, inter, hidden = 2, 512, 8192
    raw = torch.randint(
        0, 256, (num_experts * inter, hidden // 32), dtype=torch.uint8, device="cuda"
    )
    u8 = dict(dtype=torch.uint8, device="cuda")
    experts = SimpleNamespace(
        w13_weight=torch.zeros(num_experts, inter, hidden // 2, **u8),
        w13_weight_scale=shuffle_scale_a16w4(raw, num_experts, False),
        w2_weight=torch.zeros(num_experts, hidden, inter // 2, **u8),
        w2_weight_scale=torch.zeros(num_experts * hidden, inter // 32, **u8),
        expert_output_norm_scale=torch.ones(
            num_experts, hidden, dtype=torch.float32, device="cuda"
        ),
    )
    layer = mega_moe.ErgoMegaMoE.from_experts(
        _mega_vllm_config(), experts, num_experts=num_experts, top_k=2, eps=1e-6
    )
    w1, w1_scale, _, _ = layer.weights
    assert w1.data_ptr() == experts.w13_weight.data_ptr()
    assert torch.equal(w1_scale, shuffle_scale_a16w4(raw, num_experts, True))
    MegaMoEV2._check_w1_tags(SimpleNamespace(w1_gate_up_separated=True), w1, w1_scale)


@pytest.mark.parametrize(
    "ep_size, max_num_batched_tokens, error",
    [
        (8, 8192, None),
        (4, 8192, "no fused ReLU² kernel for EP4"),
        (8, 2048, "no large-input kernel at 256 rows per rank"),
    ],
)
def test_mega_moe_layout_checked_at_load(
    monkeypatch, ep_size: int, max_num_batched_tokens: int, error: str | None
):
    _skip_without_ergo_mega_moe()
    from vllm.models.ergo.amd import mega_moe

    monkeypatch.setattr(mega_moe, "get_ep_group", lambda: _FakeEpGroup(ep_size))
    check = partial(
        mega_moe.check_mega_moe_layout,
        _mega_vllm_config(max_num_batched_tokens),
        num_experts=256,
        top_k=8,
        hidden_size=8192,
        intermediate_size=4096,
    )
    if error is None:
        check()
    else:
        with pytest.raises(NotImplementedError, match=error):
            check()


_EXPERTS = "feed_forward.experts"


@pytest.mark.parametrize(
    "quantization_config, explicit",
    [
        (None, False),
        (QuantizationConfigArgs(moe=QuantSpec(weight=kMxfp4Static)), False),
        (QuantizationConfigArgs(moe=QuantSpec(activation=None)), True),
        (
            QuantizationConfigArgs(
                targets={f"model.layers.3.{_EXPERTS}": QuantSpec(activation=None)}
            ),
            True,
        ),
        (
            QuantizationConfigArgs(
                targets={f"model.layers.4.{_EXPERTS}": QuantSpec(activation=None)}
            ),
            False,
        ),
    ],
)
def test_mega_moe_sees_explicit_bf16_activation(
    quantization_config: QuantizationConfigArgs | None, explicit: bool
):
    """An explicit `activation: null` for a layer's experts, through
    `quantization_config.moe` or a `targets` entry, is a BF16 request that
    rejects `aiter_mega_moe` at load; leaving it unset keeps MegaMoE."""
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.models.ergo.amd.mega_moe import moe_activation_set

    class _Experts(RoutedExperts):
        def __init__(self) -> None:
            self.layer_name = f"model.layers.3.{_EXPERTS}"

    vllm_config = SimpleNamespace(
        quant_config=quantization_config
        and OnlineQuantizationConfig(quantization_config),
        model_config=SimpleNamespace(quantization_config=quantization_config),
    )
    assert moe_activation_set(vllm_config, _Experts()) is explicit


def test_mega_moe_runtime_per_model_and_ep_group(monkeypatch):
    """The layers of one model share a MegaMoEV2 runtime and the MORI setup on
    its EP group; a second engine's model, on another EP group, builds its
    own, and each is torn down with its model."""
    from vllm.models.ergo.amd import mega_moe

    events: list[tuple] = []
    monkeypatch.setattr(
        mega_moe, "_init_shmem", lambda name, group: events.append(("init", group))
    )
    monkeypatch.setattr(
        mega_moe, "_finalize_shmem", lambda name: events.append(("finalize",))
    )
    monkeypatch.setattr(
        mega_moe,
        "_new_runtime",
        lambda **kwargs: SimpleNamespace(
            _large_m=object(), preload_aot_bundles=lambda: None
        ),
    )

    def model(ep: _FakeEpGroup) -> list:
        monkeypatch.setattr(mega_moe, "get_ep_group", lambda: ep)
        vllm_config = _mega_vllm_config()
        return [
            mega_moe.ErgoMegaMoE(
                vllm_config,
                num_experts=8,
                top_k=2,
                hidden_size=64,
                intermediate_size=32,
                weights=(None,) * 4,
                gain=torch.ones(8, 64),
                eps=1e-6,
            )
            for _ in range(2)
        ]

    ep_a, ep_b = _FakeEpGroup(8), _FakeEpGroup(8)
    a = model(ep_a)
    rt_a = a[0]._runtime()
    assert a[1]._runtime() is rt_a
    b = model(ep_b)
    rt_b = b[0]._runtime()
    assert b[1]._runtime() is rt_b and rt_b is not rt_a
    assert events == [("init", ep_a.cpu_group), ("init", ep_b.cpu_group)]
    del a
    gc.collect()
    assert events[2:] == [("finalize",)]
    del b
    gc.collect()
    assert events[2:] == [("finalize",)] * 2
