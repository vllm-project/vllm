# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's AITER MXFP4 experts, which hand each route's unnormalized GEMM2 row to
the per-expert RMSNorm hook, score prompts like its BF16 Triton experts on the
same expert weights."""

from pathlib import Path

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
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from tests.utils import multi_gpu_marks
from vllm.inputs import TokensPrompt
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


@pytest.mark.parametrize("num_rows", [64, 333])
@override_parallel_groups(SingleRankGroup())
def test_replicated_shared_expert_mxfp8_matches_bf16(
    default_vllm_config, monkeypatch, tmp_path: Path, num_rows: int
):
    """The replicated prefill shared expert (`moe_fused_ep`) on Ergo's
    shared-expert shape: its MXFP8 copy (weights and activations) stays close
    to an FP32 reference, and the BF16 copy closer; online-MXFP8 linears' copy,
    gathered from their MXFP8 weights, equals the MXFP8 copy quantized from the
    same BF16 weights; Ergo's ReLU² folded into the down projection's quant
    gives the output of the unfused path."""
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
    # Ergo's ReLU² module goes into the down projection's MXFP8 quant: the
    # same output as applying it before the quant.
    from vllm.model_executor.layers.activation import ReLUSquaredActivation

    relu2 = ReLUSquaredActivation()
    torch.testing.assert_close(mx(x, relu2), mx(x, lambda t: relu2(t)), atol=0, rtol=0)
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

    def ring_row_layout(self) -> bool:
        """Whether the experts run on the ring placement and every fused-EP
        layer reads w2 in the row layout on the ring's storage (routes balanced
        over its copies)."""
        from vllm.models.ergo.amd.moe import ErgoMoE

        model = self.model_runner.model  # ty: ignore[missing-attribute]
        ring = any(getattr(m, "ring", None) is not None for m in model.modules())
        layers = [m.akr_fused_ep for m in model.modules() if isinstance(m, ErgoMoE)]
        return ring and all(
            f is None or (f.weights.w2_rows and f.ring is not None) for f in layers
        )


# Ergo's released layout (MXFP4 experts, 256 experts: 32 a rank at EP8, the
# shape amd_kernels' fused EP kernel is built for), one dense and one MoE
# layer. Prompts of 1029 tokens (129 rows a rank, not a multiple of 8) and 8201
# (1026 rows a rank: past MAX_TOKENS = 1024, so chunked).
_FUSED_EP_PROMPT_LENS = (1029, 8201)


_MXFP8_SHARED = {"targets": {"*shared_up_proj": "mxfp8", "*shared_down_proj": "mxfp8"}}


def _ring_row_layout_kernels() -> bool:
    """Whether the installed amd_kernels runs the ring placement in its experts
    kernel and the row layout in its fused-EP kernel."""
    import inspect

    try:
        from amd_kernels.moe.fused_ep_mxfp4_relu2_norm_h8192_i4096_e32_top8_ranks8 import (  # noqa: E501
            ExpertWeights,
        )
        from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import host
    except ImportError:
        return False
    return (
        "ring_tables" in inspect.signature(host.mxfp4_experts).parameters
        and "w2_rows" in inspect.signature(ExpertWeights.from_shuffled).parameters
    )


@pytest.mark.parametrize(
    "quantization_config, kernel_config",
    [
        (None, {}),
        (_MXFP8_SHARED, {}),
        # the experts on the ring's storage, w2 in the row layout
        pytest.param(
            _MXFP8_SHARED,
            {"ring_expert_copies": 8, "amd_kernels": {"ergo_relu2_row_skip": True}},
            marks=pytest.mark.skipif(
                not _ring_row_layout_kernels(),
                reason="needs amd_kernels with the ring and the fused-EP row layout",
            ),
        ),
    ],
    ids=["bf16_shared", "online_mxfp8_shared", "ring_row_skip"],
)
@_spawned_multi_gpu_test(num_gpus=8)
def test_fused_ep_prefill_matches_staged(
    vllm_runner, tmp_path: Path, monkeypatch, quantization_config, kernel_config
):
    """TP8 + EP on Ergo's MoE shape: sharded prefill with `amd_kernels` fused
    EP and the replicated shared expert (BF16, or gathered from an online-MXFP8
    shared expert) scores prompts as the staged path (all-gather, experts,
    reduce-scatter) does, also with the ring placement and the row layout."""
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
            kernel_config=kernel_config
            | {
                "amd_kernels": kernel_config.get("amd_kernels", {})
                | {"ergo_fused_ep_prefill": fused}
            },
            max_model_len=8320,
            max_num_batched_tokens=8320,
            enable_prefix_caching=False,
            enforce_eager=True,
            gpu_memory_utilization=0.5,
        ) as llm:
            routed = llm.llm.collective_rpc("fused_ep_layers")
            assert routed == [fused] * 8, routed
            if kernel_config:
                layout = llm.llm.collective_rpc("ring_row_layout")
                assert layout == [True] * 8, layout
            # One prompt a step: each step's rows a rank are its own case.
            outs = [llm.llm.generate([p], params)[0] for p in prompts]
            calls = llm.llm.collective_rpc("fused_ep_calls")
            assert all((n > 0) is fused for n, _ in calls), calls
            # the shards' padding rows (to a multiple of the 8 ranks) dispatch nothing
            unrouted = sum(u for _, u in calls)
            assert unrouted == fused * sum(-n % 8 for n in _FUSED_EP_PROMPT_LENS)
            outputs[fused] = _prompt_logprobs(outs)
    _assert_close(outputs[False], outputs[True])
