# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark ROCm expert projections split over the tensor parallel ranks:
`MuseSparkMoE.forward` with the split against the same layer without it, and the
configurations the split refuses. Four gloo processes on the CPU."""

import math
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    init_distributed_environment,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.utils.network_utils import get_open_port

WORLD = 4
ROWS = 8
SWITCH = "VLLM_ROCM_MUSE_SPLIT_PROJECTIONS"
PREFIX = "model.layers.1.feed_forward"


class PartialExperts(torch.nn.Module):
    """Stand-in for the experts under expert parallelism: each rank computes a
    different share of every output value, and only the sum over the ranks is the
    output. `reduce_results` is honored as the real runner does."""

    def __init__(self, reduce_results: bool, **kwargs):
        super().__init__()
        self.reduce_results = reduce_results
        self.routed_experts = SimpleNamespace(quant_method=None)

    def forward(self, hidden_states, router_logits):
        full = F.silu(hidden_states.float()) * 1.5
        generator = torch.Generator().manual_seed(7)
        shares = torch.rand(WORLD, *full.shape, generator=generator)
        shares /= shares.sum(0)
        partial = full * shares[get_tensor_model_parallel_rank()]
        if self.reduce_results:
            partial = tensor_model_parallel_all_reduce(partial)
        return partial.to(hidden_states.dtype)


def _build(
    monkeypatch,
    split: bool,
    expert_parallel: bool = True,
    quant_config=None,
    sequence_parallel: bool = False,
):
    from vllm.models.muse_spark.amd import model as amd_model
    from vllm.utils.torch_utils import set_default_torch_dtype

    from .test_muse_spark_rocm_mono import TINY_TEXT

    monkeypatch.setenv(SWITCH, str(int(split)))
    monkeypatch.setattr(amd_model, "FusedMoEFactory", PartialExperts)
    monkeypatch.setattr(
        amd_model.MuseSparkDecodeMoE, "create", staticmethod(lambda moe: None)
    )
    # The expert norm runs a Triton kernel on the GPU. The split changes only its
    # input, so a plain RMS norm takes its place.
    monkeypatch.setattr(
        amd_model.MuseSparkMoE,
        "norm_expert_input",
        lambda moe, rows: F.rms_norm(rows.float(), rows.shape[-1:]).to(rows.dtype),
    )
    text = SimpleNamespace(**TINY_TEXT)
    tp_size = get_tensor_model_parallel_world_size()
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text),
        quant_config=quant_config,
        parallel_config=SimpleNamespace(
            use_sequence_parallel_moe=sequence_parallel,
            enable_expert_parallel=expert_parallel,
            tensor_parallel_size=tp_size,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_eplb=False,
            eplb_config=SimpleNamespace(
                num_redundant_experts=0, use_async=False, communicator="torch_gloo"
            ),
        ),
    )
    with set_default_torch_dtype(torch.bfloat16):
        moe = amd_model.MuseSparkMoE(config, layer_idx=1, prefix=PREFIX)
    assert moe.split_projections == (split and tp_size > 1)
    assert moe.defer_reduce == (expert_parallel and tp_size > 1)
    return moe


def _load(moe) -> None:
    """The same whole weights on every rank, through the layers' own loaders."""
    generator = torch.Generator().manual_seed(1234)
    hidden, pooled = moe.pooler.input_size, moe.pooler.output_size
    for layer, shape in (
        (moe.pooler, (pooled, hidden)),
        (moe.unpooler, (hidden, pooled)),
    ):
        weight = (torch.randn(shape, generator=generator) * 0.05).to(torch.bfloat16)
        layer.weight.weight_loader(layer.weight, weight)
    moe.router.weight.data.zero_()
    moe.pre_expert_norm.weight.data.zero_()


def _forward_matches(monkeypatch, expert_parallel: bool) -> None:
    generator = torch.Generator().manual_seed(5)
    outputs = []
    for split in (False, True):
        moe = _build(monkeypatch, split, expert_parallel)
        _load(moe)
        if split:
            assert moe.pooler.weight.shape[0] == moe.pooler.output_size // WORLD
            assert moe.unpooler.weight.shape[1] == moe.unpooler.input_size // WORLD
        rows = torch.randn(ROWS, moe.pooler.input_size, generator=generator)
        generator.manual_seed(5)
        outputs.append(moe(rows.to(torch.bfloat16)).float())
    whole, split_out = outputs
    largest = whole.abs().max().item()
    assert largest > 0
    # Distance in bf16 steps of the largest value. The split sums four rounded
    # partial products, the whole unpooler rounds once.
    steps = (split_out - whole).abs().max().item() / 2.0 ** (
        math.floor(math.log2(largest)) - 7
    )
    print(f"rank {get_tensor_model_parallel_rank()}: {steps:.3f} bf16 steps")
    assert steps <= 2.0


class _CheckpointConfig:
    """A checkpoint quantization config that leaves only `excluded` in BF16."""

    def __init__(self, *excluded: str):
        self.excluded = excluded

    def get_quant_method_target(self, prefix, layer_type):
        excluded = prefix in self.excluded
        return None, None, UnquantizedLinearMethod if excluded else object


def _refuses_quantized_projections(monkeypatch) -> None:
    from vllm.models.muse_spark.amd import model as amd_model

    names = [f"{PREFIX}.pre_expert_proj", f"{PREFIX}.post_expert_proj"]
    _build(monkeypatch, True, quant_config=_CheckpointConfig(*names))
    for kept in names:
        with pytest.raises(ValueError, match="takes only BF16 projections"):
            _build(monkeypatch, True, quant_config=_CheckpointConfig(kept))
        # Without the split the checkpoint config is not consulted for them.
        _build(monkeypatch, False, quant_config=_CheckpointConfig(kept))

    # A checkpoint config that cannot answer is refused, not taken as BF16.
    with pytest.raises(ValueError, match="cannot tell whether"):
        _build(monkeypatch, True, quant_config=SimpleNamespace())

    projection = amd_model._pooling_projection

    def online_fp8(*args):
        layer = projection(*args)
        layer.quant_method = SimpleNamespace(activation_quant_key="fp8")
        return layer

    monkeypatch.setattr(amd_model, "_pooling_projection", online_fp8)
    with pytest.raises(ValueError, match="takes only BF16 projections"):
        _build(monkeypatch, True)


def _refuses_sequence_parallel(monkeypatch) -> None:
    with pytest.raises(ValueError, match="not supported with sequence parallel MoE"):
        _build(monkeypatch, True, sequence_parallel=True)


def _warns_without_tensor_parallel(monkeypatch) -> None:
    from vllm.models.muse_spark.amd import model as amd_model

    messages: list[str] = []
    monkeypatch.setattr(
        amd_model.logger, "warning_once", lambda msg, *args: messages.append(msg % args)
    )
    _build(monkeypatch, True)
    assert len(messages) == 1 and "no split is built" in messages[0]


def _worker(rank: int, world_size: int, port: int, check, args) -> None:
    init_distributed_environment(
        world_size=world_size,
        rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        backend="gloo",
        local_rank=0,
    )
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    try:
        with set_current_vllm_config(config), pytest.MonkeyPatch.context() as patch:
            ensure_model_parallel_initialized(world_size, 1)
            check(patch, *args)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def _run(check, *args, world_size: int = WORLD) -> None:
    mp.start_processes(
        _worker,
        args=(world_size, get_open_port(), check, args),
        nprocs=world_size,
        start_method="spawn",
    )


@pytest.mark.parametrize("expert_parallel", [True, False])
def test_split_forward_matches_whole_projections(expert_parallel: bool) -> None:
    """Fails if a partial expert output reaches the split unpooler."""
    _run(_forward_matches, expert_parallel)


def test_split_refuses_quantized_projections() -> None:
    _run(_refuses_quantized_projections)


def test_split_refuses_sequence_parallel() -> None:
    _run(_refuses_sequence_parallel)


def test_split_without_tensor_parallel_warns() -> None:
    _run(_warns_without_tensor_parallel, world_size=1)
