# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3.1 routed-input token sharding on ROCm.

Each TP rank projects 1/8 of the tokens and an all_gather rebuilds the latent
input, so a wrong group or threshold still yields a plausible tensor.
"""

from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing import spawn

from tests.utils import init_test_distributed_environment, multi_gpu_marks
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.models.kimi_k3.amd import linear
from vllm.models.kimi_k3.amd.linear import KimiRoutedInputLinear
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="KimiRoutedInputLinear is ROCm-only"
)

HIDDEN_SIZE = 7168
LATENT_SIZE = 3584
DTYPE = torch.bfloat16


def _gate(
    monkeypatch: pytest.MonkeyPatch,
    arch: str,
    tp: int = 8,
    dcp: int = 1,
    dcp_ranks: list[int] | None = None,
) -> tuple[str | None, int]:
    """(token group, threshold) on `arch`; the groups stand in for TP8 ranks."""
    import vllm.platforms.rocm as rocm

    monkeypatch.setattr(rocm, "on_gfx942", lambda: arch == "gfx942")
    monkeypatch.setattr(rocm, "on_gfx950", lambda: arch == "gfx950")
    groups = {
        "tp": SimpleNamespace(ranks=list(range(tp)), rank_in_group=0),
        "dcp": SimpleNamespace(ranks=dcp_ranks or list(range(dcp)), rank_in_group=0),
    }
    monkeypatch.setattr(linear, "get_tp_group", lambda: groups["tp"])
    monkeypatch.setattr(linear, "get_dcp_group", lambda: groups["dcp"])
    parallel = ParallelConfig(tensor_parallel_size=tp, decode_context_parallel_size=dcp)
    with set_current_vllm_config(VllmConfig(parallel_config=parallel)):
        layer = KimiRoutedInputLinear(
            HIDDEN_SIZE, LATENT_SIZE, bias=False, params_dtype=DTYPE
        )
        layer.enable_token_sharding()
    name = next((n for n, g in groups.items() if g is layer._token_group), None)
    return name, layer.min_sharded_tokens


@pytest.mark.parametrize(
    ("arch", "dcp", "expected"),
    [
        pytest.param("gfx942", 1, ("tp", 2048), id="gfx942-tp8"),
        pytest.param("gfx942", 8, ("dcp", 2048), id="gfx942-tp8-dcp8"),
        pytest.param("gfx950", 1, ("tp", 8192), id="gfx950-tp8"),
        pytest.param("gfx950", 8, ("dcp", 8192), id="gfx950-tp8-dcp8"),
        pytest.param("gfx90a", 1, (None, 8192), id="gfx90a-tp8"),
        pytest.param("gfx90a", 8, (None, 8192), id="gfx90a-tp8-dcp8"),
    ],
)
@pytest.mark.usefixtures("dist_init")
def test_token_group_and_threshold(
    monkeypatch: pytest.MonkeyPatch, arch: str, dcp: int, expected: tuple
) -> None:
    """TP8 shards over the TP group, or over a DCP8 spanning the same ranks."""
    assert _gate(monkeypatch, arch, dcp=dcp) == expected


@pytest.mark.parametrize(
    ("tp", "dcp", "dcp_ranks"),
    [
        pytest.param(4, 1, None, id="tp4"),
        pytest.param(4, 4, None, id="tp4-dcp4"),
        pytest.param(8, 2, None, id="tp8-dcp2"),
        pytest.param(8, 8, list(range(8, 16)), id="dcp8-on-other-ranks"),
    ],
)
@pytest.mark.usefixtures("dist_init")
def test_other_parallel_layouts_stay_replicated(
    monkeypatch: pytest.MonkeyPatch, tp: int, dcp: int, dcp_ranks: list[int] | None
) -> None:
    assert _gate(monkeypatch, "gfx942", tp, dcp, dcp_ranks)[0] is None


def _check_real_tp_group(rank: int, world_size: int, port: str) -> None:
    from vllm.distributed import get_tp_group
    from vllm.platforms.rocm import on_gfx950

    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=8))
    with set_current_vllm_config(config), torch.inference_mode():
        init_test_distributed_environment(world_size, 1, rank, port, local_rank=rank)
        torch.manual_seed(0)
        layer = KimiRoutedInputLinear(
            HIDDEN_SIZE, LATENT_SIZE, bias=False, params_dtype=DTYPE
        ).to(device)
        layer.weight.data.normal_(0.0, HIDDEN_SIZE**-0.5)
        layer.enable_token_sharding()
        tp = get_tp_group()
        assert layer._token_group is tp
        threshold = 8192 if on_gfx950() else 2048
        assert layer.min_sharded_tokens == threshold

        def replicated(x: torch.Tensor) -> torch.Tensor:
            return ReplicatedLinear.forward(layer, x)[0]

        # Every rank feeds the same tokens, as after the attention all-reduce.
        # threshold + 3 pads the last shard; 10240 tokens exceed AITER's custom
        # all-gather cutoff and take RCCL.
        for tokens in (threshold - 1, threshold, threshold + 3, 10240):
            torch.manual_seed(tokens)
            x = torch.randn(tokens, HIDDEN_SIZE, dtype=DTYPE, device=device)
            out, _ = layer(x)
            torch.testing.assert_close(out, replicated(x))

        static_x = torch.zeros(threshold, HIDDEN_SIZE, dtype=DTYPE, device=device)
        graph = torch.cuda.CUDAGraph()
        with tp.graph_capture() as context:
            layer(static_x)
            with torch.cuda.graph(graph, stream=context.stream):
                static_out, _ = layer(static_x)
        for seed in (1, 2):
            torch.manual_seed(seed)
            static_x.copy_(torch.randn_like(static_x))
            graph.replay()
            torch.testing.assert_close(static_out, replicated(static_x))


@pytest.mark.parametrize(
    "use_aiter",
    [
        pytest.param(True, marks=multi_gpu_marks(num_gpus=8), id="aiter-ag"),
        pytest.param(False, marks=multi_gpu_marks(num_gpus=8), id="rccl"),
    ],
)
def test_tp8_without_dcp_matches_replicated(
    use_aiter: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real TP group, eager and under CUDA graph capture and replay.

    With AITER on, the TP group gathers through AITER's custom all-gather up
    to its size cutoff and through RCCL above it; with AITER off, RCCL only.
    """
    from vllm.platforms.rocm import on_gfx942, on_gfx950

    if not (on_gfx942() or on_gfx950()):
        pytest.skip("Token sharding needs gfx942 or gfx950")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1" if use_aiter else "0")
    spawn(_check_real_tp_group, args=(8, str(get_open_port())), nprocs=8, join=True)
