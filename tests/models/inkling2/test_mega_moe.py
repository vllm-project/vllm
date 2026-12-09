# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 NVFP4 experts on SM90 DeepGEMM MegaMoE vs. Humming."""

import contextlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

if not current_platform.is_device_capability(90):
    pytest.skip("NVFP4 MegaMoE runs on SM90", allow_module_level=True)

from tests.models.inkling2.test_moe import dequant_nvfp4  # noqa: E402
from vllm.config import (  # noqa: E402
    KernelConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.forward_context import set_forward_context  # noqa: E402
from vllm.models.inkling2.nvidia.moe import Inkling2MoE  # noqa: E402
from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts  # noqa: E402
from vllm.models.inkling2.nvidia.ops.moe_sm90_mega import (  # noqa: E402
    Inkling2LocalMegaMoEExperts,
    Inkling2MegaMoEExperts,
)
from vllm.utils.deep_gemm import _import_deep_gemm  # noqa: E402

MODEL = "thinkingmachines/Inkling-2-Mini"


@pytest.fixture(scope="module")
def checkpoint_path():
    from huggingface_hub.errors import LocalEntryNotFoundError

    from vllm.transformers_utils.repo_utils import hf_api

    if not hasattr(_import_deep_gemm(), "bf16_nvfp4_mega_moe"):
        pytest.skip("DeepGEMM has no SM90 NVFP4 MegaMoE")
    try:
        return hf_api().snapshot_download(
            MODEL, local_files_only=True, allow_patterns=["*.json", "*.safetensors"]
        )
    except LocalEntryNotFoundError:
        pytest.skip(f"{MODEL} is not in the local HF cache")


@contextlib.contextmanager
def _open_checkpoint(path: str):
    from safetensors import safe_open

    with open(os.path.join(path, "config.json")) as f:
        config = SimpleNamespace(**json.load(f)["text_config"])
    device = torch.accelerator.current_device_index()
    with safe_open(
        os.path.join(path, "model-00001-of-00001.safetensors"), "pt", device=device
    ) as tensors:
        yield config, tensors


@pytest.fixture(scope="module")
def checkpoint(checkpoint_path):
    with _open_checkpoint(checkpoint_path) as checkpoint:
        yield checkpoint


def _layer(checkpoint, backend: str, **kwargs) -> Inkling2MoE:
    config, tensors = checkpoint
    prefix = "model.llm.layers.0.mlp"
    vllm_config = VllmConfig(kernel_config=KernelConfig(moe_backend=backend), **kwargs)
    with set_current_vllm_config(vllm_config), torch.device("cuda"):
        moe = Inkling2MoE(config, "nvfp4", prefix=prefix)
        for name, param in moe.named_parameters():
            param.weight_loader(param, tensors.get_tensor(f"{prefix}.{name}"))
        moe.experts.process_weights_after_loading()
    return moe


def _input(checkpoint, tokens: int) -> torch.Tensor:
    config, tensors = checkpoint
    norm = tensors.get_tensor("model.llm.layers.0.mlp_norm.weight").float()
    return (torch.randn(tokens, config.hidden_size, device="cuda") * norm).bfloat16()


def _dequant(checkpoint, name: str, e: int) -> torch.Tensor:
    get = checkpoint[1].get_tensor
    prefix = f"model.llm.layers.0.mlp.experts.{name}_weight"
    w = dequant_nvfp4(get(prefix)[e], get(f"{prefix}_scale")[e])
    return w * get(f"{prefix}_amax")[e] / get(f"{prefix}_outer_scale_denominator")


def _reference(checkpoint, moe: Inkling2MoE, x: torch.Tensor):
    """FP32 dequantized experts; gate/up and the SiTU are rounded to bf16 as
    both kernels round them."""
    config, _ = checkpoint
    gate = moe.gate
    ids, weights, _ = select_experts(
        x, gate.weight, gate.bias, gate.topk, gate.route_scale, moe.all_experts
    )
    weights = weights.view(ids.shape)
    out = torch.zeros(x.shape, device="cuda")
    for e in ids.unique().tolist():
        tok, slot = (ids == e).nonzero(as_tuple=True)
        w13 = _dequant(checkpoint, "w13", e)
        gate_up = (x[tok].float() @ w13.T).bfloat16().float()
        g, u = gate_up[:, 0::2], gate_up[:, 1::2]
        g_cap, u_cap = config.mlp_gate_softcap, config.mlp_up_softcap
        act = g_cap * torch.tanh(g / g_cap) * torch.sigmoid(g)
        act = act * u_cap * torch.tanh(u / u_cap) * weights[tok, slot][:, None]
        w2 = _dequant(checkpoint, "w2", e)
        out.index_add_(0, tok, act.bfloat16().float() @ w2.T)
    return out


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _assert_matches_humming(checkpoint, humming, x, *outs) -> torch.Tensor:
    """Each of `outs` is within 0.1 % of Humming, or no more than 1 % further
    from the FP32 reference than Humming is. Returns Humming's output."""
    control, ref = humming(x), _reference(checkpoint, humming, x)
    humming_vs_ref = _rel_l2(control, ref)
    for out in outs:
        vs_humming, vs_ref = _rel_l2(out, control), _rel_l2(out, ref)
        assert vs_humming <= 1e-3 or vs_ref <= 1.01 * humming_vs_ref, (
            f"{len(x)} tokens: {vs_humming=:.2e} {vs_ref=:.2e} {humming_vs_ref=:.2e}"
        )
    return control


def _assert_graph_replays(checkpoint, layers, real: int, vllm_config, **context):
    """Captured launches replay bitwise like eager on new inputs, and CUDA
    graph padding tokens (here NaN) come out as 0."""
    torch.manual_seed(0)
    x = _input(checkpoint, 8)
    x[real:] = float("nan")
    is_padding = torch.arange(8, device="cuda") >= real
    with set_forward_context(
        None, vllm_config, num_tokens=8, is_padding=is_padding, **context
    ):
        for layer in layers:
            layer(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = [layer(x) for layer in layers]
        for _ in range(3):
            x[:real] = _input(checkpoint, real)
            expected = [layer(x) for layer in layers]
            graph.replay()
            for out, eager in zip(captured, expected):
                torch.testing.assert_close(out, eager, atol=0, rtol=0)
                assert (out[real:] == 0).all()


def test_mega_moe_matches_humming(dist_init, checkpoint):
    humming = _layer(checkpoint, "auto")
    mega = _layer(checkpoint, "deep_gemm_mega_moe")
    assert type(mega.experts.mega) is Inkling2MegaMoEExperts
    torch.manual_seed(0)
    for tokens in (1, 8, 128, 1024):
        x = _input(checkpoint, tokens)
        _assert_matches_humming(checkpoint, humming, x, mega(x))


def test_mega_moe_graph_replays_padded_batch(dist_init, checkpoint):
    mega = _layer(checkpoint, "deep_gemm_mega_moe")
    _assert_graph_replays(checkpoint, [mega], 5, VllmConfig())


def _check_data_parallel(checkpoint, rank: int, world: int) -> None:
    """The expert-parallel MegaMoE launch and gathered Humming, and each rank's
    own launch over replicated experts, match one-rank Humming on each rank's
    tokens."""

    def dp(enable_expert_parallel: bool = True) -> ParallelConfig:
        return ParallelConfig(
            data_parallel_size=world,
            data_parallel_rank=rank,
            enable_expert_parallel=enable_expert_parallel,
        )

    humming = _layer(checkpoint, "auto")
    ep_humming = _layer(checkpoint, "auto", parallel_config=dp())
    ep_mega = _layer(checkpoint, "deep_gemm_mega_moe", parallel_config=dp())
    dp_mega = _layer(checkpoint, "deep_gemm_mega_moe", parallel_config=dp(False))
    assert type(ep_mega.experts.mega) is Inkling2MegaMoEExperts
    assert type(dp_mega.experts.mega) is Inkling2LocalMegaMoEExperts
    ep_config = VllmConfig(parallel_config=dp())
    for counts in ([1, 8, 128, 1024], [8] * world):
        torch.manual_seed(10 * rank + counts[0])
        x = _input(checkpoint, counts[rank])
        with set_forward_context(
            None,
            ep_config,
            num_tokens=counts[rank],
            num_tokens_across_dp=torch.tensor(counts, dtype=torch.int32),
        ):
            ours, ep_control = ep_mega(x), ep_humming(x)
        control = _assert_matches_humming(checkpoint, humming, x, ours, dp_mega(x))
        # Each rank's partial is rounded to bf16 (up to 2**-9 of it).
        atol = world * 2**-9 * control.abs().max().item()
        torch.testing.assert_close(ep_control, control, atol=atol, rtol=1e-2)
    across_dp = torch.tensor([8] * world, dtype=torch.int32)
    _assert_graph_replays(
        checkpoint,
        [ep_mega, ep_humming],
        2 + rank,
        ep_config,
        num_tokens_across_dp=across_dp,
    )


def _check_tensor_parallel(checkpoint, rank: int, world: int) -> None:
    """Each rank's own MegaMoE launch, all-reduced, matches Humming, with
    every kernel compiled by the DeepGEMM warmup."""
    from vllm.model_executor.warmup.deep_gemm_warmup import deep_gemm_warmup

    with tempfile.TemporaryDirectory() as jit_cache:
        os.environ["DG_JIT_CACHE_DIR"] = jit_cache
        humming = _layer(checkpoint, "auto")
        mega = _layer(checkpoint, "deep_gemm_mega_moe")
        assert type(mega.experts.mega) is Inkling2LocalMegaMoEExperts
        deep_gemm_warmup(mega, mega.experts.mega.max_num_tokens)
        warmed = set(Path(jit_cache).rglob("*.cubin"))
        for tokens in (1, 8, 128, 1024):
            torch.manual_seed(tokens)
            x = _input(checkpoint, tokens)
            _assert_matches_humming(checkpoint, humming, x, mega(x))
        _assert_graph_replays(checkpoint, [mega], 5, VllmConfig())
        assert warmed and set(Path(jit_cache).rglob("*.cubin")) == warmed


def _worker(rank: int, world: int, tp: int, port: int, path: str, check) -> None:
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    torch.accelerator.set_device_index(rank)
    init_distributed_environment(
        world, rank, f"tcp://127.0.0.1:{port}", local_rank=rank, backend="nccl"
    )
    parallel_config = ParallelConfig(
        data_parallel_size=world // tp, data_parallel_rank=rank // tp
    )
    with set_current_vllm_config(VllmConfig(parallel_config=parallel_config)):
        initialize_model_parallel(tp, 1)
    with _open_checkpoint(path) as checkpoint:
        check(checkpoint, rank, world)
    cleanup_dist_env_and_memory()


def _spawn(check, path: str, tp: int, world: int = 4) -> None:
    if torch.accelerator.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    args = (world, tp, get_open_port(), path, check)
    mp.spawn(_worker, args=args, nprocs=world)


def test_data_parallel_matches_single_rank_humming(checkpoint_path):
    _spawn(_check_data_parallel, checkpoint_path, tp=1)


def test_tensor_parallel_matches_humming(checkpoint_path):
    _spawn(_check_tensor_parallel, checkpoint_path, tp=4)
