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

from tests.models.inkling2.test_moe import (  # noqa: E402
    MOE_CONFIG,
    _random_moe_weights,
    dequant_nvfp4,
)
from vllm.config import (  # noqa: E402
    KernelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.forward_context import set_forward_context  # noqa: E402
from vllm.models.inkling2.nvidia.moe import Inkling2MoE  # noqa: E402
from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts  # noqa: E402
from vllm.models.inkling2.nvidia.ops.moe_sm90_mega import (  # noqa: E402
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


def _layer(checkpoint, backend: str) -> Inkling2MoE:
    config, tensors = checkpoint
    prefix = "model.llm.layers.0.mlp"
    vllm_config = VllmConfig(kernel_config=KernelConfig(moe_backend=backend))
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


def _assert_matches_humming(checkpoint, humming, x, out) -> None:
    """`out` is within 0.1 % of Humming, or no more than 1 % further from the
    FP32 reference than Humming is."""
    control, ref = humming(x), _reference(checkpoint, humming, x)
    humming_vs_ref = _rel_l2(control, ref)
    vs_humming, vs_ref = _rel_l2(out, control), _rel_l2(out, ref)
    assert vs_humming <= 1e-3 or vs_ref <= 1.01 * humming_vs_ref, (
        f"{len(x)} tokens: {vs_humming=:.2e} {vs_ref=:.2e} {humming_vs_ref=:.2e}"
    )


def _assert_graph_replays(checkpoint, layer: Inkling2MoE, real: int) -> None:
    """Captured launches replay bitwise like eager on new inputs, and CUDA
    graph padding tokens (here NaN) come out as 0."""
    torch.manual_seed(0)
    x = _input(checkpoint, 8)
    x[real:] = float("nan")
    is_padding = torch.arange(8, device="cuda") >= real
    with set_forward_context(None, VllmConfig(), num_tokens=8, is_padding=is_padding):
        layer(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = layer(x)
        for _ in range(3):
            x[:real] = _input(checkpoint, real)
            expected = layer(x)
            graph.replay()
            torch.testing.assert_close(captured, expected, atol=0, rtol=0)
            assert (captured[real:] == 0).all()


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
    _assert_graph_replays(checkpoint, mega, 5)


@pytest.mark.skipif(
    not hasattr(_import_deep_gemm(), "bf16_nvfp4_mega_moe"),
    reason="DeepGEMM has no SM90 NVFP4 MegaMoE",
)
def test_mega_moe_direct_reload_in_place(dist_init, monkeypatch):
    """Direct reload keeps the MegaMoE module and every kernel tensor address,
    so a graph captured before reload replays bitwise like a fresh load of the
    new weights."""
    from vllm.model_executor.model_loader.reload.direct import (
        begin_direct_reload,
        finish_direct_reload,
    )
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    monkeypatch.setenv("VLLM_RELOAD_MODE", "auto")
    weights_a = _random_moe_weights("nvfp4")
    # Roll gate and experts differently so routing changes relative to weights;
    # view as uint8 because roll has no fp8 kernel.
    weights_b = {
        n: (
            w.view(torch.uint8)
            .roll(1 if n.startswith("experts.") else 2, 0)
            .view(w.dtype)
            if w.element_size() == 1
            else w.roll(1 if n.startswith("experts.") else 2, 0)
        )
        for n, w in weights_a.items()
    }
    model_config = SimpleNamespace(word_embeddings_untied_by_checkpoint=False)
    device = torch.device("cuda")

    def build(weights: dict[str, torch.Tensor]) -> Inkling2MoE:
        vllm_config = VllmConfig(
            kernel_config=KernelConfig(moe_backend="deep_gemm_mega_moe")
        )
        with set_current_vllm_config(vllm_config), torch.device(device):
            moe = Inkling2MoE(MOE_CONFIG, "nvfp4", prefix="model.llm.layers.0.mlp")
            for name, param in moe.named_parameters():
                param.weight_loader(param, weights[name])
            process_weights_after_loading(moe, model_config, device)  # type: ignore[arg-type]
        return moe

    def kernel_tensors(mega: Inkling2MegaMoEExperts) -> list[torch.Tensor]:
        return [
            mega.w13_weight,
            mega.w13_weight_scale,
            mega.w13_weight_scale_2,
            mega.w2_weight,
            mega.w2_weight_scale,
            mega.w2_weight_scale_2,
        ]

    moe = build(weights_a)
    mega = moe.experts.mega
    assert isinstance(mega, Inkling2MegaMoEExperts)
    before_ptrs = [t.data_ptr() for t in kernel_tensors(mega)]

    torch.manual_seed(0)
    x = torch.randn(8, MOE_CONFIG.hidden_size, device=device).bfloat16()
    moe(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = moe(x)
    graph.replay()
    out_a = captured.clone()

    begin_direct_reload(moe)
    for name, param in moe.named_parameters():
        param.weight_loader(param, weights_b[name])
    finish_direct_reload(moe, model_config, device)  # type: ignore[arg-type]

    assert moe.experts.mega is mega
    assert [t.data_ptr() for t in kernel_tensors(mega)] == before_ptrs

    graph.replay()
    expected_b = build(weights_b)(x)
    torch.testing.assert_close(captured, expected_b, atol=0, rtol=0)
    assert (captured - out_a).abs().max().item() > 1e-2


def _check_tensor_parallel(checkpoint) -> None:
    """Each rank's own MegaMoE launch, all-reduced, matches Humming, with
    every kernel compiled by the DeepGEMM warmup."""
    from vllm.model_executor.warmup.deep_gemm_warmup import deep_gemm_warmup

    with tempfile.TemporaryDirectory() as jit_cache:
        os.environ["DG_JIT_CACHE_DIR"] = jit_cache
        humming = _layer(checkpoint, "auto")
        mega = _layer(checkpoint, "deep_gemm_mega_moe")
        assert type(mega.experts.mega) is Inkling2MegaMoEExperts
        deep_gemm_warmup(mega, mega.experts.mega.max_num_tokens)
        warmed = set(Path(jit_cache).rglob("*.cubin"))
        for tokens in (1, 8, 128, 1024):
            torch.manual_seed(tokens)
            x = _input(checkpoint, tokens)
            _assert_matches_humming(checkpoint, humming, x, mega(x))
        _assert_graph_replays(checkpoint, mega, 5)
        assert warmed and set(Path(jit_cache).rglob("*.cubin")) == warmed


def _worker(rank: int, world: int, port: int, path: str) -> None:
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    torch.accelerator.set_device_index(rank)
    init_distributed_environment(
        world, rank, f"tcp://127.0.0.1:{port}", local_rank=rank, backend="nccl"
    )
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(world, 1)
    with _open_checkpoint(path) as checkpoint:
        _check_tensor_parallel(checkpoint)
    cleanup_dist_env_and_memory()


def test_tensor_parallel_matches_humming(checkpoint_path):
    world = 4
    if torch.accelerator.device_count() < world:
        pytest.skip(f"needs {world} GPUs")
    mp.spawn(_worker, args=(world, get_open_port(), checkpoint_path), nprocs=world)
