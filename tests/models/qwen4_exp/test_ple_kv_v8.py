# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest

from vllm.models.qwen4_exp.nvidia.ops.ple_kv_v8 import eligible_batch


@pytest.mark.parametrize(
    "change", [None, "plain", "not_v8", "not_kc6_tree", "mixed", "padding", "prefill"]
)
def test_only_full_single_request_tree(change):
    tree = SimpleNamespace(is_dynamic=True, num_nodes=8, max_depth=7, width=2)
    md = SimpleNamespace(
        num_spec_decodes=1,
        num_spec_decode_tokens=8,
        num_actual_tokens=8,
        num_decodes=0,
        num_prefills=0,
    )
    if change == "plain":
        tree = None
    elif change == "not_v8":
        tree.num_nodes = 16
    elif change == "not_kc6_tree":
        tree.width = 4
    elif change == "mixed":
        md.num_decodes = 1
    elif change == "padding":
        md.num_actual_tokens = 7
    elif change == "prefill":
        md.num_prefills = 1
    assert eligible_batch(tree, md) is (change is None)


def test_pack_coordinates_and_inplace_weight_reload():
    import torch

    from vllm.models.qwen4_exp.nvidia.ops.ple_kv_v8 import pack_weights

    weight = torch.arange(32 * 32, dtype=torch.int16).view(32, 32)
    packed = pack_weights(weight)
    addr = packed.data_ptr()
    for replacement in (weight, weight.flip(0)):
        assert pack_weights(replacement, packed).data_ptr() == addr
        for n in range(32):
            for k in range(32):
                index = (
                    n // 16,
                    k // 16,
                    n % 8,
                    k % 8 // 2,
                    k % 16 // 8,
                    n % 16 // 8,
                    k % 2,
                )
                assert packed[index] == replacement[n, k]


def test_gpu_ordered_integer_dot_and_graph():
    from pathlib import Path

    import torch

    import vllm
    from vllm.models.qwen4_exp.nvidia.ops.ple_kv_v8 import Projection, pack_weights

    image = Path(vllm.__file__).resolve().parent / "q38_ple_kv_v8.cubin"
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (12, 0)
        or not image.is_file()
    ):
        pytest.skip("Requires SM120 with the optional PLE CUDA image")
    device = torch.device("cuda", torch.accelerator.current_device_index())
    op = Projection(device, image)
    generator = torch.Generator(device=device).manual_seed(15)
    w = torch.randint(-1, 2, (12800, 2560), device=device, generator=generator).to(
        torch.bfloat16
    )
    x = torch.randint(-1, 2, (8, 2560), device=device, generator=generator).to(
        torch.bfloat16
    )
    packed = pack_weights(w)
    expected = (x.float() @ w.float().T).bfloat16()
    static = x.clone()
    graph = torch.cuda.CUDAGraph()
    op(static, packed)
    with torch.cuda.graph(graph):
        output = op(static, packed)
    for ids in (torch.arange(8, device=device), torch.arange(7, -1, -1, device=device)):
        static.copy_(x[ids])
        graph.replay()
        torch.testing.assert_close(output, expected[ids], atol=0, rtol=0)


@pytest.mark.parametrize("enabled", [False, True])
def test_ple_postload_preserves_embedding_placement(monkeypatch, enabled):
    import contextlib
    from unittest.mock import Mock

    import torch
    from torch import nn

    from vllm.model_executor.layers.attention import is_deferred_attention_layer
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.model_loader import utils
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
    from vllm.models.qwen4_exp.nvidia.ple_layer import (
        Qwen4ExpPLELayer,
        Qwen4ExpPLEV8Projection,
    )

    parent = object.__new__(Qwen4ExpPLELayer)
    nn.Module.__init__(parent)
    parent.ple_embedding = nn.Embedding(4, 2)
    cls = Qwen4ExpPLEV8Projection if enabled else MergedColumnParallelLinear
    child = object.__new__(cls)
    nn.Module.__init__(child)
    child.weight = nn.Parameter(torch.ones(2, 2))
    parent.kv_proj = child
    assert not is_deferred_attention_layer(parent)

    calls = []

    @contextlib.contextmanager
    def context(module, device):
        calls.append((module, device))
        assert device is None
        yield module

    monkeypatch.setattr(utils, "device_loading_context", context)
    if enabled:
        refit = Mock()
        monkeypatch.setattr(child, "process_weights_after_loading", refit)
    address = parent.ple_embedding.weight.data_ptr()
    for _ in range(2):
        finalize_model_weights(parent, torch.device("cuda:0"))
    assert parent.ple_embedding.weight.data_ptr() == address
    assert calls == ([(child, None)] * 2 if enabled else [])
    if enabled:
        assert refit.call_count == 2
