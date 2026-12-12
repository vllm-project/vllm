# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.fused_moe.cpu_moe_worker import (
    CpuMoEBackend,
    auto_configure_worker,
    ensure_cpu_moe_loaded,
)

if not ensure_cpu_moe_loaded():
    pytest.skip("_C_cpu_moe library not built", allow_module_level=True)


@pytest.fixture(autouse=True)
def _clean_layers():
    auto_configure_worker()
    yield
    torch.ops._C_cpu_moe.reset_layers()


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize("batch_size", [1, 6, 64])
def test_hybrid_worker_async_split_and_cudagraph(device: str, batch_size: int):
    torch.manual_seed(0)
    E, E_gpu, H, N, topk = 8, 3, 128, 128, 4
    E_cpu = E - E_gpu
    dtype = torch.bfloat16

    w13 = torch.randn((E, 2 * N, H), dtype=dtype) * 0.05
    w2 = torch.randn((E, H, N), dtype=dtype) * 0.05

    packed_cpu_w13 = torch.empty_like(w13[E_gpu:])
    packed_cpu_w2 = torch.empty_like(w2[E_gpu:])
    torch.ops._C_cpu_moe.numa_interleave(packed_cpu_w13)
    torch.ops._C_cpu_moe.numa_interleave(packed_cpu_w2)
    torch.ops._C_cpu_moe.cpu_prepack_moe_weight(
        w13[E_gpu:].contiguous(), packed_cpu_w13, "vec"
    )
    torch.ops._C_cpu_moe.cpu_prepack_moe_weight(
        w2[E_gpu:].contiguous(), packed_cpu_w2, "vec"
    )

    cpu_map = torch.tensor(
        [-1 if i < E_gpu else i - E_gpu for i in range(E)], dtype=torch.int32
    )
    layer_id = torch.ops._C_cpu_moe.register_layer(
        int(CpuMoEBackend.CPU_FUSED_BF16),
        packed_cpu_w13,
        packed_cpu_w2,
        None,
        None,
        None,
        None,
        [],
        cpu_map,
        "silu",
        "vec",
        E_cpu,
    )

    x = torch.randn((batch_size, H), device=device, dtype=dtype)
    logits = torch.randn((batch_size, E), device=device, dtype=torch.float32)
    topk_w, topk_ids = torch.topk(logits.softmax(dim=-1), topk, dim=-1)
    topk_ids = topk_ids.to(torch.int32)

    packed_all_w13 = torch.empty_like(w13)
    packed_all_w2 = torch.empty_like(w2)
    torch.ops._C_cpu_moe.cpu_prepack_moe_weight(w13, packed_all_w13, "vec")
    torch.ops._C_cpu_moe.cpu_prepack_moe_weight(w2, packed_all_w2, "vec")
    ref_out = torch.empty((batch_size, H), dtype=dtype)
    torch.ops._C_cpu_moe.cpu_fused_moe(
        ref_out,
        x.cpu(),
        packed_all_w13,
        packed_all_w2,
        None,
        None,
        topk_w.cpu(),
        topk_ids.cpu(),
        False,
        "silu",
        "vec",
    )

    w13_gpu = w13[:E_gpu].to(device)
    w2_gpu = w2[:E_gpu].to(device)

    def gpu_hot_subset(x_in: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x_in, dtype=torch.float32)
        for e in range(E_gpu):
            mask = topk_ids == e
            gu = torch.nn.functional.linear(x_in.float(), w13_gpu[e].float())
            act = torch.nn.functional.silu(gu[:, :N]) * gu[:, N:]
            eo = torch.nn.functional.linear(act, w2_gpu[e].float())
            w_e = (topk_w * mask.float()).sum(dim=-1, keepdim=True)
            out = out + eo * w_e
        return out.to(dtype)

    tok = torch.ops._C_cpu_moe.submit(x, topk_ids, topk_w, layer_id)
    if device == "cuda":
        g = torch.cuda.CUDAGraph()
        gpu_part = torch.zeros_like(x)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            gpu_part.copy_(gpu_hot_subset(x))
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g, capture_error_mode="thread_local"):
            gpu_part.copy_(gpu_hot_subset(x))
        g.replay()
    else:
        gpu_part = gpu_hot_subset(x)
    cpu_staging = torch.empty_like(gpu_part)
    torch.ops._C_cpu_moe.sync_add(tok, gpu_part, cpu_staging, layer_id)

    torch.testing.assert_close(gpu_part.cpu(), ref_out, atol=2e-2, rtol=2e-2)
