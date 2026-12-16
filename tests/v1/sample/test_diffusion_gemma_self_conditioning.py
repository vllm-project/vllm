# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DiffusionGemmaSelfConditioning and batched _apply_self_conditioning."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from vllm.config import (
    CompilationConfig,
    CompilationMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.models.diffusion_gemma import (
    DiffusionGemmaForConditionalGeneration,
    DiffusionGemmaSelfConditioning,
    _apply_self_conditioning,
)
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.platforms import current_platform

requires_cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform.is_cuda_alike()),
    reason="CUDA required for self-conditioning GPU tests",
)
pytestmark = pytest.mark.usefixtures("default_vllm_config")


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


@pytest.fixture(autouse=True)
def _init_single_rank_tp(default_vllm_config, tmp_path):
    del default_vllm_config
    init_distributed_environment(
        world_size=1,
        rank=0,
        distributed_init_method=f"file://{tmp_path}/dist_init",
        local_rank=0,
        backend="gloo",
    )
    initialize_model_parallel(tensor_model_parallel_size=1)


_ATOL_RTOL = {
    torch.float32: (1e-3, 1e-3),
    torch.float16: (5e-3, 5e-3),
    torch.bfloat16: (2e-2, 2e-2),
}


def _devices() -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _reference_sc(
    module: DiffusionGemmaSelfConditioning,
    inputs_embeds: torch.Tensor,
    soft_embeds: torch.Tensor,
) -> torch.Tensor:
    if soft_embeds.dtype != inputs_embeds.dtype:
        soft_embeds = soft_embeds.to(inputs_embeds.dtype)
    x = module.pre_norm(soft_embeds)
    gate, up = module.gate_up_proj(x).chunk(2, dim=-1)
    sc_signal = module.down_proj(F.gelu(gate, approximate="tanh") * up)
    return module.post_norm(inputs_embeds + sc_signal)


class _SelfConditioningHolder(nn.Module):
    def __init__(self, self_conditioning: DiffusionGemmaSelfConditioning):
        super().__init__()
        self.self_conditioning = self_conditioning


def _load_sc_weights(
    mod: DiffusionGemmaSelfConditioning,
    weights: list[tuple[str, torch.Tensor]],
) -> set[str]:
    return AutoWeightsLoader(_SelfConditioningHolder(mod)).load_weights(
        weights, mapper=DiffusionGemmaForConditionalGeneration.hf_to_vllm_mapper
    )


def _make_sc_module(
    hidden_size: int,
    inter_size: int,
    device: str | torch.device,
    dtype: torch.dtype,
    seed: int = 0,
    *,
    requires_grad: bool = False,
) -> DiffusionGemmaSelfConditioning:
    torch.manual_seed(seed)
    mod = DiffusionGemmaSelfConditioning(
        hidden_size=hidden_size,
        self_conditioning_size=inter_size,
    ).to(device=device, dtype=dtype)
    scale = 0.05
    _load_sc_weights(
        mod,
        [
            (
                "model.decoder.self_conditioning.pre_norm.weight",
                torch.randn(hidden_size, device=device, dtype=dtype) * 0.5 + 1.0,
            ),
            (
                "model.decoder.self_conditioning.gate_proj.weight",
                torch.randn(inter_size, hidden_size, device=device, dtype=dtype)
                * scale,
            ),
            (
                "model.decoder.self_conditioning.up_proj.weight",
                torch.randn(inter_size, hidden_size, device=device, dtype=dtype)
                * scale,
            ),
            (
                "model.decoder.self_conditioning.down_proj.weight",
                torch.randn(hidden_size, inter_size, device=device, dtype=dtype)
                * scale,
            ),
        ],
    )
    mod.eval().requires_grad_(requires_grad)
    return mod


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("m", [0, 1, 64])
def test_self_conditioning_parity(device: str, dtype: torch.dtype, m: int):
    h, inter = 96, 256
    mod = _make_sc_module(h, inter, device=device, dtype=dtype)
    torch.manual_seed(10 + m)
    inp = torch.randn(m, h, device=device, dtype=dtype)
    soft = torch.randn(m, h, device=device, dtype=torch.float32)
    inp_orig, soft_orig = inp.clone(), soft.clone()

    out = mod(inp, soft)
    ref = _reference_sc(mod, inp_orig, soft_orig)
    atol, rtol = _ATOL_RTOL[dtype]
    assert torch.equal(inp, inp_orig)
    assert torch.equal(soft, soft_orig)
    assert out.shape == ref.shape and out.dtype == ref.dtype
    torch.testing.assert_close(out, ref, atol=atol, rtol=rtol)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_self_conditioning_compile_dynamic_and_eager(dtype: torch.dtype):
    h, inter = 128, 512
    vcfg_compile = VllmConfig(compilation_config=CompilationConfig(custom_ops=["none"]))
    atol, rtol = _ATOL_RTOL[dtype]
    with (
        set_current_vllm_config(vcfg_compile),
        vcfg_compile.kernel_config.ir_op_priority.set_priority(),
    ):
        mod = _make_sc_module(h, inter, device="cuda", dtype=dtype, seed=3)
        torch._dynamo.utils.counters.clear()
        for m in (64, 16):
            inp = torch.randn(m, h, device="cuda", dtype=dtype)
            soft = torch.randn(m, h, device="cuda", dtype=torch.float32)
            torch.testing.assert_close(
                mod(inp, soft), _reference_sc(mod, inp, soft), atol=atol, rtol=rtol
            )
        frames_after_warmup = torch._dynamo.utils.counters["frames"]["ok"]
        for m in (32, 128, 256):
            inp = torch.randn(m, h, device="cuda", dtype=dtype)
            soft = torch.randn(m, h, device="cuda", dtype=torch.float32)
            torch.testing.assert_close(
                mod(inp, soft), _reference_sc(mod, inp, soft), atol=atol, rtol=rtol
            )
        assert torch._dynamo.utils.counters["frames"]["ok"] == frames_after_warmup

    # Enforce-eager mode skips torch.compile and matches reference.
    vcfg_eager = VllmConfig(
        compilation_config=CompilationConfig(mode=CompilationMode.NONE)
    )
    with (
        set_current_vllm_config(vcfg_eager),
        vcfg_eager.kernel_config.ir_op_priority.set_priority(),
    ):
        mod_eager = _make_sc_module(h, inter, device="cuda", dtype=dtype, seed=4)
        inp = torch.randn(32, h, device="cuda", dtype=dtype)
        soft = torch.randn(32, h, device="cuda", dtype=torch.float32)
        torch.testing.assert_close(
            mod_eager(inp, soft),
            _reference_sc(mod_eager, inp, soft),
            atol=atol,
            rtol=rtol,
        )


@requires_cuda
def test_self_conditioning_batch_invariant(monkeypatch: pytest.MonkeyPatch):
    h, inter = 64, 128
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    vcfg = VllmConfig(compilation_config=CompilationConfig(custom_ops=["all"]))
    with set_current_vllm_config(vcfg):
        mod = _make_sc_module(h, inter, device="cuda", dtype=torch.bfloat16, seed=19)
        assert mod._run == mod._forward_impl
        inp = torch.randn(16, h, device="cuda", dtype=torch.bfloat16)
        soft = torch.randn(16, h, device="cuda", dtype=torch.float32)
        torch.testing.assert_close(
            mod(inp, soft), _reference_sc(mod, inp, soft), atol=2e-2, rtol=2e-2
        )


@pytest.mark.parametrize("device", _devices())
def test_self_conditioning_non_contiguous_inputs(device: str):
    h, inter = 64, 256
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    mod = _make_sc_module(h, inter, device=device, dtype=dtype, seed=5)
    torch.manual_seed(6)
    inp_t = torch.randn(h, 32, device=device, dtype=dtype).transpose(0, 1)
    soft_t = torch.randn(h, 32, device=device, dtype=dtype).transpose(0, 1)
    assert inp_t.stride(-1) != 1 and soft_t.stride(-1) != 1

    atol, rtol = _ATOL_RTOL[dtype]
    torch.testing.assert_close(
        mod(inp_t, soft_t), _reference_sc(mod, inp_t, soft_t), atol=atol, rtol=rtol
    )


@pytest.mark.parametrize("device", _devices())
def test_self_conditioning_load_weights_and_inference_mode(device: str):
    h, inter = 32, 64
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    torch.manual_seed(13)
    mod = DiffusionGemmaSelfConditioning(
        hidden_size=h, self_conditioning_size=inter
    ).to(device=device, dtype=dtype)
    mod.eval().requires_grad_(False)

    pre_w = torch.randn(h, device=device, dtype=dtype) * 0.5 + 1.0
    gate_w = torch.randn(inter, h, device=device, dtype=dtype) * 0.05
    up_w = torch.randn(inter, h, device=device, dtype=dtype) * 0.05
    down_w = torch.randn(h, inter, device=device, dtype=dtype) * 0.05

    loaded = _load_sc_weights(
        mod,
        [
            ("model.decoder.self_conditioning.pre_norm.weight", pre_w),
            ("model.decoder.self_conditioning.gate_proj.weight", gate_w),
            ("model.decoder.self_conditioning.up_proj.weight", up_w),
            ("model.decoder.self_conditioning.down_proj.weight", down_w),
        ],
    )
    assert loaded == {
        "self_conditioning.pre_norm.weight",
        "self_conditioning.gate_up_proj.weight",
        "self_conditioning.down_proj.weight",
    }
    gate_up_w = mod.gate_up_proj.weight
    assert isinstance(gate_up_w, torch.Tensor)
    torch.testing.assert_close(gate_up_w[:inter], gate_w)
    torch.testing.assert_close(gate_up_w[inter:], up_w)

    # Pre-fused gate_up_proj loads cleanly via the same mapper, while backbone
    # MLP gate_proj weights stay unstacked for Gemma4Model.
    fused_w = torch.cat([gate_w * 2.0, up_w * 3.0], dim=0)
    mod_fused = DiffusionGemmaSelfConditioning(
        hidden_size=h, self_conditioning_size=inter
    ).to(device=device, dtype=dtype)
    _load_sc_weights(
        mod_fused,
        [("model.decoder.self_conditioning.gate_up_proj.weight", fused_w)],
    )
    assert isinstance(mod_fused.gate_up_proj.weight, torch.Tensor)
    torch.testing.assert_close(mod_fused.gate_up_proj.weight, fused_w)
    mapped_backbone = list(
        DiffusionGemmaForConditionalGeneration.hf_to_vllm_mapper.apply(
            [("model.decoder.layers.0.mlp.gate_proj.weight", torch.empty(1))]
        )
    )
    assert mapped_backbone[0][0] == "model.layers.0.mlp.gate_proj.weight"
    assert getattr(mapped_backbone[0][1], "shard_id", None) is None

    inp = torch.randn(8, h, device=device, dtype=dtype)
    soft = torch.randn(8, h, device=device, dtype=dtype)
    atol, rtol = _ATOL_RTOL[dtype]
    with torch.inference_mode():
        torch.testing.assert_close(
            mod(inp, soft), _reference_sc(mod, inp, soft), atol=atol, rtol=rtol
        )

    mod.to(dtype=torch.float32)
    inp32, soft32 = inp.float(), soft.float()
    torch.testing.assert_close(
        mod(inp32, soft32), _reference_sc(mod, inp32, soft32), atol=1e-4, rtol=1e-4
    )


@pytest.mark.parametrize("device", _devices())
def test_self_conditioning_autograd(device: str):
    if device == "cuda" and current_platform.is_rocm():
        pytest.skip("vllm::rocm_unquantized_gemm has no autograd backward kernel")
    h, inter = 16, 32
    mod = _make_sc_module(
        h, inter, device=device, dtype=torch.float32, seed=15, requires_grad=True
    )
    inp = torch.randn(4, h, device=device, dtype=torch.float32, requires_grad=True)
    soft = torch.randn(4, h, device=device, dtype=torch.float32, requires_grad=True)
    with torch.enable_grad():
        mod(inp, soft).sum().backward()
    assert inp.grad is not None and soft.grad is not None
    assert mod.gate_up_proj.weight.grad is not None
    assert mod.down_proj.weight.grad is not None


@pytest.mark.parametrize("device", _devices())
def test_apply_self_conditioning_batch_paths(device: str):
    h, inter, cl, max_reqs, total_tokens = 64, 128, 16, 6, 160
    dtype = torch.bfloat16
    sc_mod = _make_sc_module(h, inter, device=device, dtype=dtype, seed=21)

    torch.manual_seed(22)
    base_inp = torch.randn(total_tokens, h, device=device, dtype=dtype)
    sc_embeds = torch.randn(max_reqs, cl, h, device=device, dtype=torch.float32)

    def _run_ref(
        decode_slots: list[int],
        decode_idx: list[int],
        query_start_loc: list[int],
    ) -> torch.Tensor:
        out = base_inp.clone()
        for slot, idx in zip(decode_slots, decode_idx):
            s, e = query_start_loc[idx], query_start_loc[idx + 1]
            out[s:e] = sc_mod(out[s:e], sc_embeds[slot, : e - s])
        return out

    cases = [
        ([], [], [0, 10]),
        ([3], [1], [0, 15, 15 + cl - 5]),
        ([1, 2, 3], [1, 2, 3], [0, 10, 10 + cl, 10 + 2 * cl, 10 + 3 * cl]),
        ([4, 0, 2], [1, 2, 3], [0, 10, 10 + cl, 10 + 2 * cl, 10 + 3 * cl]),
        ([4, 0, 2], [1, 2, 3], [0, 10, 10 + cl, 10 + cl + 7, 10 + 2 * cl + 7]),
        ([5, 1], [1, 3], [0, 20, 20 + cl, 20 + cl + 12, 20 + 2 * cl + 5]),
    ]
    for slots, idxs, qsl in cases:
        inp = base_inp.clone()
        _apply_self_conditioning(
            sc_mod,
            np.array(slots, dtype=np.int64),
            np.array(idxs, dtype=np.int64),
            np.array(qsl, dtype=np.int32),
            inp,
            sc_embeds,
        )
        torch.testing.assert_close(
            inp, _run_ref(slots, idxs, qsl), atol=2e-2, rtol=2e-2
        )


@pytest.mark.parametrize("device", _devices())
def test_apply_self_conditioning_oversized_span_guard(device: str):
    h, cl = 16, 8
    sc_mod = _make_sc_module(h, 32, device=device, dtype=torch.float32, seed=29)
    inp = torch.randn(40, h, device=device, dtype=torch.float32)
    before = inp.clone()
    sc_embeds = torch.randn(4, cl, h, device=device, dtype=torch.float32)

    for slots, idxs, qsl in [
        ([0], [0], [0, cl + 3]),
        ([0, 1], [0, 1], [0, cl + 4, 2 * cl]),
    ]:
        with pytest.raises(RuntimeError, match="canvas length"):
            _apply_self_conditioning(
                sc_mod,
                np.array(slots, dtype=np.int64),
                np.array(idxs, dtype=np.int64),
                np.array(qsl, dtype=np.int32),
                inp,
                sc_embeds,
            )
        assert torch.equal(inp, before)


@requires_cuda
def test_apply_self_conditioning_no_gpu_sync():
    h, inter, cl, max_reqs = 64, 128, 32, 6
    sc_mod = _make_sc_module(h, inter, device="cuda", dtype=torch.bfloat16, seed=31)
    inp = torch.randn(200, h, device="cuda", dtype=torch.bfloat16)
    sc_embeds = torch.randn(max_reqs, cl, h, device="cuda", dtype=torch.float32)

    batches = [
        (
            np.array([4, 0, 2], dtype=np.int64),
            np.array([1, 2, 3], dtype=np.int64),
            np.array([0, 10, 10 + cl, 10 + 2 * cl, 10 + 3 * cl], dtype=np.int32),
        ),
        (
            np.array([4, 0, 2], dtype=np.int64),
            np.array([1, 2, 3], dtype=np.int64),
            np.array([0, 10, 10 + cl, 10 + cl + 12, 10 + 2 * cl + 12], dtype=np.int32),
        ),
        (
            np.array([5, 1], dtype=np.int64),
            np.array([1, 3], dtype=np.int64),
            np.array([0, 20, 20 + cl, 20 + cl + 12, 20 + 2 * cl + 5], dtype=np.int32),
        ),
    ]
    with torch.inference_mode():
        for slots, idxs, qsl in batches:
            _apply_self_conditioning(sc_mod, slots, idxs, qsl, inp, sc_embeds)

        prev_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for slots, idxs, qsl in batches:
                _apply_self_conditioning(sc_mod, slots, idxs, qsl, inp, sc_embeds)
        finally:
            torch.cuda.set_sync_debug_mode(prev_mode)
