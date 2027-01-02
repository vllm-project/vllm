# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from vllm.kernels.triton.vit_quant_fusion import fused_vision_qkv_rope
from vllm.model_executor.warmup.qwen_vl_triton_warmup import (
    _warm_mrope,
    _warm_vision,
)
from vllm.platforms import current_platform


def _fake_vision_model(
    calls: list[tuple[str, object]],
    *,
    device: torch.device,
    rotary_raises: bool = False,
) -> torch.nn.Module:
    from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VisionAttention
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer

    class FakeAttention:
        num_attention_heads_per_partition = 4
        hidden_size_per_attention_head = 8

        def apply_qkv_rope(self, x, cos, sin):
            calls.append(
                (
                    "qkv_rope",
                    (tuple(x.shape), x.is_contiguous(), x.dtype, x.device.type),
                )
            )
            q, k, v = Qwen2_5_VisionAttention.apply_qkv_rope(self, x, cos, sin)
            calls.append(("qkv", (q.shape, k.shape, v.shape)))
            return q, k, v

        def apply_rotary_emb(self, qk, cos, sin):
            calls.append(("rotary", qk.shape))
            if rotary_raises:
                raise AssertionError("fused dispatch must not call apply_rotary_emb")
            return qk

    class FakeVisual(Qwen3_VisionTransformer):
        spatial_merge_size = 2
        dtype = torch.bfloat16

        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.blocks = [SimpleNamespace(attn=FakeAttention())]
            self.pos_embed = torch.nn.Embedding(4, 4, device=device)

        def fast_pos_embed_interpolate(self, grid_thw):
            calls.append(("position", grid_thw[0]))

        def rot_pos_emb(self, grid_thw):
            _, h, w = grid_thw[0]
            shape = (h * w, 4)
            return (
                torch.empty(shape, dtype=self.dtype, device=device),
                torch.empty(shape, dtype=self.dtype, device=device),
            )

        def forward(self, *args, **kwargs):
            raise AssertionError("vision warmup must not run the full tower")

    model = torch.nn.Module()
    model.visual = FakeVisual()
    return model


def test_vision_warmup_calls_only_position_and_rotary_paths() -> None:
    calls: list[tuple[str, object]] = []
    model = _fake_vision_model(calls, device=torch.device("cpu"))
    _warm_vision(model, torch.device("cpu"))

    grids = [(1, 16, 16), (1, 16, 2), (1, 2, 16), (1, 2, 2)]
    assert [value for name, value in calls if name == "position"] == [
        list(grid) for grid in grids
    ]
    assert [value for name, value in calls if name == "qkv_rope"] == [
        ((h * w, 1, 3 * 4 * 8), True, torch.bfloat16, "cpu") for _, h, w in grids
    ]
    # The fused path requires a CUDA input, so the CPU warmup goes through the
    # original rotary path with the same [2, S, H, D] layout.
    assert [value for name, value in calls if name == "rotary"] == [
        torch.Size((2, h * w, 4, 8)) for _, h, w in grids
    ]

    # CPU offloading leaves tower weights off the accelerator, so the Triton
    # paths must not be launched on host pointers.
    calls.clear()
    _warm_vision(model, torch.device("cuda"))
    assert calls == []


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() and torch.cuda.is_available()),
    reason="CUDA is required",
)
@pytest.mark.parametrize("fused_enabled", [True, False])
def test_vision_warmup_dispatches_fused_and_fallback_paths(
    monkeypatch, fused_enabled: bool
) -> None:
    device = torch.device("cuda")
    calls: list[tuple[str, object]] = []
    model = _fake_vision_model(calls, device=device, rotary_raises=fused_enabled)
    monkeypatch.setattr(envs, "VLLM_VIT_FUSED_OPS", fused_enabled)

    _warm_vision(model, device)

    grids = [(1, 16, 16), (1, 16, 2), (1, 2, 16), (1, 2, 2)]
    assert [value for name, value in calls if name == "qkv_rope"] == [
        ((h * w, 1, 3 * 4 * 8), True, torch.bfloat16, "cuda") for _, h, w in grids
    ]
    assert [value for name, value in calls if name == "qkv"] == [
        (
            torch.Size((1, h * w, 4, 8)),
            torch.Size((1, h * w, 4, 8)),
            torch.Size((1, h * w, 4, 8)),
        )
        for _, h, w in grids
    ]
    expected_rotary = (
        [] if fused_enabled else [torch.Size((2, h * w, 4, 8)) for _, h, w in grids]
    )
    assert [value for name, value in calls if name == "rotary"] == expected_rotary


@pytest.mark.skipif(
    not (current_platform.is_cuda_alike() and torch.cuda.is_available()),
    reason="CUDA is required",
)
@pytest.mark.parametrize(
    "variant",
    [
        "eligible",
        "env_off",
        "fp16",
        "non_contiguous",
        "batch_two",
        "cos_tokens",
        "cos_half_dim",
        "cos_dtype",
    ],
)
def test_vision_attention_qkv_rope_gate(monkeypatch, variant: str) -> None:
    from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VisionAttention

    monkeypatch.setattr(envs, "VLLM_VIT_FUSED_OPS", variant != "env_off")
    seq_len = 16
    batch_size = 2 if variant == "batch_two" else 1
    dtype = torch.float16 if variant == "fp16" else torch.bfloat16
    cos_tokens = seq_len - 1 if variant == "cos_tokens" else seq_len
    cos_half = 3 if variant == "cos_half_dim" else 4
    cos_dtype = torch.float16 if variant == "cos_dtype" else dtype
    fused_expected = variant == "eligible"

    width = 2 if variant == "non_contiguous" else 1
    x = torch.randn(seq_len, batch_size, width * 3 * 4 * 8, dtype=dtype, device="cuda")
    if variant == "non_contiguous":
        x = x[..., ::2]
    cos = torch.randn(cos_tokens, cos_half, dtype=cos_dtype, device="cuda")
    sin = torch.randn(cos_tokens, cos_half, dtype=cos_dtype, device="cuda")
    fallback_calls: list[torch.Size] = []

    class FakeAttention:
        num_attention_heads_per_partition = 4
        hidden_size_per_attention_head = 8

        def apply_rotary_emb(self, qk, cos, sin):
            fallback_calls.append(qk.shape)
            if fused_expected:
                raise AssertionError("eligible input must take the fused path")
            return qk

    q, k, v = Qwen2_5_VisionAttention.apply_qkv_rope(FakeAttention(), x, cos, sin)

    expected_shape = torch.Size((batch_size, seq_len, 4, 8))
    assert q.shape == expected_shape
    assert k.shape == expected_shape
    assert v.shape == expected_shape
    if fused_expected:
        assert fallback_calls == []
        ref_q, ref_k = fused_vision_qkv_rope(x, cos, sin, 4)
        torch.testing.assert_close(q, ref_q, atol=0, rtol=0)
        torch.testing.assert_close(k, ref_k, atol=0, rtol=0)
    else:
        assert fallback_calls == [torch.Size((2 * batch_size, seq_len, 4, 8))]


@pytest.mark.parametrize(
    "owners_fused, skipped", [((), False), ((True,), True), ((True, False), False)]
)
def test_mrope_warmup_launches_triton_shapes(owners_fused, skipped) -> None:
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    launched: list[tuple[torch.Size, torch.Size]] = []

    class FakeRope(MRotaryEmbedding):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.head_size = 8
            self.rotary_dim = 8
            self.mrope_section = [2, 3, 3]
            self.mrope_interleaved = False
            self.is_neox_style = True

        def forward(self, positions, query, key):
            launched.append((positions.shape, query.shape))
            return query, key

    class FakeMropeModel(torch.nn.Module):
        supports_mrope = True

        def __init__(self) -> None:
            super().__init__()
            rope = FakeRope()
            if not owners_fused:
                self.rotary_emb = rope
            for i, fused in enumerate(owners_fused):
                owner = torch.nn.Module()
                owner.rotary_emb, owner.use_fused_qk_norm_rope_gate = rope, fused
                self.add_module(f"attn{i}", owner)

        def get_mrope_input_positions(self, input_tokens, mm_features):
            raise AssertionError("warmup must not build live M-RoPE positions")

    runner = SimpleNamespace(
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda parallel_config: 4,
            get_num_kv_heads=lambda parallel_config: 2,
        ),
        parallel_config=object(),
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )
    _warm_mrope(runner, FakeMropeModel())
    expected = [torch.Size((3, n)) for n in (1, 2, 16)]
    assert [shape for shape, _ in launched] == ([] if skipped else expected)


def test_mrope_warmup_skips_models_without_supports_mrope() -> None:
    def fail(*_args, **_kwargs):
        raise AssertionError("M-RoPE warmup must not run without SupportsMRoPE")

    runner = SimpleNamespace(
        model_config=SimpleNamespace(get_num_attention_heads=fail),
        get_model=fail,
    )
    _warm_mrope(runner, torch.nn.Module())
