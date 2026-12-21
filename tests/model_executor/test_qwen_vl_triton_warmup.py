# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.warmup.qwen_vl_triton_warmup import (
    _warm_mrope,
    _warm_vision,
)


def test_vision_warmup_calls_only_position_and_rotary_paths() -> None:
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer

    calls: list[tuple[str, object]] = []

    class FakeAttention:
        num_attention_heads_per_partition = 4
        hidden_size_per_attention_head = 8

        def _apply_qk_rotary_emb(self, qkv, cos, sin):
            calls.append(("rotary", (qkv.shape, qkv.stride())))

        def apply_rotary_emb(self, qk, cos, sin):
            raise AssertionError("should dispatch through _apply_qk_rotary_emb")

    class FakeVisual(Qwen3_VisionTransformer):
        spatial_merge_size = 2

        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.blocks = [SimpleNamespace(attn=FakeAttention())]
            self.pos_embed = torch.nn.Embedding(4, 4, device="cpu")

        def fast_pos_embed_interpolate(self, grid_thw):
            calls.append(("position", grid_thw[0]))

        def rot_pos_emb(self, grid_thw):
            _, h, w = grid_thw[0]
            shape = (h * w, 4)
            return torch.empty(shape), torch.empty(shape)

        def forward(self, *args, **kwargs):
            raise AssertionError("vision warmup must not run the full tower")

    model = torch.nn.Module()
    model.visual = FakeVisual()
    _warm_vision(model, torch.device("cpu"))

    grids = [(1, 16, 16), (1, 16, 2), (1, 2, 16), (1, 2, 2)]
    assert [value for name, value in calls if name == "position"] == [
        list(grid) for grid in grids
    ]
    assert [value for name, value in calls if name == "rotary"] == [
        (torch.Size((1, h * w, 3, 4, 8)), (96, 96, 32, 8, 1)) for _, h, w in grids
    ]

    # CPU offloading leaves tower weights off the accelerator, so the Triton
    # paths must not be launched on host pointers.
    calls.clear()
    _warm_vision(model, torch.device("cuda"))
    assert calls == []


def test_vision_warmup_fused_rope_dispatch_and_layout(monkeypatch) -> None:
    """Verify _warm_vision dispatches fused_vit_neox_rope on CUDA with runtime strides
    and falls back to apply_rotary_emb when Triton is disabled."""
    import einops

    from vllm.model_executor.models import qwen2_5_vl
    from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VisionAttention
    from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer

    num_heads, head_size = 4, 72
    fused_calls: list[
        tuple[torch.Size, tuple[int, ...], torch.Size, tuple[int, ...]]
    ] = []
    fallback_calls: list[torch.Size] = []

    class StubAttention(Qwen2_5_VisionAttention):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.num_attention_heads_per_partition = num_heads
            self.hidden_size_per_attention_head = head_size

        def qkv(self, *args, **kwargs):
            raise AssertionError("vision warmup must not run QKV projection")

        def apply_rotary_emb(self, qk, cos, sin):
            fallback_calls.append(qk.shape)
            return qk

    class StubVisual(Qwen3_VisionTransformer):
        spatial_merge_size = 2

        def __init__(self, device: torch.device) -> None:
            torch.nn.Module.__init__(self)
            self.blocks = [SimpleNamespace(attn=StubAttention())]
            self.pos_embed = torch.nn.Embedding(4, 4, device=device)

        def fast_pos_embed_interpolate(self, grid_thw):
            pass

        def rot_pos_emb(self, grid_thw):
            _, h, w = grid_thw[0]
            shape = (h * w, head_size // 2)
            return (
                torch.empty(shape, device=self.pos_embed.weight.device),
                torch.empty(shape, device=self.pos_embed.weight.device),
            )

        def forward(self, *args, **kwargs):
            raise AssertionError("vision warmup must not run the full tower")

    # 1. Fallback path on CPU (non-CUDA) invokes apply_rotary_emb
    cpu_model = torch.nn.Module()
    cpu_model.visual = StubVisual(torch.device("cpu"))
    _warm_vision(cpu_model, torch.device("cpu"))
    grids = [(1, 16, 16), (1, 16, 2), (1, 2, 16), (1, 2, 2)]
    assert fallback_calls == [
        torch.Size((2, h * w, num_heads, head_size)) for _, h, w in grids
    ]

    # 2. CUDA fused path invokes fused_vit_neox_rope with runtime Q/K layout
    if not torch.cuda.is_available():
        return

    from vllm.kernels.triton import fused_vit_rope

    def spy_fused(xq, xk, cos, sin):
        fused_calls.append((xq.shape, xq.stride(), xk.shape, xk.stride()))
        return torch.empty_like(xq), torch.empty_like(xk)

    monkeypatch.setattr(fused_vit_rope, "fused_vit_neox_rope", spy_fused)
    cuda_model = torch.nn.Module()
    cuda_model.visual = StubVisual(torch.device("cuda"))
    _warm_vision(cuda_model, torch.device("cuda"))

    assert len(fused_calls) == len(grids)
    for (_, h, w), (qs, qst, ks, kst) in zip(grids, fused_calls):
        seq_len = h * w
        # Compare against exact runtime layout from Qwen2_5_VisionAttention.forward
        rt_x = torch.empty((seq_len, 1, 3 * num_heads * head_size), device="cuda")
        rt_qkv = einops.rearrange(
            rt_x,
            "s b (three head head_dim) -> b s three head head_dim",
            three=3,
            head=num_heads,
        )
        assert qs == rt_qkv[:, :, 0].shape and qst == rt_qkv[:, :, 0].stride()
        assert ks == rt_qkv[:, :, 1].shape and kst == rt_qkv[:, :, 1].stride()

    # 3. With HAS_TRITON=False on CUDA, cleanly falls back to apply_rotary_emb
    fallback_calls.clear()
    fused_calls.clear()
    monkeypatch.setattr(qwen2_5_vl, "HAS_TRITON", False)
    _warm_vision(cuda_model, torch.device("cuda"))
    assert fused_calls == []
    assert fallback_calls == [
        torch.Size((2, h * w, num_heads, head_size)) for _, h, w in grids
    ]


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
