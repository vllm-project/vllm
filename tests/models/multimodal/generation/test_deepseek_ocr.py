# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Guard tests for DeepSeek-OCR _encode_local_features.

_encode_local_features must skip processing only for an empty-element
patches tensor, not for a zero-sum one.

Regression for #64075: the old guard `torch.sum(patches).item() == 0`
returned None for a 1536x768 half-white/half-black image whose two
normalised crop patches cancel to sum==0, causing a shape mismatch in
_merge_multimodal_embeddings and a fatal EngineCore crash.

The correct guard is `patches.numel() == 0`.
"""

import pytest
import torch
from transformers import CLIPVisionConfig

from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    finalize_model_weights,
)
from vllm.model_executor.models.deepencoder import (
    DeepCLIPVisionEmbeddings,
    ImageEncoderViT,
)
from vllm.model_executor.models.deepseek_ocr import DeepseekOCRForCausalLM
from vllm.model_executor.models.deepseek_ocr2 import DeepseekOCR2ForCausalLM
from vllm.model_executor.models.step3_vl import Step3VisionEmbeddings
from vllm.model_executor.models.step3_vl import get_abs_pos as step3_get_abs_pos
from vllm.model_executor.models.vision import (
    InterpolatedPosEmbedCache,
    _interpolate_2d_abs_pos_native,
    _interpolate_cls_abs_pos_native,
    interpolate_2d_abs_pos,
    interpolate_cls_abs_pos,
)
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.step3_vl import Step3VisionEncoderConfig
from vllm.triton_utils import HAS_TRITON


class TestDeepseekOCREncodeLocalFeaturesGuard:
    def test_ocr2_empty_patches_returns_none(self):
        """Zero-element tensor → skip local encoding (non-tiled image)."""
        empty = torch.empty(0, 3, 224, 224)
        assert DeepseekOCR2ForCausalLM._encode_local_features(None, empty) is None

    def test_ocr2_zero_sum_patches_enters_model_body(self):
        """Non-empty patches that happen to sum to zero must NOT return None.

        The method will raise AttributeError when it tries to call
        self.sam_model on a None self – that is the expected outcome here
        because it proves the guard was passed, not that encoding succeeded.
        The real crash was a shape-mismatch ValueError that killed EngineCore.
        """
        # Two patches that cancel: white (1.0) + black (-1.0) after Normalize.
        wb = torch.cat([torch.ones(1, 3, 4, 4), -torch.ones(1, 3, 4, 4)])
        assert wb.numel() > 0
        assert wb.sum().item() == 0.0
        with pytest.raises(AttributeError):
            DeepseekOCR2ForCausalLM._encode_local_features(None, wb)

    def test_ocr1_empty_patches_returns_none(self):
        """OCR-1: zero-element tensor → skip local encoding."""
        empty = torch.empty(0, 3, 224, 224)
        crop_shape = torch.tensor([0, 0])
        assert (
            DeepseekOCRForCausalLM._encode_local_features(None, empty, crop_shape)
            is None
        )

    def test_ocr1_zero_sum_patches_enters_model_body(self):
        """OCR-1: non-empty zero-sum patches must pass the guard."""
        wb = torch.cat([torch.ones(1, 3, 4, 4), -torch.ones(1, 3, 4, 4)])
        crop_shape = torch.tensor([1, 2])
        with pytest.raises(AttributeError):
            DeepseekOCRForCausalLM._encode_local_features(None, wb, crop_shape)


def _make_small_sam() -> ImageEncoderViT:
    sam = ImageEncoderViT(
        img_size=64,
        patch_size=8,
        embed_dim=16,
        depth=1,
        num_heads=2,
        out_chans=8,
        use_abs_pos=True,
    ).eval()
    assert sam.pos_embed is not None
    with torch.no_grad():
        sam.pos_embed.copy_(torch.randn_like(sam.pos_embed))
    return sam


@pytest.mark.core_model
@pytest.mark.usefixtures("default_vllm_config")
class TestAbsPosEmbedCache:
    def test_sam_cache_hit_and_bit_exact(self):
        sam = _make_small_sam()
        assert sam.pos_embed is not None
        expected = ImageEncoderViT._interpolate_abs_pos(sam.pos_embed, 6)

        with torch.inference_mode():
            out1 = sam.get_abs_pos(sam.pos_embed, 6)
            out2 = sam.get_abs_pos(sam.pos_embed, 6)

        assert torch.equal(out1, expected)
        assert out1 is out2
        assert out1.is_contiguous()

        # Non-member tensor bypasses instance cache.
        other = torch.randn_like(sam.pos_embed)
        other_out = sam.get_abs_pos(other, 6)
        assert other_out is not out1
        assert torch.equal(other_out, ImageEncoderViT._interpolate_abs_pos(other, 6))

    def test_sam_refresh_in_place_after_default_weight_loader(self):
        """`default_weight_loader` writes via `.data.copy_` (no `_version` bump),
        so `finalize_model_weights` must refresh cached entries in place while
        preserving `data_ptr()` for captured encoder CUDA/NPU graphs."""
        sam = _make_small_sam()
        assert sam.pos_embed is not None

        with torch.inference_mode():
            before = sam.get_abs_pos(sam.pos_embed, 6)
        cached_ptr = before.data_ptr()

        new_weight = torch.randn_like(sam.pos_embed) + 5.0
        default_weight_loader(sam.pos_embed, new_weight)
        finalize_model_weights(sam)

        expected = ImageEncoderViT._interpolate_abs_pos(sam.pos_embed, 6)
        with torch.inference_mode():
            after = sam.get_abs_pos(sam.pos_embed, 6)

        assert torch.equal(after, expected)
        assert after.data_ptr() == cached_ptr

    def test_sam_invalidates_on_copy_and_param_replacement(self):
        sam = _make_small_sam()
        assert sam.pos_embed is not None

        with torch.inference_mode():
            first = sam.get_abs_pos(sam.pos_embed, 6)
        first_ptr = first.data_ptr()

        with torch.no_grad():
            sam.pos_embed.copy_(torch.randn_like(sam.pos_embed) + 3.0)
        with torch.inference_mode():
            second = sam.get_abs_pos(sam.pos_embed, 6)
        assert torch.equal(
            second, ImageEncoderViT._interpolate_abs_pos(sam.pos_embed, 6)
        )
        assert second.data_ptr() == first_ptr

        sam.pos_embed = torch.nn.Parameter(
            torch.randn_like(sam.pos_embed) - 3.0, requires_grad=False
        )
        with torch.inference_mode():
            third = sam.get_abs_pos(sam.pos_embed, 6)
        assert torch.equal(
            third, ImageEncoderViT._interpolate_abs_pos(sam.pos_embed, 6)
        )

    def test_sam_cache_bounded_by_preallocated_buffer(self):
        sam = _make_small_sam()
        assert sam.pos_embed is not None
        # Size 4 has 4*4*16*4 = 1024 bytes; cap buffer at 3000 bytes so size 4
        # and size 5 (1600 bytes) fit in the pre-allocated buffer while larger
        # entries are skipped without evicting live slots.
        sam._abs_pos_cache = InterpolatedPosEmbedCache(max_bytes=3000)
        buf = sam._abs_pos_cache._buffer
        buf_start = buf.data_ptr()
        buf_end = buf_start + buf.numel()

        # Pre-allocated buffer must be non-persistent (absent from state_dict).
        assert "_abs_pos_cache._buffer" not in sam.state_dict()

        with torch.inference_mode():
            pinned = sam.get_abs_pos(sam.pos_embed, 4)
            for size in range(5, 12):
                if size == sam.pos_embed.size(1):
                    continue
                out = sam.get_abs_pos(sam.pos_embed, size)
                assert torch.equal(
                    out, ImageEncoderViT._interpolate_abs_pos(sam.pos_embed, size)
                )
            again = sam.get_abs_pos(sam.pos_embed, 4)

        assert buf_start <= pinned.data_ptr() < buf_end
        assert sam._abs_pos_cache._offset <= buf.numel()
        assert again is pinned

    def test_deepclip_and_step3_embeddings_cache_and_reload(self):
        clip_cfg = CLIPVisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_hidden_layers=1,
            image_size=32,
            patch_size=8,
        )
        clip_emb = DeepCLIPVisionEmbeddings(clip_cfg).eval()
        step3_cfg = Step3VisionEncoderConfig(
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_hidden_layers=1,
            image_size=32,
            patch_size=8,
        )
        step3_emb = Step3VisionEmbeddings(step3_cfg).eval()

        for module, tgt_arg, tgt_grid in [
            (clip_emb, 3 * 3 + 1, 3),
            (step3_emb, 3 * 3, 3),
        ]:
            torch.nn.init.constant_(module.patch_embedding.weight, 0.01)
            if module.patch_embedding.bias is not None:
                torch.nn.init.zeros_(module.patch_embedding.bias)

            expected = interpolate_cls_abs_pos(
                module.position_embedding(module.position_ids), tgt_grid
            )
            with torch.inference_mode():
                out1 = module._get_pos_embed(tgt_arg)
                out2 = module._get_pos_embed(tgt_arg)
            assert torch.equal(out1, expected)
            assert out1 is out2
            cached_ptr = out1.data_ptr()

            new_w = torch.randn_like(module.position_embedding.weight) + 2.0
            default_weight_loader(module.position_embedding.weight, new_w)
            finalize_model_weights(module)

            expected_new = interpolate_cls_abs_pos(
                module.position_embedding(module.position_ids), tgt_grid
            )
            with torch.inference_mode():
                out3 = module._get_pos_embed(tgt_arg)
            assert torch.equal(out3, expected_new)
            assert out3.data_ptr() == cached_ptr

            # Compare full cached forward against an uncached reference forward
            # using the original get_abs_pos path on the exact same weights.
            pixel_values = torch.randn(2, 3, 24, 24)
            with torch.inference_mode():
                cached_out = module(pixel_values)
                patch_embeds = module.patch_embedding(pixel_values)
                patch_embeds = patch_embeds.flatten(2).transpose(1, 2)
                class_embeds = module.class_embedding.expand(
                    pixel_values.shape[0], 1, -1
                )
                ref_embeds = torch.cat([class_embeds, patch_embeds], dim=1)
                pos_full = module.position_embedding(module.position_ids)
                if isinstance(module, DeepCLIPVisionEmbeddings):
                    ref_out = ref_embeds + module.get_abs_pos(
                        pos_full, ref_embeds.size(1)
                    )
                else:
                    ref_out = ref_embeds + step3_get_abs_pos(
                        pos_full, patch_embeds.size(1)
                    )
                    ref_out = torch.cat(
                        [
                            ref_out[:, 0, :]
                            .unsqueeze(1)
                            .repeat(1, module.pad_tp_size - 1, 1),
                            ref_out,
                        ],
                        dim=1,
                    )
            assert torch.equal(cached_out, ref_out)

    def test_cold_cache_capture_does_not_populate_cache(self, monkeypatch):
        sam = _make_small_sam()
        assert sam.pos_embed is not None
        assert sam._abs_pos_cache is not None
        expected = ImageEncoderViT._interpolate_abs_pos(sam.pos_embed, 6)

        monkeypatch.setattr(
            current_platform, "is_current_stream_capturing", lambda: True
        )
        with torch.inference_mode():
            out = sam.get_abs_pos(sam.pos_embed, 6)

        assert torch.equal(out, expected)
        assert len(sam._abs_pos_cache._entries) == 0
        assert sam._abs_pos_cache._offset == 0

    def test_torch_compile_bypasses_cache(self):
        sam = _make_small_sam()
        assert sam.pos_embed is not None
        assert sam._abs_pos_cache is not None

        compiled = torch.compile(sam.get_abs_pos, backend="eager")
        with torch.inference_mode():
            out = compiled(sam.pos_embed, 6)

        assert len(sam._abs_pos_cache._entries) == 0
        assert torch.equal(out, ImageEncoderViT._interpolate_abs_pos(sam.pos_embed, 6))

    def test_sam_use_abs_pos_false_skips_cache_allocation(self):
        sam = ImageEncoderViT(
            img_size=64,
            patch_size=8,
            embed_dim=16,
            depth=1,
            num_heads=2,
            out_chans=8,
            use_abs_pos=False,
        ).eval()
        assert sam.pos_embed is None
        assert sam._abs_pos_cache is None

    def test_cache_refresh_inside_inference_mode(self):
        sam = _make_small_sam()
        assert sam.pos_embed is not None

        with torch.inference_mode():
            before = sam.get_abs_pos(sam.pos_embed, 6)
            cached_ptr = before.data_ptr()

            new_weight = torch.randn_like(sam.pos_embed) + 4.0
            default_weight_loader(sam.pos_embed, new_weight)
            finalize_model_weights(sam)
            after = sam.get_abs_pos(sam.pos_embed, 6)

        assert after.data_ptr() == cached_ptr
        assert torch.equal(
            after, ImageEncoderViT._interpolate_abs_pos(sam.pos_embed, 6)
        )

    def test_cache_reclaims_offset_on_dtype_and_shape_invalidation(self):
        cache = InterpolatedPosEmbedCache(max_bytes=4096)
        weight = torch.randn(1, 17, 16, dtype=torch.float32)

        with torch.inference_mode():
            _ = cache.get_or_compute(weight, 3, interpolate_cls_abs_pos)
        assert cache._offset > 0
        assert len(cache._entries) == 1

        # Casting weight dtype leaves the uint8 buffer untouched; refresh must
        # drop stale dtype entries and reclaim the buffer offset.
        weight_bf16 = weight.to(torch.bfloat16)
        cache.refresh(weight_bf16, interpolate_cls_abs_pos)
        assert len(cache._entries) == 0
        assert cache._offset == 0

        # Shape mismatch on the sole entry should also reclaim the offset before
        # allocating the replacement slot.
        with torch.inference_mode():
            first = cache.get_or_compute(weight_bf16, 3, interpolate_cls_abs_pos)
        first_offset = cache._offset
        wider_weight = torch.randn(1, 17, 32, dtype=torch.bfloat16)
        with torch.inference_mode():
            second = cache.get_or_compute(wider_weight, 3, interpolate_cls_abs_pos)
        assert second.shape == (1, 10, 32)
        assert second.data_ptr() == first.data_ptr()
        assert cache._offset == second.nbytes
        assert cache._offset > first_offset

    def test_cache_negative_max_bytes_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            InterpolatedPosEmbedCache(max_bytes=-1)


@pytest.mark.core_model
class TestBicubicPosEmbedTriton:
    @pytest.mark.skipif(
        not (HAS_TRITON and torch.cuda.is_available()),
        reason="CUDA + Triton required",
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @pytest.mark.parametrize(
        ("src_grid", "tgt_grid", "dim", "input_2d"),
        [
            (16, 8, 1024, False),
            (16, 10, 1024, True),
            (16, 20, 1024, False),
            (16, 16, 1024, False),
            (52, 36, 1792, True),
            (52, 64, 1792, False),
            (64, 8, 768, False),
            (16, 1, 256, False),
            (1, 4, 256, False),
            (16, 10, 777, False),
        ],
    )
    def test_interpolate_cls_abs_pos_matches_native(
        self,
        src_grid: int,
        tgt_grid: int,
        dim: int,
        input_2d: bool,
        dtype: torch.dtype,
    ):
        torch.manual_seed(0)
        shape = (
            (src_grid * src_grid + 1, dim)
            if input_2d
            else (
                1,
                src_grid * src_grid + 1,
                dim,
            )
        )
        abs_pos = torch.randn(shape, device="cuda", dtype=dtype)

        with torch.inference_mode():
            actual = interpolate_cls_abs_pos(abs_pos, tgt_grid)
            expected = _interpolate_cls_abs_pos_native(abs_pos, tgt_grid)

        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert torch.equal(actual[:, :1], expected[:, :1])
        atol = {torch.float32: 5e-5, torch.float16: 2e-3, torch.bfloat16: 1e-2}[dtype]
        rtol = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 1e-2}[dtype]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    @pytest.mark.skipif(
        not (HAS_TRITON and torch.cuda.is_available()),
        reason="CUDA + Triton required",
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize(
        ("src_grid", "tgt_grid", "dim"),
        [
            (64, 40, 768),
            (64, 48, 768),
            (64, 80, 768),
            (64, 64, 768),
            (16, 10, 333),
        ],
    )
    def test_interpolate_2d_abs_pos_matches_native(
        self,
        src_grid: int,
        tgt_grid: int,
        dim: int,
        dtype: torch.dtype,
    ):
        torch.manual_seed(0)
        abs_pos = torch.randn(1, src_grid, src_grid, dim, device="cuda", dtype=dtype)

        with torch.inference_mode():
            actual = interpolate_2d_abs_pos(abs_pos, tgt_grid)
            expected = _interpolate_2d_abs_pos_native(abs_pos, tgt_grid)

        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        atol = {torch.float32: 5e-5, torch.bfloat16: 1e-2}[dtype]
        rtol = {torch.float32: 1e-5, torch.bfloat16: 1e-2}[dtype]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    @pytest.mark.skipif(
        not (HAS_TRITON and torch.cuda.is_available()),
        reason="CUDA + Triton required",
    )
    def test_offset_view_and_non_contiguous_inputs(self):
        torch.manual_seed(0)
        # Offset slice with odd row/channel count to exercise unaligned pointers.
        backing = torch.randn(1, 270, 515, device="cuda", dtype=torch.bfloat16)
        offset_view = backing[:, 3 : 3 + 16 * 16 + 1, 2:513]
        assert not offset_view.is_contiguous()

        with torch.inference_mode():
            actual = interpolate_cls_abs_pos(offset_view, 10)
            expected = _interpolate_cls_abs_pos_native(offset_view, 10)
        assert torch.equal(actual[:, :1], expected[:, :1])
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)

        # Non-contiguous last dim via transpose.
        transposed = torch.randn(512, 257, device="cuda", dtype=torch.bfloat16).t()
        assert transposed.stride(-1) != 1
        with torch.inference_mode():
            actual_t = interpolate_cls_abs_pos(transposed, 10)
            expected_t = _interpolate_cls_abs_pos_native(transposed, 10)
        assert torch.equal(actual_t[:, :1], expected_t[:, :1])
        torch.testing.assert_close(actual_t, expected_t, atol=1e-2, rtol=1e-2)

    def test_cpu_and_autograd_fallback(self):
        torch.manual_seed(0)
        cpu_pos = torch.randn(1, 16 * 16 + 1, 64, dtype=torch.float32)
        out_cpu = interpolate_cls_abs_pos(cpu_pos, 10)
        ref_cpu = _interpolate_cls_abs_pos_native(cpu_pos, 10)
        assert torch.equal(out_cpu, ref_cpu)

        if torch.cuda.is_available():
            gpu_pos = cpu_pos.cuda().requires_grad_(True)
            gpu_ref = cpu_pos.cuda().requires_grad_(True)
            out_grad = interpolate_cls_abs_pos(gpu_pos, 10)
            ref_grad = _interpolate_cls_abs_pos_native(gpu_ref, 10)
            out_grad.sum().backward()
            ref_grad.sum().backward()
            assert gpu_pos.grad is not None and gpu_ref.grad is not None
            torch.testing.assert_close(gpu_pos.grad, gpu_ref.grad, atol=1e-5, rtol=1e-5)

    @pytest.mark.skipif(
        not (HAS_TRITON and torch.cuda.is_available()),
        reason="CUDA + Triton required",
    )
    def test_torch_compile_fullgraph(self):
        torch.manual_seed(0)
        compiled_cls = torch.compile(
            interpolate_cls_abs_pos, fullgraph=True, dynamic=True
        )
        for src_grid, tgt_grid, dim in [
            (16, 10, 1024),
            (52, 36, 1792),
            (16, 8, 777),
        ]:
            cls_pos = torch.randn(
                1, src_grid * src_grid + 1, dim, device="cuda", dtype=torch.bfloat16
            )
            with torch.inference_mode():
                out_cls = compiled_cls(cls_pos, tgt_grid)
                ref_cls = _interpolate_cls_abs_pos_native(cls_pos, tgt_grid)
            assert torch.equal(out_cls[:, :1], ref_cls[:, :1])
            torch.testing.assert_close(out_cls, ref_cls, atol=1e-2, rtol=1e-2)

        compiled_2d = torch.compile(
            interpolate_2d_abs_pos, fullgraph=True, dynamic=True
        )
        for src_grid, tgt_grid, dim in [(32, 20, 768), (64, 40, 768)]:
            sam_pos = torch.randn(
                1, src_grid, src_grid, dim, device="cuda", dtype=torch.bfloat16
            )
            with torch.inference_mode():
                out_2d = compiled_2d(sam_pos, tgt_grid)
                ref_2d = _interpolate_2d_abs_pos_native(sam_pos, tgt_grid)
            torch.testing.assert_close(out_2d, ref_2d, atol=1e-2, rtol=1e-2)
