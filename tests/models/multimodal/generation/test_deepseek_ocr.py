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
import torch.nn.functional as F
from transformers import CLIPVisionConfig

from vllm.config import (
    CompilationConfig,
    CompilationMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.custom_op import op_registry
from vllm.model_executor.layers.interp_pos_embed import InterpolatedPosEmbed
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
from vllm.model_executor.models.vision import interpolate_cls_abs_pos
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
        sam._abs_pos_embed = InterpolatedPosEmbed(max_bytes=3000)
        buf = sam._abs_pos_embed._buffer
        buf_start = buf.data_ptr()
        buf_end = buf_start + buf.numel()

        # Pre-allocated buffer must be non-persistent (absent from state_dict).
        assert "_abs_pos_embed._buffer" not in sam.state_dict()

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
        assert sam._abs_pos_embed._offset <= buf.numel()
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
        assert sam._abs_pos_embed is not None
        expected = ImageEncoderViT._interpolate_abs_pos(sam.pos_embed, 6)

        monkeypatch.setattr(
            current_platform, "is_current_stream_capturing", lambda: True
        )
        with torch.inference_mode():
            out = sam.get_abs_pos(sam.pos_embed, 6)

        assert torch.equal(out, expected)
        assert len(sam._abs_pos_embed._entries) == 0
        assert sam._abs_pos_embed._offset == 0

    def test_torch_compile_bypasses_cache(self):
        sam = _make_small_sam()
        assert sam.pos_embed is not None
        assert sam._abs_pos_embed is not None

        compiled = torch.compile(sam.get_abs_pos, backend="eager")
        with torch.inference_mode():
            out = compiled(sam.pos_embed, 6)

        assert len(sam._abs_pos_embed._entries) == 0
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
        assert sam._abs_pos_embed is None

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
        layer = InterpolatedPosEmbed(num_prefix_tokens=1, max_bytes=4096)
        weight = torch.randn(1, 17, 16, dtype=torch.float32)

        with torch.inference_mode():
            _ = layer(weight, 3)
        assert layer._offset > 0
        assert len(layer._entries) == 1

        # Casting weight dtype leaves the uint8 buffer untouched; refresh must
        # drop stale dtype entries and reclaim the buffer offset.
        weight_bf16 = weight.to(torch.bfloat16)
        layer.refresh(weight_bf16)
        assert len(layer._entries) == 0
        assert layer._offset == 0

        # Shape mismatch on the sole entry should also reclaim the offset before
        # allocating the replacement slot.
        with torch.inference_mode():
            first = layer(weight_bf16, 3)
        first_offset = layer._offset
        wider_weight = torch.randn(1, 17, 32, dtype=torch.bfloat16)
        with torch.inference_mode():
            second = layer(wider_weight, 3)
        assert second.shape == (1, 10, 32)
        assert second.data_ptr() == first.data_ptr()
        assert layer._offset == second.nbytes
        assert layer._offset > first_offset

    def test_generalized_modes_rectangular_and_prefix_tokens(self):
        torch.manual_seed(0)

        # Bilinear, antialias=False, align_corners=True, rectangular src & tgt,
        # and 2 prefix tokens (e.g., CLS + register token).
        layer_rect = InterpolatedPosEmbed(
            mode="bilinear",
            antialias=False,
            align_corners=True,
            num_prefix_tokens=2,
            max_bytes=16384,
        )
        weight = torch.randn(2 + 4 * 6, 16, dtype=torch.float32)
        with torch.inference_mode():
            out1 = layer_rect(weight, (3, 5), src_size=(4, 6))
            out2 = layer_rect(weight, (3, 5), src_size=(4, 6))
            # src == tgt fast path skips cache and returns unsqueezed view.
            same = layer_rect(weight, (4, 6), src_size=(4, 6))

        assert out1 is out2
        assert len(layer_rect._entries) == 1
        assert torch.equal(same, weight.unsqueeze(0))
        ref_patches = (
            F.interpolate(
                weight[2:].view(1, 4, 6, 16).permute(0, 3, 1, 2),
                size=(3, 5),
                mode="bilinear",
                align_corners=True,
                antialias=False,
            )
            .permute(0, 2, 3, 1)
            .reshape(15, 16)
        )
        ref = torch.cat([weight[:2], ref_patches], dim=0).unsqueeze(0)
        assert torch.equal(out1, ref)

        # 2D patches without CLS (num_prefix_tokens=0) + rectangular target.
        layer_no_cls = InterpolatedPosEmbed(
            mode="bicubic",
            antialias=False,
            align_corners=False,
            num_prefix_tokens=0,
            max_bytes=16384,
        )
        weight_no_cls = torch.randn(1, 16, 12, dtype=torch.float32)
        with torch.inference_mode():
            out_no_cls = layer_no_cls(weight_no_cls, (2, 5))
            same_no_cls = layer_no_cls(weight_no_cls, (4, 4))
        assert same_no_cls is weight_no_cls
        assert len(layer_no_cls._entries) == 1
        ref_no_cls = (
            F.interpolate(
                weight_no_cls.view(1, 4, 4, 12).permute(0, 3, 1, 2),
                size=(2, 5),
                mode="bicubic",
                align_corners=False,
                antialias=False,
            )
            .permute(0, 2, 3, 1)
            .reshape(1, 10, 12)
        )
        assert torch.equal(out_no_cls, ref_no_cls)

    def test_pluggable_layer_standalone_compile_and_multi_slot_refresh(
        self, monkeypatch
    ):
        assert op_registry["interpolated_pos_embed"] is InterpolatedPosEmbed

        # Standalone construction works without an active VllmConfig.
        with set_current_vllm_config(None):
            standalone = InterpolatedPosEmbed(num_prefix_tokens=1, max_bytes=16384)
        weight = torch.randn(1, 17, 16, dtype=torch.float32)
        with torch.inference_mode():
            slot3 = standalone(weight, 3)
            slot5 = standalone(weight, 5)
        ptr3, ptr5 = slot3.data_ptr(), slot5.data_ptr()

        # Mutating weight via copy_ refreshes ALL cached slots in place,
        # preserving data_ptr() for every captured resolution.
        with torch.no_grad():
            weight.copy_(torch.randn_like(weight) + 3.0)
        with torch.inference_mode():
            refreshed3 = standalone(weight, 3)
            refreshed5 = standalone(weight, 5)
        assert refreshed3.data_ptr() == ptr3
        assert refreshed5.data_ptr() == ptr5
        assert torch.equal(refreshed3, interpolate_cls_abs_pos(weight, 3))
        assert torch.equal(refreshed5, interpolate_cls_abs_pos(weight, 5))

        # Under VLLM_COMPILE (custom_ops=["none"]) and torch.compile(fullgraph=True)
        # on CUDA, PluggableLayer still hits Triton with zero cache mutation.
        if HAS_TRITON and torch.cuda.is_available():
            import vllm.model_executor.layers.interp_pos_embed as pos_embed_mod

            triton_calls = 0
            orig_triton = pos_embed_mod.interpolate_bicubic_aa_2d

            def counting_triton(
                out: torch.Tensor,
                src_2d: torch.Tensor,
                src_h: int,
                src_w: int,
                tgt_h: int,
                tgt_w: int,
                num_prefix_tokens: int = 0,
            ) -> None:
                nonlocal triton_calls
                triton_calls += 1
                orig_triton(out, src_2d, src_h, src_w, tgt_h, tgt_w, num_prefix_tokens)

            monkeypatch.setattr(
                pos_embed_mod, "interpolate_bicubic_aa_2d", counting_triton
            )
            cfg_compile = VllmConfig(
                compilation_config=CompilationConfig(
                    mode=CompilationMode.VLLM_COMPILE, custom_ops=["none"]
                )
            )
            with set_current_vllm_config(cfg_compile):
                layer_gpu = InterpolatedPosEmbed(num_prefix_tokens=1).cuda()
                weight_gpu = torch.randn(
                    1, 16 * 16 + 1, 256, device="cuda", dtype=torch.bfloat16
                )
                compiled = torch.compile(layer_gpu, fullgraph=True)
                with torch.inference_mode():
                    out = compiled(weight_gpu, 10)
                    ref = interpolate_cls_abs_pos(weight_gpu, 10)
                assert triton_calls > 0
                assert len(layer_gpu._entries) == 0
                assert torch.equal(out[:, :1], ref[:, :1])
                torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

                # Rectangular + multi-prefix (num_prefix_tokens=2) hits Triton too.
                calls_before = triton_calls
                layer_rect = InterpolatedPosEmbed(num_prefix_tokens=2).cuda()
                weight_rect = torch.randn(
                    1, 2 + 12 * 16, 128, device="cuda", dtype=torch.bfloat16
                )
                with torch.inference_mode():
                    out_rect = layer_rect(weight_rect, (8, 10), src_size=(12, 16))
                assert triton_calls == calls_before + 1
                ref_rect_patches = (
                    F.interpolate(
                        weight_rect[0, 2:]
                        .view(1, 12, 16, 128)
                        .permute(0, 3, 1, 2)
                        .float(),
                        size=(8, 10),
                        mode="bicubic",
                        align_corners=False,
                        antialias=True,
                    )
                    .to(torch.bfloat16)
                    .permute(0, 2, 3, 1)
                    .reshape(80, 128)
                )
                ref_rect = torch.cat(
                    [weight_rect[0, :2], ref_rect_patches], dim=0
                ).unsqueeze(0)
                assert torch.equal(out_rect[:, :2], ref_rect[:, :2])
                torch.testing.assert_close(out_rect, ref_rect, atol=1e-2, rtol=1e-2)

                # Native fallback (bilinear) also traces cleanly with fullgraph=True.
                layer_bil = InterpolatedPosEmbed(
                    mode="bilinear", num_prefix_tokens=1
                ).cuda()
                compiled_bil = torch.compile(layer_bil, fullgraph=True)
                with torch.inference_mode():
                    out_bil = compiled_bil(weight_gpu, 10)
                ref_patches = (
                    F.interpolate(
                        weight_gpu[0, 1:]
                        .view(1, 16, 16, 256)
                        .permute(0, 3, 1, 2)
                        .float(),
                        size=(10, 10),
                        mode="bilinear",
                        align_corners=False,
                        antialias=False,
                    )
                    .to(torch.bfloat16)
                    .permute(0, 2, 3, 1)
                    .reshape(100, 256)
                )
                ref_bil = torch.cat([weight_gpu[0, :1], ref_patches], dim=0).unsqueeze(
                    0
                )
                assert len(layer_bil._entries) == 0
                torch.testing.assert_close(out_bil, ref_bil, atol=1e-2, rtol=1e-2)

    def test_mode_defaults_validation_apply_and_grad_modes(self):
        # Default args for mode="nearest" and mode="area" work out of the box.
        weight_4d = torch.randn(1, 4, 4, 8, dtype=torch.float32)
        for mode in ("nearest", "area"):
            layer = InterpolatedPosEmbed(mode=mode, max_bytes=16384)
            assert layer.antialias is False
            assert layer.align_corners is None
            with torch.inference_mode():
                out = layer(weight_4d, (2, 3))
            ref = F.interpolate(
                weight_4d.permute(0, 3, 1, 2), size=(2, 3), mode=mode
            ).permute(0, 2, 3, 1)
            assert torch.equal(out, ref)

        # Invalid mode / antialias / align_corners combinations raise ValueError.
        with pytest.raises(ValueError, match="Unsupported mode"):
            InterpolatedPosEmbed(mode="trilinear")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="antialias=True"):
            InterpolatedPosEmbed(mode="nearest", antialias=True)
        with pytest.raises(ValueError, match="align_corners"):
            InterpolatedPosEmbed(mode="nearest", align_corners=False)
        with pytest.raises(ValueError, match="align_corners"):
            InterpolatedPosEmbed(mode="area", align_corners=True)

        # `.to(dtype)` keeps uint8 `_buffer` and cache intact; device move resets it.
        layer_apply = InterpolatedPosEmbed(num_prefix_tokens=1, max_bytes=16384)
        w_cpu = torch.randn(1, 17, 16, dtype=torch.float32)
        cached_cpu = layer_apply(w_cpu, 3)
        layer_apply.to(dtype=torch.bfloat16)
        assert len(layer_apply._entries) == 1
        assert layer_apply(w_cpu, 3) is cached_cpu
        if torch.cuda.is_available():
            layer_apply.to(device="cuda")
            assert len(layer_apply._entries) == 0
            assert layer_apply._offset == 0
            assert layer_apply._weight_id is None

        # All 9 (alloc x refresh) mode combinations with requires_grad=True
        # parameters work cleanly without inference_mode(False) on CPU & CUDA.
        ctx_fns = [
            torch.inference_mode,
            torch.no_grad,
            torch.enable_grad,
        ]
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            dtype = torch.bfloat16 if dev == "cuda" else torch.float32
            for alloc_ctx in ctx_fns:
                for update_ctx in ctx_fns:
                    layer_m = InterpolatedPosEmbed(
                        num_prefix_tokens=1, max_bytes=65536
                    ).to(dev)
                    param = torch.nn.Parameter(
                        torch.randn(1, 17, 32, device=dev, dtype=dtype),
                        requires_grad=True,
                    )
                    with alloc_ctx():
                        slot = layer_m(param, 3)
                    ptr = slot.data_ptr()
                    assert not slot.requires_grad
                    with torch.no_grad():
                        param.copy_(torch.randn_like(param) + 2.0)
                    with update_ctx():
                        layer_m.refresh(param)
                        out2 = layer_m(param, 3)
                    assert out2 is slot
                    assert out2.data_ptr() == ptr
                    assert not out2.requires_grad
                    ref = interpolate_cls_abs_pos(param.detach(), 3)
                    atol = 1e-2 if dtype == torch.bfloat16 else 1e-5
                    torch.testing.assert_close(out2, ref, atol=atol, rtol=atol)
