# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for FusedMMInputNorm and the fused affine transform kernel."""

from types import SimpleNamespace
from typing import get_args
from unittest.mock import Mock

import pytest
import torch
from transformers import Gemma3Config, Qwen3_5Config, Qwen3VLVideoProcessor
from transformers.models.gemma3.image_processing_gemma3 import Gemma3ImageProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

from vllm.config import (
    CompilationConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.compilation import CompilationMode
from vllm.config.load import LoadConfig
from vllm.model_executor.layers.fusion.mm_input_norm import (
    FusedMMInputNorm,
    IdentityInputNorm,
    InputLayout,
    NormParams,
    _validate_layout,
    build_mm_input_norm,
    fused_mm_input_norm_triton,
)
from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import set_random_seed

# Module-level tests run on any platform: the CPU platform exercises
# forward_native, accelerators exercise the fused kernel. Only the raw
# kernel tests require an accelerator.
_DEVICE = torch.device(current_platform.device_type)

requires_accelerator = pytest.mark.skipif(
    current_platform.is_cpu(),
    reason="fused Triton kernel requires a CUDA/XPU accelerator",
)
requires_triton = pytest.mark.skipif(not HAS_TRITON, reason="requires Triton")
requires_vllm_config = pytest.mark.usefixtures("default_vllm_config")


def _reference_input_norm(
    pixel_values: torch.Tensor,
    image_mean: list[float],
    image_std: list[float],
    rescale_factor: float,
    channel: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Straightforward per-channel affine for (patches, C*L)."""
    patches, size = pixel_values.shape
    patch_size = size // channel
    mean = torch.tensor(
        image_mean, dtype=torch.float32, device=pixel_values.device
    ).view(1, channel, 1)
    std = torch.tensor(image_std, dtype=torch.float32, device=pixel_values.device).view(
        1, channel, 1
    )
    x = pixel_values.to(torch.float32).reshape(patches, channel, patch_size)
    x = (x * rescale_factor - mean) / std
    return x.view(patches, size).to(out_dtype)


def _reference_input_norm_nchw(
    pixel_values: torch.Tensor,
    image_mean: list[float],
    image_std: list[float],
    rescale_factor: float,
    channel: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Straightforward per-channel affine for (B, C, H, W)."""
    B, C, H, W = pixel_values.shape
    assert channel == C, f"reference got C={C}, expected channel={channel}"
    mean = torch.tensor(
        image_mean, dtype=torch.float32, device=pixel_values.device
    ).view(1, C, 1, 1)
    std = torch.tensor(image_std, dtype=torch.float32, device=pixel_values.device).view(
        1, C, 1, 1
    )
    x = pixel_values.to(torch.float32)
    x = (x * rescale_factor - mean) / std
    return x.to(out_dtype)


# CLIP-style RGB normalization constants reused across tests.
_RGB_MEAN = [0.48145466, 0.4578275, 0.40821073]
_RGB_STD = [0.26862954, 0.26130258, 0.27577711]
_RGB_RESCALE = 1.0 / 255.0


def _check_against_reference(
    pixel_values: torch.Tensor,
    out_dtype: torch.dtype,
    channel: int = 3,
    image_mean: list[float] | None = None,
    image_std: list[float] | None = None,
    rescale_factor: float = _RGB_RESCALE,
    layout: InputLayout = "pcl",
    **close_kwargs,
):
    """Run `FusedMMInputNorm` on `pixel_values` and compare against the
    eager per-channel affine reference. Uses the RGB constants by default."""
    if image_mean is None:
        image_mean = list(_RGB_MEAN)
    if image_std is None:
        image_std = list(_RGB_STD)
    layout = _validate_layout(layout)

    norm = FusedMMInputNorm(
        image_mean=image_mean,
        image_std=image_std,
        rescale_factor=rescale_factor,
        channel=channel,
        layout=layout,
    ).to(_DEVICE)

    if layout == "bchw":
        expected = _reference_input_norm_nchw(
            pixel_values, image_mean, image_std, rescale_factor, channel, out_dtype
        )
    else:
        expected = _reference_input_norm(
            pixel_values, image_mean, image_std, rescale_factor, channel, out_dtype
        )

    torch.testing.assert_close(
        norm(pixel_values, visual_dtype=out_dtype), expected, **close_kwargs
    )


# ===========================================================================
# Module-level behavior
# ===========================================================================
@requires_vllm_config
class TestFusedMMInputNormModule:
    def test_dummy_loading_preserves_image_normalization(self):
        """Dummy model weights must not overwrite processor-derived constants."""
        norm = FusedMMInputNorm(_RGB_MEAN, _RGB_STD, _RGB_RESCALE).to(_DEVICE)
        weight, bias = norm.weight.clone(), norm.bias.clone()

        loader = DummyModelLoader(LoadConfig(load_format="dummy"))
        loader.load_weights(norm, Mock(spec=ModelConfig))

        torch.testing.assert_close(norm.weight, weight, rtol=0, atol=0)
        torch.testing.assert_close(norm.bias, bias, rtol=0, atol=0)

        pixels = torch.arange(256, dtype=torch.uint8, device=_DEVICE)
        pixels = pixels.repeat(3).reshape(1, -1)
        expected = _reference_input_norm(
            pixels, _RGB_MEAN, _RGB_STD, _RGB_RESCALE, 3, torch.float32
        )
        torch.testing.assert_close(norm(pixels, torch.float32), expected)

    def test_matches_reference_above_cudnn_grid_limit(self):
        """num_patches above the old cuDNN batch-norm grid limit (~65535)
        used to raise CUDNN_STATUS_INTERNAL_ERROR."""
        set_random_seed(0)
        pixel_values = torch.randint(
            0, 256, (70000, 3 * 196), dtype=torch.float32, device=_DEVICE
        )
        _check_against_reference(pixel_values, torch.float32)

    def test_identity_passthrough(self):
        norm = IdentityInputNorm()

        pixel_values = torch.randn(8, 3 * 196, dtype=torch.float32, device=_DEVICE)
        out = norm(pixel_values, visual_dtype=torch.bfloat16)
        torch.testing.assert_close(out, pixel_values.to(torch.bfloat16))


# ===========================================================================
# dtype coverage
# ===========================================================================
@requires_vllm_config
class TestFusedMMInputNormDtypes:
    @pytest.mark.parametrize(
        "in_dtype,out_dtype",
        [
            (torch.float32, torch.float32),
            (torch.float32, torch.bfloat16),
            (torch.float32, torch.float16),
            (torch.bfloat16, torch.bfloat16),
            (torch.bfloat16, torch.float32),
            (torch.float16, torch.float16),
            (torch.uint8, torch.bfloat16),
            (torch.uint8, torch.float32),
        ],
    )
    def test_dtype_combinations(self, in_dtype: torch.dtype, out_dtype: torch.dtype):
        set_random_seed(0)
        if in_dtype == torch.uint8:
            pixel_values = torch.randint(
                0, 256, (32, 3 * 16), dtype=torch.uint8, device=_DEVICE
            )
        else:
            pixel_values = torch.rand(
                (32, 3 * 16), dtype=torch.float32, device=_DEVICE
            ).to(in_dtype)

        _check_against_reference(
            pixel_values,
            out_dtype,
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
            atol=1e-2,
            rtol=1e-2,
        )


# ===========================================================================
# Shape / channel coverage
# ===========================================================================
@requires_vllm_config
class TestFusedMMInputNormShapes:
    @pytest.mark.parametrize("channel", [1, 3, 4])
    def test_channel_variants(self, channel: int):
        set_random_seed(0)
        pixel_values = torch.randint(
            0, 256, (16, channel * 64), dtype=torch.float32, device=_DEVICE
        )
        _check_against_reference(
            pixel_values,
            torch.float32,
            channel=channel,
            image_mean=[0.5] * channel,
            image_std=[0.25] * channel,
        )

    @pytest.mark.parametrize("patch_size", [1, 2048])
    def test_block_boundaries(self, patch_size: int):
        """Masked-tail (12 elements) and exact-multiple (24 blocks) paths."""
        set_random_seed(0)
        pixel_values = torch.randint(
            0, 256, (4, 3 * patch_size), dtype=torch.float32, device=_DEVICE
        )
        _check_against_reference(pixel_values, torch.float32)

    def test_rejects_indivisible_pcl_size(self):
        """Size % channel != 0 must fail loudly, not silently truncate."""
        norm = FusedMMInputNorm(_RGB_MEAN, _RGB_STD, _RGB_RESCALE).to(_DEVICE)
        with pytest.raises(AssertionError):
            norm(torch.randn(2, 3 * 10 + 1, device=_DEVICE), torch.float32)


# ===========================================================================
# Input handling: non-contiguous inputs
# ===========================================================================
@requires_vllm_config
class TestFusedMMInputNormInputHandling:
    def test_non_contiguous_input_matches_reference(self):
        set_random_seed(0)
        base = torch.randint(
            0, 256, (8, 3 * 32, 2), dtype=torch.float32, device=_DEVICE
        )
        non_contig = base[..., 0]
        assert not non_contig.is_contiguous()

        _check_against_reference(non_contig, torch.float32)


# ===========================================================================
# BCHW layout
# ===========================================================================
@requires_vllm_config
class TestFusedMMInputNormBCHWLayout:
    @pytest.mark.parametrize(
        "in_dtype,out_dtype",
        [
            (torch.float32, torch.float32),
            (torch.float32, torch.bfloat16),
            (torch.float32, torch.float16),
            (torch.bfloat16, torch.bfloat16),
            (torch.bfloat16, torch.float32),
            (torch.float16, torch.float16),
            (torch.uint8, torch.bfloat16),
            (torch.uint8, torch.float32),
        ],
    )
    def test_dtype_combinations_bchw(
        self, in_dtype: torch.dtype, out_dtype: torch.dtype
    ):
        set_random_seed(0)
        shape = (4, 3, 8, 16)
        if in_dtype == torch.uint8:
            pixel_values = torch.randint(
                0, 256, shape, dtype=torch.uint8, device=_DEVICE
            )
        else:
            pixel_values = torch.rand(shape, dtype=torch.float32, device=_DEVICE).to(
                in_dtype
            )

        _check_against_reference(
            pixel_values,
            out_dtype,
            layout="bchw",
            image_mean=[0.5, 0.5, 0.5],
            image_std=[0.5, 0.5, 0.5],
            atol=1e-2,
            rtol=1e-2,
        )

    @pytest.mark.parametrize("channel", [1, 3, 4])
    def test_channel_variants_bchw(self, channel: int):
        set_random_seed(0)
        pixel_values = torch.randint(
            0, 256, (4, channel, 16, 16), dtype=torch.float32, device=_DEVICE
        )
        _check_against_reference(
            pixel_values,
            torch.float32,
            channel=channel,
            layout="bchw",
            image_mean=[0.5] * channel,
            image_std=[0.25] * channel,
        )

    @pytest.mark.parametrize("hw", [(1, 1), (2, 8), (32, 64)])
    def test_spatial_shapes_bchw(self, hw: tuple[int, int]):
        """H*W=1 exercises L=1; 32*64=2048 is exactly two blocks."""
        H, W = hw
        set_random_seed(0)
        pixel_values = torch.randint(
            0, 256, (4, 3, H, W), dtype=torch.float32, device=_DEVICE
        )
        _check_against_reference(pixel_values, torch.float32, layout="bchw")

    def test_bchw_matches_pcl_equivalent(self):
        """The same bytes viewed as (P, C, H*W) and (B, C, H, W) must
        produce numerically identical outputs."""
        set_random_seed(0)
        B, C, H, W = 4, 3, 16, 32
        x_bchw = torch.randint(
            0, 256, (B, C, H, W), dtype=torch.float32, device=_DEVICE
        )
        x_pcl = x_bchw.reshape(B, C * H * W)

        norm_bchw = FusedMMInputNorm(
            _RGB_MEAN, _RGB_STD, _RGB_RESCALE, layout="bchw"
        ).to(_DEVICE)
        norm_pcl = FusedMMInputNorm(_RGB_MEAN, _RGB_STD, _RGB_RESCALE, layout="pcl").to(
            _DEVICE
        )

        y_bchw = norm_bchw(x_bchw, torch.float32)
        y_pcl = norm_pcl(x_pcl, torch.float32)

        assert y_bchw.shape == (B, C, H, W)
        torch.testing.assert_close(y_bchw.reshape(B, C * H * W), y_pcl)

    def test_large_batch_bchw(self):
        """Regression guard for the cuDNN grid-limit size, now in BCHW."""
        set_random_seed(0)
        pixel_values = torch.randint(
            0, 256, (70000, 3, 1, 1), dtype=torch.float32, device=_DEVICE
        )
        _check_against_reference(pixel_values, torch.float32, layout="bchw")


# ===========================================================================
# BCHW validation / non-contiguous
# ===========================================================================
@requires_vllm_config
class TestFusedMMInputNormBCHWValidation:
    def _norm(self, channel: int = 3) -> FusedMMInputNorm:
        return FusedMMInputNorm(
            _RGB_MEAN, _RGB_STD, _RGB_RESCALE, channel=channel, layout="bchw"
        ).to(_DEVICE)

    def test_rejects_2d_input(self):
        norm = self._norm()
        with pytest.raises(AssertionError):
            norm(torch.randn(4, 3 * 64, device=_DEVICE), torch.float32)

    def test_rejects_5d_input(self):
        norm = self._norm()
        with pytest.raises(AssertionError):
            norm(torch.randn(2, 3, 4, 4, 4, device=_DEVICE), torch.float32)

    def test_rejects_channel_mismatch(self):
        norm = self._norm(channel=3)
        with pytest.raises(AssertionError):
            norm(torch.randn(2, 4, 8, 8, device=_DEVICE), torch.float32)

    def test_non_contiguous_bchw_matches_reference(self):
        """A permuted (still 4D) tensor must be materialized correctly."""
        set_random_seed(0)
        base = torch.randint(
            0, 256, (4, 3, 16, 32), dtype=torch.float32, device=_DEVICE
        )
        # Transpose to (4, 3, 32, 16), make contiguous, transpose back so
        # the resulting (4, 3, 16, 32) view is non-contiguous.
        non_contig = base.transpose(2, 3).contiguous().transpose(2, 3)
        assert not non_contig.is_contiguous()

        _check_against_reference(non_contig, torch.float32, layout="bchw")


# ===========================================================================
# layout constructor semantics
# ===========================================================================
@requires_vllm_config
class TestFusedMMInputInputLayoutConfig:
    def test_default_is_pcl(self):
        norm = FusedMMInputNorm(_RGB_MEAN, _RGB_STD, _RGB_RESCALE)
        assert norm.layout == "pcl"

    @pytest.mark.parametrize("layout", ["pcl", "bchw"])
    def test_accepts_valid_string(self, layout):
        norm = FusedMMInputNorm(_RGB_MEAN, _RGB_STD, _RGB_RESCALE, layout=layout)
        assert norm.layout == layout

    def test_invalid_layout_raises(self):
        with pytest.raises(ValueError):
            FusedMMInputNorm(_RGB_MEAN, _RGB_STD, _RGB_RESCALE, layout="nchw")

    def test_layout_literal_members(self):
        # The Literal alias must remain exactly the two supported layouts so
        # config plumbing that passes strings keeps working.
        assert set(get_args(InputLayout)) == {"pcl", "bchw"}

    def test_input_dtype_and_enabled(self):
        # Sanity check for the CustomOp contract used by the processor.
        norm = FusedMMInputNorm(_RGB_MEAN, _RGB_STD, _RGB_RESCALE)
        assert norm.input_dtype is torch.uint8
        assert FusedMMInputNorm.enabled() is True


# ===========================================================================
# forward_oot / IdentityInputNorm 4D passthrough
# ===========================================================================
@requires_vllm_config
class TestFusedMMInputNormOOTAndIdentity:
    @pytest.mark.parametrize("layout", ["pcl", "bchw"])
    def test_forward_oot_matches_native(self, layout):
        set_random_seed(0)
        shape = (4, 3, 8, 8) if layout == "bchw" else (4, 3 * 64)
        pixel_values = torch.randn(shape, dtype=torch.float32, device=_DEVICE)

        norm = FusedMMInputNorm(_RGB_MEAN, _RGB_STD, _RGB_RESCALE, layout=layout).to(
            _DEVICE
        )
        torch.testing.assert_close(
            norm.forward_oot(pixel_values, torch.bfloat16),
            norm.forward_native(pixel_values, torch.bfloat16),
        )

    def test_identity_passthrough_bchw(self):
        norm = IdentityInputNorm()
        x = torch.randn(2, 3, 8, 8, dtype=torch.float32, device=_DEVICE)
        out = norm(x, visual_dtype=torch.bfloat16)
        assert out.shape == x.shape
        torch.testing.assert_close(out, x.to(torch.bfloat16))


# ===========================================================================
# Raw kernel entry point
# ===========================================================================
@requires_accelerator
@requires_triton
class TestFusedMMInputNormKernel:
    @pytest.mark.parametrize(
        "P, C, L",
        [
            (1, 1, 1),
            (1, 3, 1),
            (3, 3, 7),  # tile straddles channel boundaries
            (2, 8, 63),
            (4, 3, 1000),
        ],
    )
    def test_channel_boundary_crossing(self, P: int, C: int, L: int):
        """The 1D kernel recovers `c = (offs // L) % C` per lane, so a tile
        can straddle a channel boundary and gather weight/bias per lane.
        These shapes force that path by keeping `L` well below the block."""
        set_random_seed(0)
        x = torch.randn(P, C, L, dtype=torch.float32, device=_DEVICE)
        w = torch.randn(C, dtype=torch.float32, device=_DEVICE)
        b = torch.randn(C, dtype=torch.float32, device=_DEVICE)

        out = torch.empty_like(x)
        fused_mm_input_norm_triton(x, out, w, b)

        expected = x * w.view(1, C, 1) + b.view(1, C, 1)
        torch.testing.assert_close(out, expected)

    def test_non_contiguous_inputs_materialized(self):
        """Read-only tensors are made contiguous internally."""
        P, C, L = 3, 3, 100
        set_random_seed(0)
        base = torch.randn(P, C, L, 2, dtype=torch.float32, device=_DEVICE)
        x = base[..., 0]
        assert not x.is_contiguous()
        w = torch.randn(C, dtype=torch.float32, device=_DEVICE)
        b = torch.randn(C, dtype=torch.float32, device=_DEVICE)

        out = torch.empty(P, C, L, dtype=torch.float32, device=_DEVICE)
        fused_mm_input_norm_triton(x, out, w, b)

        expected = x * w.view(1, C, 1) + b.view(1, C, 1)
        torch.testing.assert_close(out, expected)

    def test_rejects_mismatched_output_shape(self):
        """`outputs` must be shaped exactly like `inputs`."""
        P, C, L = 3, 3, 100
        x = torch.randn(P, C, L, dtype=torch.float32, device=_DEVICE)
        w = torch.randn(C, dtype=torch.float32, device=_DEVICE)
        b = torch.randn(C, dtype=torch.float32, device=_DEVICE)

        for out_shape in ((P, C + 1, L), (P, C, L + 1), (P + 2, C, L)):
            with pytest.raises(AssertionError):
                fused_mm_input_norm_triton(
                    x,
                    torch.empty(*out_shape, dtype=torch.float32, device=_DEVICE),
                    w,
                    b,
                )


# ===========================================================================
# Construction / configuration
# ===========================================================================
@requires_vllm_config
class TestFusedMMInputNormConstruction:
    """Weight/bias buffer semantics at init time."""

    def test_input_norm_is_always_enabled(self):
        config = VllmConfig(
            compilation_config=CompilationConfig(
                mode=CompilationMode.VLLM_COMPILE,
                compile_mm_encoder=True,
                custom_ops=["none"],
            )
        )
        with set_current_vllm_config(config):
            FusedMMInputNorm(_RGB_MEAN, _RGB_STD, _RGB_RESCALE)
            assert (
                config.compilation_config.enabled_custom_ops["fused_mm_input_norm"] == 1
            )
            assert not config.compilation_config.disabled_custom_ops[
                "fused_mm_input_norm"
            ]

    def test_identity_config_buffers(self):
        """Numerically identity parameters still build plain weight/bias
        buffers; the identity shortcut lives in `from_model_config`."""
        norm = FusedMMInputNorm(
            image_mean=[0.0, 0.0, 0.0],
            image_std=[1.0, 1.0, 1.0],
            rescale_factor=1.0,
        )
        torch.testing.assert_close(norm.weight, torch.ones(3))
        torch.testing.assert_close(norm.bias, torch.zeros(3))

    def test_non_identity_buffers(self):
        channel = 3
        norm = FusedMMInputNorm(
            image_mean=_RGB_MEAN,
            image_std=_RGB_STD,
            rescale_factor=_RGB_RESCALE,
            channel=channel,
        )
        assert norm.weight.shape == (channel,)
        assert norm.bias.shape == (channel,)

        mean = torch.tensor(_RGB_MEAN, dtype=torch.float32)
        std = torch.tensor(_RGB_STD, dtype=torch.float32)
        torch.testing.assert_close(norm.weight, _RGB_RESCALE / std)
        torch.testing.assert_close(norm.bias, -mean / std)

    def test_is_identity_params(self):
        """The numeric-identity check mirrors the old allclose detection."""
        assert NormParams([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 1.0).is_identity
        assert not NormParams(_RGB_MEAN, _RGB_STD, _RGB_RESCALE).is_identity

    @pytest.mark.parametrize(
        ("image_mean", "image_std", "rescale_factor"),
        [
            ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 1.0),
            ([0.5, 0.5, 0.5], [0.25, 0.25, 0.25], 1 / 255),
        ],
    )
    def test_buffers_initialized_on_default_device(
        self,
        image_mean: list[float],
        image_std: list[float],
        rescale_factor: float,
    ):
        """Buffers are built on CPU first, then moved to the caller's
        default device, so init never touches the accelerator."""
        # The meta device gives the CPU-only test shard the same non-CPU
        # default-device semantics without requiring a CUDA build.
        default_device = "cuda" if torch.cuda.is_available() else "meta"
        with torch.device(default_device):
            norm = FusedMMInputNorm(image_mean, image_std, rescale_factor)

        assert norm.weight.device.type == default_device
        assert norm.bias.device.type == default_device


# ===========================================================================
# Factory: build_mm_input_norm
# ===========================================================================
@requires_vllm_config
class TestBuildMMInputNorm:
    """`build_mm_input_norm` picks IdentityInputNorm vs FusedMMInputNorm
    and forwards `layout` to the constructed module."""

    @staticmethod
    def _patch_processor(monkeypatch, cfg: dict):
        from vllm.model_executor.layers.fusion import mm_input_norm as mod

        monkeypatch.setattr(mod, "get_processor_config", lambda *a, **k: dict(cfg))
        return mod

    @staticmethod
    def _model_config(do_normalize: bool = True) -> SimpleNamespace:
        return SimpleNamespace(
            multimodal_config=SimpleNamespace(mm_device_do_normalize=do_normalize),
            model="dummy",
            revision=None,
        )

    _NON_IDENTITY_CFG = {
        "do_normalize": True,
        "do_rescale": True,
        "image_mean": _RGB_MEAN,
        "image_std": _RGB_STD,
        "rescale_factor": _RGB_RESCALE,
    }

    _IDENTITY_CFG = {
        "do_normalize": True,
        "do_rescale": True,
        "image_mean": [0.0, 0.0, 0.0],
        "image_std": [1.0, 1.0, 1.0],
        "rescale_factor": 1.0,
    }

    @pytest.mark.parametrize("layout", ["pcl", "bchw"])
    def test_layout_passthrough(self, monkeypatch, layout):
        mod = self._patch_processor(monkeypatch, self._NON_IDENTITY_CFG)
        norm = mod.build_mm_input_norm(self._model_config(), layout=layout)
        assert isinstance(norm, FusedMMInputNorm)
        assert norm.layout == layout

    def test_default_layout_is_pcl(self, monkeypatch):
        mod = self._patch_processor(monkeypatch, self._NON_IDENTITY_CFG)
        norm = mod.build_mm_input_norm(self._model_config())
        assert isinstance(norm, FusedMMInputNorm)
        assert norm.layout == "pcl"

    def test_identity_params_return_identity_norm(self, monkeypatch):
        mod = self._patch_processor(monkeypatch, self._IDENTITY_CFG)
        norm = mod.build_mm_input_norm(self._model_config(), layout="bchw")
        assert isinstance(norm, IdentityInputNorm)

    def test_normalize_disabled_returns_identity_norm(self, monkeypatch):
        mod = self._patch_processor(monkeypatch, {})
        norm = mod.build_mm_input_norm(self._model_config(do_normalize=False))
        assert isinstance(norm, IdentityInputNorm)

    @pytest.mark.parametrize(
        "mean,std,scale,do_normalize",
        [
            (0.5, 0.5, 1 / 255, True),
            (0.0, 1.0, 0.9, True),
            (0.0, 1.0, 0.9, False),
        ],
        ids=["qwen", "neutral-normalize", "rescale-only"],
    )
    def test_qwen_matches_processor_bf16(
        self, tmp_path, mean, std, scale, do_normalize
    ):
        config = Qwen3_5Config(architectures=["Qwen3_5ForConditionalGeneration"])
        config.save_pretrained(tmp_path)
        processor = Qwen2VLImageProcessor(
            processor_class="Qwen3VLProcessor",
            image_mean=[mean] * 3,
            image_std=[std] * 3,
            do_rescale=True,
            rescale_factor=scale,
            do_normalize=do_normalize,
        )
        processor.save_pretrained(tmp_path)
        model_config = ModelConfig(model=str(tmp_path), mm_device_do_normalize=True)
        norm = build_mm_input_norm(model_config).to(_DEVICE)

        pixels = torch.arange(256, dtype=torch.uint8).repeat(3).reshape(1, 3, 16, 16)
        expected = processor.rescale_and_normalize(
            pixels, True, scale, do_normalize, (mean,) * 3, (std,) * 3
        ).reshape(1, -1)
        actual = norm(pixels.reshape(1, -1).to(_DEVICE), torch.bfloat16).cpu()
        torch.testing.assert_close(actual, expected.bfloat16(), atol=0, rtol=0)

    def test_gemma3_matches_image_processor(self, tmp_path):
        Gemma3Config(architectures=["Gemma3ForConditionalGeneration"]).save_pretrained(
            tmp_path
        )
        processor = Gemma3ImageProcessor(processor_class="Gemma3Processor")
        processor.save_pretrained(tmp_path)
        model_config = ModelConfig(model=str(tmp_path), mm_device_do_normalize=True)
        norm = build_mm_input_norm(model_config, layout="bchw").to(_DEVICE)
        pixels = torch.arange(256, dtype=torch.uint8).repeat(3).reshape(1, 3, 16, 16)
        expected = processor.preprocess(pixels, do_resize=False, return_tensors="pt")[
            "pixel_values"
        ]
        actual = norm(pixels.to(_DEVICE), torch.float32).cpu()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_different_video_parameters_keep_processor_side_normalization(
        self, tmp_path
    ):
        Qwen3_5Config(
            architectures=["Qwen3_5ForConditionalGeneration"]
        ).save_pretrained(tmp_path)
        Qwen2VLImageProcessor(processor_class="Qwen3VLProcessor").save_pretrained(
            tmp_path
        )
        Qwen3VLVideoProcessor(image_std=[0.25] * 3).save_pretrained(tmp_path)

        model_config = ModelConfig(model=str(tmp_path), mm_device_do_normalize=True)
        mm_config = model_config.get_multimodal_config()
        assert not mm_config.mm_device_do_normalize
        assert mm_config.merge_mm_processor_kwargs({}) == {}
