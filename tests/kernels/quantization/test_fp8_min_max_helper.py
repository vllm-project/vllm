# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the get_fp8_min_max() helper function.

These tests verify the FP8 min/max value logic for both standard
and fnuz (ROCm MI300) dtype handling.
"""

from unittest.mock import patch

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
)


class TestGetFp8MinMax:
    """Test cases for get_fp8_min_max() function."""

    @patch("vllm.model_executor.layers.quantization.utils.quant_utils.current_platform")
    def test_standard_fp8_platform(self, mock_platform):
        """Test that standard FP8 platform uses PyTorch's finfo values."""
        mock_platform.is_fp8_fnuz.return_value = False
        mock_platform.fp8_dtype.return_value = torch.float8_e4m3fn

        fp8_min, fp8_max = get_fp8_min_max()
        finfo = torch.finfo(torch.float8_e4m3fn)

        # Standard FP8 max is 448.0 for e4m3fn
        assert fp8_max == finfo.max, f"Expected finfo.max={finfo.max}, got {fp8_max}"
        assert fp8_min == finfo.min, f"Expected finfo.min={finfo.min}, got {fp8_min}"

    @patch("vllm.model_executor.layers.quantization.utils.quant_utils.current_platform")
    def test_fnuz_platform_returns_224(self, mock_platform):
        """Test that fnuz platform returns 224.0."""
        mock_platform.is_fp8_fnuz.return_value = True

        fp8_min, fp8_max = get_fp8_min_max()

        # fnuz on ROCm MI300 should return 224.0, not 240.0
        assert fp8_max == 224.0, f"Expected 224.0 for fnuz platform, got {fp8_max}"
        assert fp8_min == -224.0, f"Expected -224.0 for fnuz platform, got {fp8_min}"

    @patch("vllm.model_executor.layers.quantization.utils.quant_utils.current_platform")
    def test_non_fnuz_platform_uses_finfo(self, mock_platform):
        """Test that non-fnuz platform uses finfo values."""
        mock_platform.is_fp8_fnuz.return_value = False
        mock_platform.fp8_dtype.return_value = torch.float8_e4m3fn

        fp8_min, fp8_max = get_fp8_min_max()
        finfo = torch.finfo(torch.float8_e4m3fn)

        assert fp8_max == finfo.max, (
            f"Non-fnuz platform should use finfo.max={finfo.max}, got {fp8_max}"
        )
        assert fp8_min == finfo.min, (
            f"Non-fnuz platform should use finfo.min={finfo.min}, got {fp8_min}"
        )


class TestQuantUtilsNumericalEdges:
    """Regression tests for scaled_quantize and quantize_weights edge cases."""

    @patch("vllm.model_executor.layers.quantization.utils.quant_utils.current_platform")
    def test_scaled_quantize_e5m2_and_fp16_zero_and_fnuz(self, mock_platform):
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            GroupShape,
            scaled_quantize,
        )

        mock_platform.is_fp8_fnuz.return_value = False
        mock_platform.fp8_dtype.return_value = torch.float8_e4m3fn

        # E5M2 should use its full dynamic range (57344.0), not e4m3fn's 448.0:
        # 1e-8 * 448 = 4.48e-6 < E5M2 min subnormal (2^-16), whereas 1e-8 * 57344 survives.
        x = torch.tensor([[1.0, 1e-8], [0.0, 0.0]], dtype=torch.float32)
        q_e5m2, s_e5m2 = scaled_quantize(x, GroupShape(1, 2), torch.float8_e5m2)
        assert q_e5m2[0, 0].float().item() == torch.finfo(torch.float8_e5m2).max
        assert (q_e5m2[0, 1].float() * s_e5m2[0, 0]).item() > 0.0

        # FP16 zero group must not underflow clamp(min=1e-12) to 0.0 -> NaN.
        x_fp16 = torch.zeros((2, 4), dtype=torch.float16)
        q_fp16, s_fp16 = scaled_quantize(x_fp16, GroupShape(1, 4), torch.float8_e4m3fn)
        assert torch.isfinite(q_fp16.float()).all()
        assert torch.count_nonzero(q_fp16.float()) == 0
        assert torch.isfinite(s_fp16).all() and (s_fp16 > 0).all()

        # ROCm FNUZ platform must preserve its +/-224.0 clamp for platform fp8_dtype.
        mock_platform.is_fp8_fnuz.return_value = True
        mock_platform.fp8_dtype.return_value = torch.float8_e4m3fnuz
        q_fnuz, s_fnuz = scaled_quantize(
            torch.ones((1, 4), dtype=torch.float32),
            GroupShape(1, 4),
            torch.float8_e4m3fnuz,
        )
        torch.testing.assert_close(q_fnuz.float(), torch.full((1, 4), 224.0))
        torch.testing.assert_close(s_fnuz, torch.full((1, 1), 1.0 / 224.0))

    def test_quantize_weights_zero_column_and_small_nonzero_column(self):
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            quantize_weights,
        )
        from vllm.scalar_type import scalar_types

        # Column 0 is all zeros; column 1 has valid small nonzero weights (1e-6).
        w = torch.zeros((4, 2), dtype=torch.float32)
        w[:, 1] = 1e-6
        w_ref, w_q, w_s, _ = quantize_weights(
            w, scalar_types.int8, group_size=-1, zero_points=False
        )
        assert torch.isfinite(w_ref).all()
        assert torch.equal(w_q[:, 0], torch.zeros(4, dtype=torch.int32))
        assert torch.equal(w_ref[:, 0], torch.zeros(4, dtype=torch.float32))
        assert (w_q[:, 1] == 127).all()
        torch.testing.assert_close(w_ref[:, 1], w[:, 1], rtol=1e-2, atol=1e-9)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
