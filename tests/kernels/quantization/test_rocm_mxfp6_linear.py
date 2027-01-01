# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx942 / gfx950 MXFP6 W6A16 linear (`RocmMxfp6LinearKernel`) against a
reference that decodes the FP6 codes with a lookup table."""

import json
from pathlib import Path

import pytest
import torch

from vllm.platforms import current_platform


def _on_gfx942_or_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx942, on_gfx950

    return on_gfx942() or on_gfx950()


pytestmark = [
    pytest.mark.skipif(not _on_gfx942_or_gfx950(), reason="requires gfx942 or gfx950"),
    # Kernel-only tests: the per-test distributed/memory cleanup would
    # dominate their runtime.
    pytest.mark.skip_global_cleanup,
]

from vllm.model_executor.kernels.linear.mxfp6 import (  # noqa: E402
    MxFp6LinearLayerConfig,
    rocm,
)
from vllm.model_executor.kernels.linear.mxfp6.rocm import (  # noqa: E402
    RocmMxfp6LinearKernel,
    _dequant,
    repack_mxfp6_weight,
)
from vllm.model_executor.layers.quantization.utils.mxfp6_utils import (  # noqa: E402
    dequant_mxfp6,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (  # noqa: E402
    kMxfp6E2M3Static,
    kMxfp6E3M2Static,
)

QUANT_KEYS = {"e2m3": kMxfp6E2M3Static, "e3m2": kMxfp6E3M2Static}


def _fp6_values(fmt: str) -> torch.Tensor:
    """Value of each of the 64 OCP FP6 codes (no inf/nan encodings)."""
    m_bits, bias = (3, 1) if fmt == "e2m3" else (2, 3)
    code = torch.arange(64)
    exp = (code & 31) >> m_bits
    mant = (code & ((1 << m_bits) - 1)).double() / (1 << m_bits)
    mag = torch.where(
        exp == 0, mant * 2.0 ** (1 - bias), (1 + mant) * 2.0 ** (exp - bias)
    )
    return torch.where(code >= 32, -mag, mag)


def _pack(codes: torch.Tensor) -> torch.Tensor:
    """[n, k] FP6 codes -> [n, 3k/4] bytes, four codes per three bytes (code j
    at bits 6j of the little-endian 24-bit word)."""
    n, k = codes.shape
    codes = codes.view(n, k // 4, 4)
    word = codes[..., 0] | codes[..., 1] << 6 | codes[..., 2] << 12
    word |= codes[..., 3] << 18
    packed = torch.stack([word & 0xFF, word >> 8 & 0xFF, word >> 16], dim=-1)
    return packed.to(torch.uint8).reshape(n, k // 4 * 3)


def _random_mxfp6(
    n: int, k: int, fmt: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random codes packed four per three bytes, E8M0 scales, and the exact
    bf16 weight."""
    codes = torch.randint(0, 64, (n, k), dtype=torch.int32, device="cuda")
    scale = torch.randint(118, 130, (n, k // 32), dtype=torch.uint8, device="cuda")
    values = _fp6_values(fmt).to("cuda")[codes.reshape(n, k // 32, 32).long()]
    ref = values * torch.exp2(scale.double() - 127)[..., None]
    return _pack(codes), scale, ref.reshape(n, k).to(torch.bfloat16)


@pytest.mark.parametrize("fmt", ["e2m3", "e3m2"])
def test_dequant_bit_exact(fmt):
    """The repacked tiles dequantize to exactly the reference weight."""
    weight, scale, ref = _random_mxfp6(1000, 1056, fmt)
    w, s = repack_mxfp6_weight(weight, scale)
    torch.testing.assert_close(_dequant(w, s, 1000, 1056, fmt), ref, atol=0, rtol=0)


@pytest.mark.parametrize("fmt", ["e2m3", "e3m2"])
def test_dequant_every_code_and_scale(fmt):
    """Row s holds every FP6 code under E8M0 s, for every finite scale
    (2^-127 to 2^127; 255 encodes NaN)."""
    codes = torch.arange(64, dtype=torch.int32, device="cuda").repeat(255, 4)
    scale = torch.arange(255, device="cuda").to(torch.uint8)[:, None].repeat(1, 8)
    weight = _pack(codes)
    w, s = repack_mxfp6_weight(weight, scale)
    ref = dequant_mxfp6(weight, scale, torch.bfloat16, f"fp6_{fmt}")
    torch.testing.assert_close(_dequant(w, s, 255, 256, fmt), ref, atol=0, rtol=0)


# (m, n, k) covering each branch of `_default_mfma_cfg` with full and partial
# M tiles, its KW reduction (K / 256 = 3), K padded to 256, N not a multiple
# of the 128-wide tile (16448), and the dequant + GEMM path from M = 257.
CASES = [
    (1, 1000, 1056),
    (20, 1000, 512),
    (33, 1000, 512),
    (5, 1000, 8192),
    (32, 1000, 8192),
    (65, 1000, 512),
    (200, 1000, 512),
    (16, 6144, 768),
    (32, 6144, 512),
    (48, 6144, 512),
    (100, 6144, 512),
    (200, 6144, 512),
    (8, 16448, 512),
    (16, 16448, 512),
    (32, 16448, 512),
    (64, 16448, 512),
    (100, 16448, 512),
    (128, 16448, 512),
    (256, 1000, 512),
    (257, 1000, 512),
]


def _linear(m, n, k, fmt, dtype=torch.bfloat16):
    weight, scale, w_ref = _random_mxfp6(n, k, fmt)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    config = MxFp6LinearLayerConfig(weight_quant_key=QUANT_KEYS[fmt])
    kernel = RocmMxfp6LinearKernel(config)
    kernel.process_weights_after_loading(layer)
    x = torch.randn(m, k, dtype=dtype, device="cuda")
    return kernel.apply_weights(layer, x), (x.float() @ w_ref.float().T).to(dtype)


@pytest.mark.parametrize("m,n,k", CASES)
def test_linear_matches_reference(m, n, k):
    out, ref = _linear(m, n, k, "e2m3")
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("m,n,k", [(1, 1000, 1056), (65, 6144, 512), (257, 1000, 512)])
def test_linear_matches_reference_e3m2(m, n, k):
    out, ref = _linear(m, n, k, "e3m2")
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


def test_rejects_fp16_activations():
    with pytest.raises(NotImplementedError, match="bfloat16"):
        _linear(1, 1000, 512, "e2m3", dtype=torch.float16)


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    """Point the kernel's tuned-config lookup at an empty temp directory."""
    monkeypatch.setattr(rocm, "_CONFIG_DIR", str(tmp_path))
    rocm._load_mfma_configs.cache_clear()
    rocm._mfma_cfg.cache_clear()
    yield tmp_path
    rocm._load_mfma_configs.cache_clear()
    rocm._mfma_cfg.cache_clear()


def test_mfma_cfg_uses_tuned_json(config_dir):
    """A JSON for (N, K) on this device gives the nearest M's config; other
    shapes fall back to the heuristic."""
    n, k = 6144, 1024
    tuned = {"1": (16, 64, 2, 2), "32": (32, 128, 1, 4)}
    path = config_dir / rocm.mfma_config_file_name(n, k)
    path.write_text(
        json.dumps(
            {m: dict(zip(("BM", "BN", "KW", "WN"), c)) for m, c in tuned.items()}
        )
    )
    assert rocm._mfma_cfg(4, n, k) == tuned["1"]
    assert rocm._mfma_cfg(64, n, k) == tuned["32"]
    assert rocm._mfma_cfg(4, n, 2048) == rocm._default_mfma_cfg(4, n, 2048)


@pytest.mark.parametrize("m", [1, 32])
def test_linear_with_tuned_json(config_dir, m):
    """The kernel launches with a JSON-provided config and stays correct."""
    n, k = 6144, 1024
    path = config_dir / rocm.mfma_config_file_name(n, k)
    path.write_text(json.dumps({"1": dict(BM=16, BN=64, KW=2, WN=2)}))
    out, ref = _linear(m, n, k, "e2m3")
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("path", sorted(Path(rocm._CONFIG_DIR).glob("*.json")))
def test_shipped_configs_are_valid(path):
    """Each shipped config satisfies the MFMA kernel's tile constraints."""
    k = int(path.name.split(",")[1].removeprefix("K="))
    for m, c in json.loads(path.read_text()).items():
        bm, bn, kw, wn = c["BM"], c["BN"], c["KW"], c["WN"]
        assert int(m) <= rocm._MFMA_MAX_M
        assert bm in (16, 32, 64) and bn % (16 * wn) == 0
        assert rocm._N_ALIGN % bn == 0
        assert (k // 256) % kw == 0 and kw * wn <= 16 and bn // wn * kw <= 256
