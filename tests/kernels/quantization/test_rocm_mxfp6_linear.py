# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native gfx950 MXFP6 W6A16 linear (`RocmMxfp6LinearKernel`) against the
emulation path it replaces (`dequant_mxfp6` + `F.linear`)."""

import json
from pathlib import Path

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm() or not current_platform.supports_mx(),
    reason="native MX linear requires CDNA4 (gfx95x)",
)

from vllm.model_executor.kernels.linear.mxfp6 import (  # noqa: E402
    MxFp6LinearLayerConfig,
    rocm_native,
)
from vllm.model_executor.kernels.linear.mxfp6.rocm_native import (  # noqa: E402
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

FORMATS = [
    (kMxfp6E2M3Static, "fp6_e2m3", "e2m3"),
    (kMxfp6E3M2Static, "fp6_e3m2", "e3m2"),
]


def _random_mxfp6(n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Every FP6 code, packed four per three bytes, and E8M0 scales."""
    codes = torch.randint(0, 64, (n, k // 4, 4), dtype=torch.int32, device="cuda")
    word = codes[..., 0] | codes[..., 1] << 6 | codes[..., 2] << 12
    word |= codes[..., 3] << 18
    packed = torch.stack([word & 0xFF, word >> 8 & 0xFF, word >> 16], dim=-1)
    scale = torch.randint(118, 130, (n, k // 32), dtype=torch.uint8, device="cuda")
    return packed.to(torch.uint8).reshape(n, k // 4 * 3), scale


@pytest.mark.parametrize("quant_key,quant_dtype,fmt", FORMATS)
def test_dequant_bit_exact(quant_key, quant_dtype, fmt):
    """The repacked tiles dequantize to exactly the emulation's weight."""
    weight, scale = _random_mxfp6(1000, 1056)
    w, s = repack_mxfp6_weight(weight, scale)
    ref = dequant_mxfp6(weight, scale, torch.bfloat16, quant_dtype)
    torch.testing.assert_close(_dequant(w, s, 1000, 1056, fmt), ref, atol=0, rtol=0)


@pytest.mark.parametrize("quant_key,quant_dtype,fmt", FORMATS)
@pytest.mark.parametrize("m", [1, 16, 20, 32, 33, 64, 65, 128, 200, 256, 257])
@pytest.mark.parametrize(
    "n,k",
    [(1000, 512), (1000, 1056), (1000, 5120), (1000, 8192)]
    + [(6144, 512), (6144, 768), (16384, 512)],
)
def test_linear_matches_emulation(quant_key, quant_dtype, fmt, m, n, k):
    """The shapes reach each branch of `_mfma_cfg` (including its KW
    reduction) with full and partial M tiles, plus the dequant + GEMM path
    (M > 256), ragged N, and K padded to the 256-wide tile."""
    weight, scale = _random_mxfp6(n, k)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    w_ref = dequant_mxfp6(weight, scale, torch.bfloat16, quant_dtype).float()

    kernel = RocmMxfp6LinearKernel(MxFp6LinearLayerConfig(weight_quant_key=quant_key))
    kernel.process_weights_after_loading(layer)
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    out = kernel.apply_weights(layer, x)
    ref = (x.float() @ w_ref.T).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    """Point the kernel's tuned-config lookup at an empty temp directory."""
    monkeypatch.setattr(rocm_native, "_CONFIG_DIR", str(tmp_path))
    rocm_native._load_mfma_configs.cache_clear()
    rocm_native._mfma_cfg.cache_clear()
    yield tmp_path
    rocm_native._load_mfma_configs.cache_clear()
    rocm_native._mfma_cfg.cache_clear()


def test_mfma_cfg_uses_tuned_json(config_dir):
    """A JSON for (N, K) on this device gives the nearest M's config; other
    shapes fall back to the heuristic."""
    n, k = 6144, 1024
    tuned = {"1": (16, 64, 2, 2), "32": (32, 128, 1, 4)}
    path = config_dir / rocm_native.mfma_config_file_name(n, k)
    path.write_text(
        json.dumps(
            {m: dict(zip(("BM", "BN", "KW", "WN"), c)) for m, c in tuned.items()}
        )
    )
    assert rocm_native._mfma_cfg(4, n, k) == tuned["1"]
    assert rocm_native._mfma_cfg(64, n, k) == tuned["32"]
    assert rocm_native._mfma_cfg(4, n, 2048) == rocm_native._default_mfma_cfg(
        4, n, 2048
    )


@pytest.mark.parametrize("m", [1, 32])
def test_linear_with_tuned_json(config_dir, m):
    """The kernel launches with a JSON-provided config and stays correct."""
    n, k = 6144, 1024
    path = config_dir / rocm_native.mfma_config_file_name(n, k)
    path.write_text(json.dumps({"1": dict(BM=16, BN=64, KW=2, WN=2)}))
    test_linear_matches_emulation(kMxfp6E2M3Static, "fp6_e2m3", "e2m3", m, n, k)


@pytest.mark.parametrize("path", sorted(Path(rocm_native._CONFIG_DIR).glob("*.json")))
def test_shipped_configs_are_valid(path):
    """Each shipped config satisfies the MFMA kernel's tile constraints."""
    k = int(path.name.split(",")[1].removeprefix("K="))
    for m, c in json.loads(path.read_text()).items():
        bm, bn, kw, wn = c["BM"], c["BN"], c["KW"], c["WN"]
        assert int(m) <= rocm_native._MFMA_MAX_M
        assert bm in (16, 32, 64) and bn % (16 * wn) == 0
        assert (k // 256) % kw == 0 and kw * wn <= 16 and bn // wn * kw <= 256
