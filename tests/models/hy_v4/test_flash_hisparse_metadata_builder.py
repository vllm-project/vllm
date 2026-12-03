# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.config import HiSparseConfig
from vllm.models.hy_v4_flash.nvidia import swa as flash_swa
from vllm.v1.attention.backends.mla.flashmla_sparse import use_fp8_mixed_batch


def _fake_base_init(self, kv_cache_spec, layer_names, vllm_config, device):
    # Use the real config gate and the real base decision. The builder under
    # test is responsible for keeping or overriding this value by layer kind.
    self.use_hisparse = vllm_config.attention_config.hisparse_config is not None
    self.num_heads = vllm_config.num_heads
    self.fp8_use_mixed_batch = use_fp8_mixed_batch(
        num_heads=self.num_heads,
        use_hisparse=self.use_hisparse,
        pcp_dcp_kv_gather=False,
    )
    self.topk_tokens_tensor = torch.zeros(1, dtype=torch.int32)


def _config(use_hisparse, num_heads=32, cache_dtype="fp8_ds_mla"):
    return SimpleNamespace(
        num_heads=num_heads,
        attention_config=SimpleNamespace(
            hisparse_config=HiSparseConfig() if use_hisparse else None
        ),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        compilation_config=SimpleNamespace(
            static_forward_context={"layer": SimpleNamespace(topk_buffer_width=2048)}
        ),
    )


@pytest.mark.parametrize(
    "full_heads, swa_heads, use_hisparse, expected_full, expected_swa",
    [
        (4, 8, True, False, True),
        (4, 8, False, True, True),
        (16, 32, True, False, True),
        (16, 32, False, True, True),
        (32, 64, True, False, True),
        (32, 64, False, False, True),
    ],
)
def test_hy4_flash_builders_route_hisparse_fp8(
    monkeypatch, full_heads, swa_heads, use_hisparse, expected_full, expected_swa
):
    """Full-attention layers follow the shared decision; SWA stays on the
    GPU-resident mixed-batch route at its different head count."""
    monkeypatch.setattr(
        flash_swa.FlashMLASparseMetadataBuilder, "__init__", _fake_base_init
    )
    full = flash_swa.FlashSparseMetadataBuilder(
        None, ["layer"], _config(use_hisparse, full_heads), "cpu"
    )
    assert full.fp8_use_mixed_batch is expected_full

    swa = flash_swa.FlashSWAMetadataBuilder(
        None, ["layer"], _config(use_hisparse, swa_heads), "cpu"
    )
    assert swa.fp8_use_mixed_batch is expected_swa
    assert (
        flash_swa.FlashSparseBackend.get_builder_cls()
        is flash_swa.FlashSparseMetadataBuilder
    )
    assert (
        flash_swa.FlashSWABackend.get_builder_cls() is flash_swa.FlashSWAMetadataBuilder
    )
    assert flash_swa.FlashSparseBackend.get_impl_cls() is flash_swa.FlashSparseImpl
    assert flash_swa.FlashSWABackend.get_impl_cls() is flash_swa.FlashSparseImpl


def test_hy4_flash_rejects_nvfp4_with_hisparse(monkeypatch):
    monkeypatch.setattr(
        flash_swa.FlashMLASparseMetadataBuilder, "__init__", _fake_base_init
    )
    config = _config(True, cache_dtype="nvfp4_ds_mla")
    with pytest.raises(NotImplementedError, match="nvfp4_ds_mla"):
        flash_swa.FlashSparseMetadataBuilder(None, ["layer"], config, "cpu")


@pytest.mark.parametrize(
    "num_heads, use_hisparse, sliding_window, expected",
    [
        (4, True, None, False),
        (4, False, None, True),
        (16, True, None, False),
        (16, False, None, True),
        (32, True, None, False),
        (32, False, None, False),
        (8, True, 512, True),
        (64, True, 512, True),
        (32, False, 512, True),
    ],
)
def test_hy4_flash_impl_uses_the_layer_kind_policy(
    num_heads, use_hisparse, sliding_window, expected
):
    # The hook only reads its arguments and pcp_dcp_kv_gather; skip the
    # heavyweight impl init.
    impl = object.__new__(flash_swa.FlashSparseImpl)
    impl.pcp_dcp_kv_gather = False
    assert (
        impl._compute_fp8_mixed_batch(num_heads, _config(use_hisparse), sliding_window)
        is expected
    )
