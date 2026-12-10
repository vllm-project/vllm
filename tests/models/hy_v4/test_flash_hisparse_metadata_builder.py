# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.models.hy_v4_flash.nvidia import swa as flash_swa


def _fake_base_init(self, kv_cache_spec, layer_names, vllm_config, device):
    # The real base builder needs an engine. Set the fields the HY4 Flash
    # builder reads.
    self.topk_tokens_tensor = torch.zeros(1, dtype=torch.int32)


def _config(
    uses_hisparse_kv,
    cache_dtype="bfloat16",
    num_speculative_tokens=0,
    impl_dtype=None,
    fp8_use_mixed_batch=False,
):
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        num_speculative_tokens=num_speculative_tokens,
        compilation_config=SimpleNamespace(
            static_forward_context={
                "layer": SimpleNamespace(
                    topk_buffer_width=2048,
                    impl=SimpleNamespace(
                        kv_cache_dtype=impl_dtype or cache_dtype,
                        fp8_use_mixed_batch=fp8_use_mixed_batch,
                        uses_hisparse_kv=uses_hisparse_kv,
                    ),
                )
            }
        ),
    )


@pytest.mark.parametrize(
    "uses_hisparse_kv, pcp_dcp_kv_gather, expected",
    [
        (True, False, False),
        # The builder allows non-uniform decodes, which only the mixed-batch
        # kernel handles, even where the base impl would gather under PCP+DCP.
        (False, True, True),
        (False, False, True),
    ],
)
def test_hy4_flash_impl_routing(uses_hisparse_kv, pcp_dcp_kv_gather, expected):
    # The hook only reads these two fields; skip the heavyweight impl init.
    impl = object.__new__(flash_swa.FlashSparseImpl)
    impl.uses_hisparse_kv = uses_hisparse_kv
    impl.pcp_dcp_kv_gather = pcp_dcp_kv_gather
    assert impl._compute_fp8_mixed_batch(4) is expected


def test_hy4_flash_backend_wiring():
    assert flash_swa.FlashSparseBackend.get_impl_cls() is flash_swa.FlashSparseImpl
    assert (
        flash_swa.FlashSparseBackend.get_builder_cls()
        is flash_swa.FlashSparseMetadataBuilder
    )
    assert flash_swa.FlashSWABackend.get_impl_cls() is flash_swa.FlashSparseImpl
    assert (
        flash_swa.FlashSWABackend.get_builder_cls()
        is flash_swa.FlashSparseMetadataBuilder
    )


@pytest.mark.parametrize(
    "uses_hisparse_kv, cache_dtype, impl_dtype, num_speculative_tokens, mixed, raises",
    [
        (True, "fp8_ds_mla", "fp8_ds_mla", 3, False, True),
        # The layer canonicalizes fp8 aliases before the builder sees them.
        (True, "fp8", "fp8_ds_mla", 3, False, True),
        (True, "fp8_ds_mla", "fp8_ds_mla", 0, False, False),
        (True, "bfloat16", "bfloat16", 3, False, False),
        (False, "fp8_ds_mla", "fp8_ds_mla", 3, False, False),
        # SWA keeps the mixed-batch kernel, which needs no uniform decode.
        (False, "fp8_ds_mla", "fp8_ds_mla", 3, True, False),
    ],
)
def test_hy4_flash_spec_routing_with_hisparse_fp8(
    monkeypatch,
    uses_hisparse_kv,
    cache_dtype,
    impl_dtype,
    num_speculative_tokens,
    mixed,
    raises,
):
    monkeypatch.setattr(
        flash_swa.FlashMLASparseMetadataBuilder, "__init__", _fake_base_init
    )
    vllm_config = _config(
        uses_hisparse_kv,
        cache_dtype,
        num_speculative_tokens,
        impl_dtype=impl_dtype,
        fp8_use_mixed_batch=mixed,
    )
    if raises:
        with pytest.raises(NotImplementedError, match="speculative decoding"):
            flash_swa.FlashSparseMetadataBuilder(None, ["layer"], vllm_config, "cpu")
    else:
        flash_swa.FlashSparseMetadataBuilder(None, ["layer"], vllm_config, "cpu")
