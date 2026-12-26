# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

import vllm.platforms.rocm as rocm_platform
from vllm.models.hy_v4.common.dfly_speculator import HYV4DFlySpeculator
from vllm.models.hy_v4.dfly_config import HYV4DFlySpeculatorConfig
from vllm.models.hy_v4_flash.dfly_config import HYV4FlashDFlySpeculatorConfig
from vllm.platforms import current_platform
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    get_method_config_class,
)

CONFIG_CLASSES = pytest.mark.parametrize(
    "config_cls",
    [HYV4DFlySpeculatorConfig, HYV4FlashDFlySpeculatorConfig],
    ids=["hy_v4", "hy_v4_flash"],
)


def _spec(
    model_type: str = "hy_v4",
    architecture: str = "HYV4VLForConditionalGeneration",
    kv_cache_dtype: str | None = None,
):
    target = SimpleNamespace(
        hf_text_config=SimpleNamespace(model_type=model_type),
        architectures=[architecture],
    )
    parallel = SimpleNamespace(
        data_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
    )
    return SimpleNamespace(
        custom_method=None,
        method="dfly",
        target_model_config=target,
        target_parallel_config=parallel,
        kv_cache_dtype=kv_cache_dtype,
        attention_backend=None,
        enable_adaptive_verification=False,
        rejection_sample_method="standard",
    )


def _set_platform(
    monkeypatch, *, rocm: bool, gfx950: bool, gfx942: bool = False
) -> None:
    monkeypatch.setattr(current_platform, "is_rocm", lambda: rocm)
    monkeypatch.setattr(rocm_platform, "on_gfx942", lambda: gfx942)
    monkeypatch.setattr(rocm_platform, "on_gfx950", lambda: gfx950)


@pytest.mark.parametrize("model_type", ["hy_v4", "hy_v4_flash"])
def test_hyv4_dfly_speculator_matches_platform(model_type):
    """ROCm targets use the AMD speculator, whose draft packs its top-k rows."""
    config_cls = get_method_config_class(_spec(model_type))
    assert config_cls.speculator_class == "vllm.models.hy_v4.HYV4DFlySpeculator"
    if current_platform.is_cuda_alike():
        speculator = resolve_obj_by_qualname(config_cls.speculator_class)
        vendor = "amd" if current_platform.is_rocm() else "nvidia"
        assert speculator.__module__ == f"vllm.models.hy_v4.{vendor}.dfly_speculator"
        assert issubclass(speculator, HYV4DFlySpeculator)


@CONFIG_CLASSES
@pytest.mark.parametrize(
    "architecture", ["HYV4VLForConditionalGeneration", "HYV4ForCausalLM"]
)
def test_hyv4_dfly_rocm_accepts_vl_and_text_only_targets(
    monkeypatch, config_cls, architecture
):
    """The ROCm gate must not restrict DFly to VL targets."""
    _set_platform(monkeypatch, rocm=True, gfx950=True)
    config_cls.apply_options(_spec(architecture=architecture))


def test_hyv4_dfly_requires_single_pipeline_stage():
    spec = _spec()
    HYV4DFlySpeculatorConfig.verify_target_parallel_config(spec)
    spec.target_parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="pipeline_parallel_size=1"):
        HYV4DFlySpeculatorConfig.verify_target_parallel_config(spec)


@CONFIG_CLASSES
def test_hyv4_dfly_rocm_requires_gfx942_or_gfx950(monkeypatch, config_cls):
    _set_platform(monkeypatch, rocm=True, gfx950=False, gfx942=False)
    with pytest.raises(NotImplementedError, match="gfx942 or gfx950"):
        config_cls.apply_options(_spec())


@CONFIG_CLASSES
@pytest.mark.parametrize("kv_cache_dtype", [None, "auto", "bfloat16"])
def test_hyv4_dfly_rocm_accepts_gfx942(monkeypatch, config_cls, kv_cache_dtype):
    _set_platform(monkeypatch, rocm=True, gfx950=False, gfx942=True)
    config_cls.apply_options(_spec(kv_cache_dtype=kv_cache_dtype))


@CONFIG_CLASSES
def test_hyv4_dfly_gfx942_rejects_per_tensor_fp8_kv(monkeypatch, config_cls):
    _set_platform(monkeypatch, rocm=True, gfx950=False, gfx942=True)
    with pytest.raises(ValueError, match="BF16 or fp8_ds_mla"):
        config_cls.apply_options(_spec(kv_cache_dtype="fp8"))


@CONFIG_CLASSES
def test_hyv4_dfly_arch_gate_is_rocm_only(monkeypatch, config_cls):
    _set_platform(monkeypatch, rocm=False, gfx950=False)
    config_cls.apply_options(_spec(kv_cache_dtype="fp8_ds_mla"))


@CONFIG_CLASSES
def test_hyv4_dfly_rocm_kv_cache_dtypes(monkeypatch, config_cls):
    """ROCm gfx950 DFly takes fp8_ds_mla KV but not per-tensor fp8."""
    _set_platform(monkeypatch, rocm=True, gfx950=True)
    config_cls.apply_options(_spec(kv_cache_dtype="fp8_ds_mla"))
    with pytest.raises(ValueError, match="BF16 or fp8_ds_mla"):
        config_cls.apply_options(_spec(kv_cache_dtype="fp8"))


def _write_minimal_safetensors(path, tensors_meta):
    import json

    raw = json.dumps(tensors_meta).encode("utf-8")
    path.write_bytes(len(raw).to_bytes(8, "little") + raw)


def test_hyv4_dfly_config_legacy_and_v2_derivation(tmp_path):
    from vllm.transformers_utils.configs.hy_v4 import HYV4Config

    base = HYV4Config(
        num_hidden_layers=4,
        hidden_size=256,
        intermediate_size=512,
        vocab_size=1024,
        dfly_num_hidden_layers=1,
        dfly_target_index_layer=[1],
        dfly_target_kv_layers=[1],
        dfly_block_size=7,
        dfly_mask_token_id=9,
    )
    legacy = HYV4DFlySpeculatorConfig.derive_draft_hf_config(base, target_config=base)
    assert legacy.mtp_fusion == "slot0"
    assert legacy.enable_hidden_correction is True
    assert legacy.enable_logit_correction is False
    assert legacy.sample_from_anchor is False
    assert legacy.has_own_lm_head is False
    assert legacy.enable_confidence_head is False
    assert legacy.confidence_head_with_lc is False

    legacy_spec = SimpleNamespace(
        num_speculative_tokens=None,
        target_model_config=SimpleNamespace(hf_config=base),
    )
    HYV4DFlySpeculatorConfig.resolve_num_speculative_tokens(legacy_spec)
    assert legacy_spec.num_speculative_tokens == 6

    v2 = HYV4Config(
        num_hidden_layers=4,
        hidden_size=256,
        intermediate_size=512,
        vocab_size=1024,
        dfly_num_hidden_layers=1,
        dfly_target_index_layer=[1],
        dfly_target_kv_layers=[1],
        dfly_block_size=7,
        dfly_mask_token_id=9,
        dfly_mtp_fusion="fuse012",
        dfly_enable_logit_correction=True,
        dfly_logit_correction_rank=64,
        dfly_logit_correction_intermediate_size=256,
        dfly_logit_correction_num_slots=7,
        dfly_sample_from_anchor=True,
        dfly_has_own_lm_head=True,
        dfly_enable_confidence_head=True,
    )
    _write_minimal_safetensors(
        tmp_path / "model.safetensors",
        {
            "model.dfly_layers.confidence_head.proj.weight": {
                "dtype": "BF16",
                "shape": [1, 320],
                "data_offsets": [0, 0],
            }
        },
    )
    derived_v2 = HYV4DFlySpeculatorConfig.derive_draft_hf_config(
        v2, target_config=v2, model_path=tmp_path
    )
    assert derived_v2.mtp_fusion == "fuse012"
    assert derived_v2.enable_hidden_correction is False
    assert derived_v2.enable_logit_correction is True
    assert derived_v2.logit_correction_rank == 64
    assert derived_v2.logit_correction_num_slots == 7
    assert derived_v2.sample_from_anchor is True
    assert derived_v2.has_own_lm_head is True
    assert derived_v2.enable_confidence_head is True
    assert derived_v2.confidence_head_with_lc is True

    v2_spec = SimpleNamespace(
        num_speculative_tokens=None,
        target_model_config=SimpleNamespace(hf_config=v2),
    )
    HYV4DFlySpeculatorConfig.resolve_num_speculative_tokens(v2_spec)
    assert v2_spec.num_speculative_tokens == 7

    both = HYV4Config(
        num_hidden_layers=4,
        hidden_size=256,
        intermediate_size=512,
        vocab_size=1024,
        dfly_num_hidden_layers=1,
        dfly_target_index_layer=[1],
        dfly_target_kv_layers=[1],
        dfly_block_size=7,
        dfly_mask_token_id=9,
        dfly_enable_hidden_correction=True,
        dfly_enable_logit_correction=True,
        dfly_logit_correction_rank=64,
    )
    with pytest.raises(ValueError, match="cannot both be set"):
        HYV4DFlySpeculatorConfig.derive_draft_hf_config(both, target_config=both)
