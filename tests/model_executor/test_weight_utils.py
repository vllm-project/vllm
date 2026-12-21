# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import tempfile
from unittest.mock import Mock

import huggingface_hub.constants
import numpy as np
import pytest
import torch
from huggingface_hub.utils import LocalEntryNotFoundError

import vllm.model_executor.model_loader.weight_utils as weight_utils
from vllm.model_executor.model_loader.weight_utils import (
    download_weights_from_hf,
    drop_checkpoint_cache,
    initialize_single_dummy_weight,
    load_attention_sink,
    maybe_remap_kv_scale_name,
    np_cache_weights_iterator,
)
from vllm.platforms import current_platform


@pytest.mark.parametrize(
    "checkpoint_heads,runtime_heads,tp_size",
    [(8, 4, 2), (8, 8, 1), (8, 6, 2), (16, 12, 4)],
)
def test_attention_sink_loader_shapes(
    monkeypatch, checkpoint_heads, runtime_heads, tp_size
):
    """Each rank loads its checkpoint heads and disables only padded heads."""
    monkeypatch.setattr(
        weight_utils, "get_tensor_model_parallel_world_size", lambda: tp_size
    )
    checkpoint = torch.arange(checkpoint_heads, dtype=torch.float32)
    for tp_rank in range(tp_size):
        monkeypatch.setattr(
            weight_utils, "get_tensor_model_parallel_rank", lambda rank=tp_rank: rank
        )
        param = torch.nn.Parameter(torch.zeros(runtime_heads), requires_grad=False)
        load_attention_sink(param, checkpoint)
        local_heads = checkpoint.chunk(tp_size)[tp_rank]
        expected = torch.cat(
            (
                local_heads,
                torch.full((runtime_heads - local_heads.numel(),), -torch.inf),
            )
        )
        assert torch.equal(param, expected)


@pytest.mark.parametrize(
    "checkpoint_shape,runtime_shape,error",
    [
        ((2, 4), (4,), RuntimeError),
        ((8,), (2, 2), AssertionError),
        ((7,), (4,), ValueError),
        ((8,), (3,), AssertionError),
    ],
)
def test_attention_sink_loader_rejects_invalid_shapes(
    monkeypatch, checkpoint_shape, runtime_shape, error
):
    """Invalid sink shapes fail before changing the runtime parameter."""
    monkeypatch.setattr(weight_utils, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(weight_utils, "get_tensor_model_parallel_rank", lambda: 0)
    param = torch.nn.Parameter(torch.ones(runtime_shape), requires_grad=False)
    with pytest.raises(error):
        load_attention_sink(param, torch.zeros(checkpoint_shape))
    assert torch.equal(param, torch.ones(runtime_shape))


@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float32])
def test_attention_sink_loader_keeps_param_dtype(monkeypatch, param_dtype):
    """A checkpoint dtype different from the runtime parameter is cast, not copied."""
    monkeypatch.setattr(weight_utils, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(weight_utils, "get_tensor_model_parallel_rank", lambda: 0)
    param = torch.nn.Parameter(torch.zeros(4, dtype=param_dtype), requires_grad=False)
    load_attention_sink(param, torch.arange(4, dtype=torch.float32))
    assert param.dtype == param_dtype
    assert torch.equal(param.float(), torch.arange(4, dtype=torch.float32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_attention_sink_loader_accepts_cpu_checkpoint(monkeypatch):
    """Sinks are normally loaded from CPU checkpoints into device parameters."""
    monkeypatch.setattr(weight_utils, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(weight_utils, "get_tensor_model_parallel_rank", lambda: 1)
    param = torch.nn.Parameter(
        torch.full((6,), 123.0, device="cuda"), requires_grad=False
    )
    # The test suite sets the default device, so pin the checkpoint to CPU.
    checkpoint = torch.arange(8, dtype=torch.float32, device="cpu")
    load_attention_sink(param, checkpoint)
    assert param.device.type == "cuda"
    expected = torch.arange(4, 8, dtype=torch.float32, device="cpu")
    assert torch.equal(param[:4].cpu(), expected)
    assert torch.isinf(param[4:]).all() and (param[4:] < 0).all()


@pytest.mark.parametrize(
    "num_heads,dtype", [(4, torch.float32), (8, torch.bfloat16), (6, None)]
)
def test_make_attention_sink_registers_loader_and_padding(num_heads, dtype):
    """The factory is the single place that creates and registers a sink."""
    sink = weight_utils.make_attention_sink(num_heads, dtype)
    assert sink.shape == (num_heads,)
    assert sink.dtype == (dtype or torch.get_default_dtype())
    assert sink.requires_grad is False
    assert torch.isinf(sink).all() and (sink < 0).all()
    assert sink.weight_loader is load_attention_sink


def test_download_weights_from_hf():
    with tempfile.TemporaryDirectory() as tmpdir:
        # assert LocalEntryNotFoundError error is thrown
        # if offline is set and model is not cached
        huggingface_hub.constants.HF_HUB_OFFLINE = True
        with pytest.raises(LocalEntryNotFoundError):
            download_weights_from_hf(
                "facebook/opt-125m",
                allow_patterns=["*.safetensors", "*.bin"],
                cache_dir=tmpdir,
            )

        # download the model
        huggingface_hub.constants.HF_HUB_OFFLINE = False
        download_weights_from_hf(
            "facebook/opt-125m",
            allow_patterns=["*.safetensors", "*.bin"],
            cache_dir=tmpdir,
        )

        # now it should work offline
        huggingface_hub.constants.HF_HUB_OFFLINE = True
        assert (
            download_weights_from_hf(
                "facebook/opt-125m",
                allow_patterns=["*.safetensors", "*.bin"],
                cache_dir=tmpdir,
            )
            is not None
        )


class TestMaybeRemapKvScaleName:
    """Tests for maybe_remap_kv_scale_name covering all checkpoint formats."""

    PARAMS_DICT = {
        "model.layers.0.self_attn.attn.k_scale": None,
        "model.layers.0.self_attn.attn.v_scale": None,
        "model.layers.0.self_attn.attn.q_scale": None,
        "model.layers.0.self_attn.qkv_proj.weight": None,
    }

    def test_qkv_proj_k_scale(self):
        """Qwen3-MoE / llm-compressor format: qkv_proj.k_scale -> attn.k_scale
        Regression test for https://github.com/vllm-project/vllm/issues/25047"""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.qkv_proj.k_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.k_scale"

    def test_qkv_proj_v_scale(self):
        """Qwen3-MoE / llm-compressor format: qkv_proj.v_scale -> attn.v_scale
        Regression test for https://github.com/vllm-project/vllm/issues/25047"""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.qkv_proj.v_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.v_scale"

    def test_modelopt_k_proj_k_scale(self):
        """ModelOpt format: k_proj.k_scale -> attn.k_scale."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.k_proj.k_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.k_scale"

    def test_modelopt_v_proj_v_scale(self):
        """ModelOpt format: v_proj.v_scale -> attn.v_scale."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.v_proj.v_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.v_scale"

    def test_deprecated_kv_scale(self):
        """Old format: kv_scale -> attn.k_scale (deprecated)."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.kv_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.k_scale"

    def test_default_bare_k_scale(self):
        """Default format: .k_scale -> .attn.k_scale."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.k_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.k_scale"

    def test_non_scale_name_unchanged(self):
        """Non-scale names should be returned unchanged."""
        name = "model.layers.0.self_attn.qkv_proj.weight"
        result = maybe_remap_kv_scale_name(name, self.PARAMS_DICT)
        assert result == name

    def test_nvfp4_modelopt_k_proj_k_scale(self):
        """ModelOpt NVFP4 format (e.g. nvidia/Qwen3-30B-A3B-NVFP4):
        k_proj.k_scale -> attn.k_scale.
        Validates that NVFP4 checkpoints are not broken by this change."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.k_proj.k_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.k_scale"

    def test_nvfp4_modelopt_v_proj_v_scale(self):
        """ModelOpt NVFP4 format (e.g. nvidia/Qwen3-30B-A3B-NVFP4):
        v_proj.v_scale -> attn.v_scale.
        Validates that NVFP4 checkpoints are not broken by this change."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.v_proj.v_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.v_scale"

    def test_qwen3_vl_moe_qkv_proj_k_scale(self):
        """Qwen3-VL-MoE uses the same fused qkv_proj naming as Qwen3-MoE.
        Regression test for qwen3_vl_moe.py fix (same bug as #25047)."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.qkv_proj.k_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.k_scale"

    def test_qwen3_vl_moe_qkv_proj_v_scale(self):
        """Qwen3-VL-MoE uses the same fused qkv_proj naming as Qwen3-MoE.
        Regression test for qwen3_vl_moe.py fix (same bug as #25047)."""
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.qkv_proj.v_scale", self.PARAMS_DICT
        )
        assert result == "model.layers.0.self_attn.attn.v_scale"

    def test_nvfp4_weight_scale_not_remapped(self):
        """NVFP4 weight_scale should not be touched by remap (not a kv scale)."""
        name = "model.layers.0.self_attn.k_proj.weight_scale"
        result = maybe_remap_kv_scale_name(name, self.PARAMS_DICT)
        assert result == name

    def test_nvfp4_input_scale_not_remapped(self):
        """NVFP4 input_scale should not be touched by remap (not a kv scale)."""
        name = "model.layers.0.self_attn.k_proj.input_scale"
        result = maybe_remap_kv_scale_name(name, self.PARAMS_DICT)
        assert result == name

    def test_missing_target_returns_none(self):
        """If remapped name not in params_dict, return None."""
        empty_params: dict[str, None] = {}
        result = maybe_remap_kv_scale_name(
            "model.layers.0.self_attn.qkv_proj.k_scale", empty_params
        )
        assert result is None


def test_checkpoint_weight_mapper_discards_serialized_g_idx():
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizationConfig,
    )

    mapper = QuantizationConfig.get_checkpoint_weight_mapper()

    assert mapper._map_name("model.layers.0.g_idx") is None
    assert mapper._map_name("model.layers.0.qweight") == "model.layers.0.qweight"


class TestKvCacheScaleMapper:
    """The `WeightsMapper` returned by `get_cache_scale_mapper` replaces the
    per-model `maybe_remap_kv_scale_name` calls. It must remap the same set of
    checkpoint formats (the non-`params_dict`-dependent ones) and be idempotent
    so it composes safely with a model's own qkv/gate_up `hf_to_vllm_mapper`."""

    def _mapper(self):
        # `get_cache_scale_mapper` does not use `self`; call it on the base
        # class to get the default (non-config-specific) mapper.
        from vllm.model_executor.layers.quantization.base_config import (
            QuantizationConfig,
        )

        return QuantizationConfig.get_cache_scale_mapper()

    def _map(self, name: str) -> str | None:
        return self._mapper()._map_name(name)

    @pytest.mark.parametrize(
        "name,expected",
        [
            # Qwen3-MoE / llm-compressor fused qkv_proj
            (
                "model.layers.0.self_attn.qkv_proj.k_scale",
                "model.layers.0.self_attn.attn.k_scale",
            ),
            (
                "model.layers.0.self_attn.qkv_proj.v_scale",
                "model.layers.0.self_attn.attn.v_scale",
            ),
            # ModelOpt / NVFP4 k_proj/v_proj
            (
                "model.layers.0.self_attn.k_proj.k_scale",
                "model.layers.0.self_attn.attn.k_scale",
            ),
            (
                "model.layers.0.self_attn.v_proj.v_scale",
                "model.layers.0.self_attn.attn.v_scale",
            ),
            # deprecated fused kv_scale and bare scales
            (
                "model.layers.0.self_attn.kv_scale",
                "model.layers.0.self_attn.attn.k_scale",
            ),
            (
                "model.layers.0.self_attn.k_scale",
                "model.layers.0.self_attn.attn.k_scale",
            ),
            # NemotronH mixer
            (
                "model.layers.0.mixer.k_proj.k_scale",
                "model.layers.0.mixer.attn.k_scale",
            ),
            # already in vLLM form -> unchanged (idempotent)
            (
                "model.layers.0.self_attn.attn.k_scale",
                "model.layers.0.self_attn.attn.k_scale",
            ),
            # non-kv scales must not be touched
            (
                "model.layers.0.self_attn.k_proj.weight_scale",
                "model.layers.0.self_attn.k_proj.weight_scale",
            ),
            (
                "model.layers.0.self_attn.k_proj.input_scale",
                "model.layers.0.self_attn.k_proj.input_scale",
            ),
            # regular weights untouched
            (
                "model.layers.0.self_attn.q_proj.weight",
                "model.layers.0.self_attn.q_proj.weight",
            ),
        ],
    )
    def test_remap(self, name, expected):
        assert self._map(name) == expected

    @pytest.mark.parametrize(
        "name",
        [
            "model.layers.0.self_attn.k_scale",
            "model.layers.0.self_attn.k_proj.k_scale",
            "model.layers.0.self_attn.qkv_proj.v_scale",
            "model.layers.0.mixer.k_proj.k_scale",
        ],
    )
    def test_idempotent(self, name):
        once = self._map(name)
        assert once is not None
        assert self._map(once) == once

    def test_composes_with_qkv_mapper(self):
        """Applied together with a model's qkv/gate_up mapper, the regex scale
        rules run before the substr rename, so scales are normalized to `.attn.`
        and regular projections are still fused correctly."""
        from vllm.model_executor.models.utils import WeightsMapper

        model_mapper = WeightsMapper(
            orig_to_new_substr={
                ".q_proj": ".qkv_proj.q",
                ".k_proj": ".qkv_proj.k",
                ".v_proj": ".qkv_proj.v",
            }
        )
        # AutoWeightsLoader does `mapper |= cache_scale_mapper`
        combined = model_mapper | self._mapper()

        assert (
            combined._map_name("model.layers.0.self_attn.q_proj.weight")
            == "model.layers.0.self_attn.qkv_proj.q.weight"
        )
        assert (
            combined._map_name("model.layers.0.self_attn.k_proj.k_scale")
            == "model.layers.0.self_attn.attn.k_scale"
        )
        assert (
            combined._map_name("model.layers.0.self_attn.k_scale")
            == "model.layers.0.self_attn.attn.k_scale"
        )

    @pytest.mark.parametrize(
        "name,expected",
        [
            ("transformer.h.0.attn.k_scale", "transformer.h.0.attn.attn.k_scale"),
            # deprecated fused kv_scale
            ("transformer.h.0.attn.kv_scale", "transformer.h.0.attn.attn.k_scale"),
            # already in vLLM form -> unchanged
            (
                "transformer.h.0.attn.attn.k_scale",
                "transformer.h.0.attn.attn.k_scale",
            ),
            # other weights untouched
            (
                "transformer.h.0.attn.k_proj.weight",
                "transformer.h.0.attn.k_proj.weight",
            ),
        ],
    )
    def test_attention_named_attn(self, name, expected):
        """Scales on an HF attention module named `attn` (e.g. GPT-J) must
        reach the nested vLLM `Attention`, which the default rule skips because
        the names already end in `.attn.k_scale`."""
        from vllm.model_executor.models.transformers.base import (
            NESTED_ATTN_SCALE_MAPPER,
        )

        # AutoWeightsLoader does `mapper |= cache_scale_mapper`
        combined = NESTED_ATTN_SCALE_MAPPER | self._mapper()
        assert combined._map_name(name) == expected


@pytest.mark.parametrize(
    ("index", "calls"),
    [
        (
            (
                '{"weight_map": {"a": "tensors/nested.safetensors", '
                '"b": "tensors/missing.safetensors"}}'
            ),
            2,
        ),
        ("{", 1),
    ],
)
@pytest.mark.parametrize("fails", [False, True])
def test_drop_checkpoint_cache_releases_local_weight_files(
    tmp_path, monkeypatch, fails, index, calls
):
    """Evict only weights, also the ones the index lists under tensors/; cache
    eviction errors and a broken index must not prevent loading."""
    (tmp_path / "tensors").mkdir()
    for name in ("weights.safetensors", "tensors/nested.safetensors", "config.json"):
        (tmp_path / name).touch()
    (tmp_path / "model.safetensors.index.json").write_text(index)
    fadvise = Mock(side_effect=OSError("cache eviction failed") if fails else None)
    monkeypatch.setattr("os.posix_fadvise", fadvise)
    drop_checkpoint_cache(str(tmp_path))
    assert fadvise.call_count == calls


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2fnuz,
    ],
)
def test_dummy_fp8_weight_uses_full_range(dtype):
    """FP8 weights get random finite codes across the range, as real checkpoints
    use it: a narrow range lets power-capped GPUs run GEMMs faster than real
    weights do, which skews dummy-weight benchmarks."""
    params = [torch.empty(1 << 16, dtype=dtype) for _ in range(2)]
    for param in params:
        initialize_single_dummy_weight(param, name="weight")
    values = params[0].float()
    assert values.isfinite().all()
    assert values.abs().max() >= torch.finfo(dtype).max / 2
    assert params[0].view(torch.uint8).unique().numel() > 240
    assert torch.equal(params[0].view(torch.uint8), params[1].view(torch.uint8))


def test_dummy_fp8_weight_keeps_explicit_range():
    """An explicit range still samples uniformly within it."""
    param = torch.empty(4096, dtype=torch.float8_e4m3fn)
    initialize_single_dummy_weight(param, low=-0.5, high=0.5)
    assert param.float().abs().max() <= 0.5


@pytest.mark.parametrize(
    ("dtype", "name"),
    [(torch.float8_e8m0fnu, "weight_scale_inv"), (torch.uint8, "w13_weight_scale")],
)
def test_dummy_e8m0_scale_is_fixed_exponent(dtype, name):
    """E8M0 scales, including uint8-stored ones, get a finite 2**-7."""
    param = torch.empty(64, dtype=dtype)
    initialize_single_dummy_weight(param, name=name)
    assert (param.view(torch.uint8) == 120).all()


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.float4_e2m1fn_x2])
def test_dummy_packed_weight_gets_random_bytes(dtype):
    """Packed weights are filled deterministically instead of left uninitialized."""
    # Some backends can't fill packed FP4 directly, so view zeroed bytes.
    params = [torch.zeros(4096, dtype=torch.uint8).view(dtype) for _ in range(2)]
    for param in params:
        initialize_single_dummy_weight(param, name="w13_weight")
    raw = params[0].view(torch.uint8)
    assert raw.unique().numel() > 250
    assert torch.equal(raw, params[1].view(torch.uint8))


@pytest.mark.skipif(current_platform.is_rocm(), reason="ROCm zeroes integer params")
def test_dummy_wide_integer_param_is_untouched():
    """Wider integer params may be indices, so random values are unsafe."""
    param = torch.arange(16, dtype=torch.int32)
    initialize_single_dummy_weight(param, name="g_idx")
    assert torch.equal(param, torch.arange(16, dtype=torch.int32))


def test_dummy_norm_weights_are_neutral(default_vllm_config):
    """Dummy norms stay identity-like, keeping activations at a realistic scale."""
    from vllm.model_executor.layers.layernorm import (
        GemmaRMSNorm,
        LayerNorm,
        RMSNorm,
        RMSNormGated,
    )

    expected = {
        RMSNorm(16): {"weight": 1.0},
        GemmaRMSNorm(16): {"weight": 0.0},
        LayerNorm(16): {"weight": 1.0, "bias": 0.0},
        RMSNormGated(16): {"weight": 1.0},
    }
    for norm, values in expected.items():
        for name, param in norm.named_parameters():
            param.data.uniform_(-5, 5)
            initialize_single_dummy_weight(param, name=name)
            assert torch.all(param == values[name]), (type(norm).__name__, name)


def test_np_cache_weights_iterator_round_trip(tmp_path):
    """Valid checkpoints are cached under np/ and reloaded from the cache."""
    hf_folder = tmp_path / "model"
    hf_folder.mkdir()
    bin_path = hf_folder / "pytorch_model.bin"
    expected = {
        "model.embed_tokens.weight": torch.tensor([1.0, 2.0, 3.0]),
        "lm_head.weight": torch.tensor([4.0, 5.0]),
    }
    torch.save(expected, bin_path)

    first = dict(
        np_cache_weights_iterator(
            model_name_or_path="local",
            cache_dir=str(tmp_path),
            hf_folder=str(hf_folder),
            hf_weights_files=[str(bin_path)],
            use_tqdm_on_load=False,
        )
    )
    assert first.keys() == expected.keys()
    for name, tensor in expected.items():
        assert torch.equal(first[name], tensor)

    # Remove the source shard to verify the second load reads from np/.
    bin_path.unlink()
    second = dict(
        np_cache_weights_iterator(
            model_name_or_path="local",
            cache_dir=str(tmp_path),
            hf_folder=str(hf_folder),
            hf_weights_files=[str(bin_path)],
            use_tqdm_on_load=False,
        )
    )
    assert second.keys() == expected.keys()
    for name, tensor in expected.items():
        assert torch.equal(second[name], tensor)


@pytest.mark.parametrize(
    "bad_name",
    [
        "absolute",
        "../../escaped_rel.npy",
        "..\\..\\escaped_bs.npy",
        "C:escaped_drive.npy",
        "sub/escaped_nested.npy",
        "weight_names.json",
        "WEIGHT_NAMES.JSON",
        "Weight_Names.Json",
        ".",
        "..",
        "",
        "bad\x00name",
    ],
)
def test_np_cache_weights_iterator_rejects_unsafe_tensor_names(tmp_path, bad_name):
    """Untrusted checkpoint keys must not write outside the np cache directory."""
    hf_folder = tmp_path / "model"
    hf_folder.mkdir()
    bin_path = hf_folder / "pytorch_model.bin"
    outside_target = tmp_path / "escaped.npy"
    key = str(outside_target) if bad_name == "absolute" else bad_name
    torch.save({key: torch.tensor([1.0, 2.0, 3.0, 4.0])}, bin_path)

    with pytest.raises(ValueError, match="Invalid weight name for npcache"):
        list(
            np_cache_weights_iterator(
                model_name_or_path="local",
                cache_dir=str(tmp_path),
                hf_folder=str(hf_folder),
                hf_weights_files=[str(bin_path)],
                use_tqdm_on_load=False,
            )
        )

    assert not outside_target.exists()
    assert not (tmp_path / "escaped_rel.npy").exists()
    assert not (hf_folder / "np" / "weight_names.json").exists()


@pytest.mark.parametrize("bad_entry", ["absolute", "../../secret.npy"])
def test_np_cache_weights_iterator_rejects_traversal_in_cached_index(
    tmp_path, bad_entry
):
    """Pre-existing np/weight_names.json entries cannot read outside np/."""
    hf_folder = tmp_path / "model"
    np_folder = hf_folder / "np"
    np_folder.mkdir(parents=True)
    secret_file = tmp_path / "secret.npy"
    np.save(secret_file, np.array([9.0, 8.0, 7.0], dtype=np.float32))

    entry = str(secret_file) if bad_entry == "absolute" else bad_entry
    (np_folder / "weight_names.json").write_text(json.dumps([entry]))

    with pytest.raises(ValueError, match="Invalid weight name for npcache"):
        list(
            np_cache_weights_iterator(
                model_name_or_path="local",
                cache_dir=str(tmp_path),
                hf_folder=str(hf_folder),
                hf_weights_files=[],
                use_tqdm_on_load=False,
            )
        )


def test_np_cache_weights_iterator_rejects_symlinks(tmp_path):
    """Symlinks in the cache directory cannot redirect writes outside np/."""
    hf_folder = tmp_path / "model"
    np_folder = hf_folder / "np"
    np_folder.mkdir(parents=True)
    outside_target = tmp_path / "victim.npy"
    (np_folder / "model.weight").symlink_to(outside_target)
    bin_path = hf_folder / "pytorch_model.bin"
    torch.save({"model.weight": torch.tensor([1.0, 2.0])}, bin_path)

    with pytest.raises(ValueError, match="escapes npcache directory"):
        list(
            np_cache_weights_iterator(
                model_name_or_path="local",
                cache_dir=str(tmp_path),
                hf_folder=str(hf_folder),
                hf_weights_files=[str(bin_path)],
                use_tqdm_on_load=False,
            )
        )
    assert not outside_target.exists()

    # Also reject a symlinked np/ cache directory itself.
    hf_folder_link = tmp_path / "model_link"
    hf_folder_link.mkdir()
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (hf_folder_link / "np").symlink_to(outside_dir)

    with pytest.raises(ValueError, match="npcache directory escapes"):
        list(
            np_cache_weights_iterator(
                model_name_or_path="local",
                cache_dir=str(tmp_path),
                hf_folder=str(hf_folder_link),
                hf_weights_files=[str(bin_path)],
                use_tqdm_on_load=False,
            )
        )
    assert list(outside_dir.iterdir()) == []


def test_np_cache_weights_iterator_atomic_index_write(tmp_path, monkeypatch):
    """An interrupted weight_names.json write must not leave a truncated index file."""
    hf_folder = tmp_path / "model"
    hf_folder.mkdir()
    bin_path = hf_folder / "pytorch_model.bin"
    torch.save({"model.weight": torch.tensor([1.0, 2.0])}, bin_path)

    def broken_dump(obj, fp, *args, **kwargs):
        fp.write('["model.weight"')
        raise RuntimeError("simulated crash during index write")

    monkeypatch.setattr(json, "dump", broken_dump)

    with pytest.raises(RuntimeError, match="simulated crash during index write"):
        list(
            np_cache_weights_iterator(
                model_name_or_path="local",
                cache_dir=str(tmp_path),
                hf_folder=str(hf_folder),
                hf_weights_files=[str(bin_path)],
                use_tqdm_on_load=False,
            )
        )

    assert not (hf_folder / "np" / "weight_names.json").exists()


if __name__ == "__main__":
    test_download_weights_from_hf()
