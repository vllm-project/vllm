# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GDP replay page (`--use-replayssm` on GDP layers) matches FlashInfer's
`gdp_conv_replay` contract: states per block in the op's shapes and
dtypes, each starting 16-byte aligned in the packed page."""

from math import prod
from types import SimpleNamespace

import pytest
import torch

from vllm.config import VllmConfig
from vllm.config.mamba import MambaBackendEnum
from vllm.model_executor.layers.mamba.abstract import get_mamba_num_speculative_blocks
from vllm.models.nemotron_shortcut.nvidia import gdp_replay as gdp_replay_module
from vllm.models.nemotron_shortcut.nvidia.gdp import (
    gdp_replay_conv_rows,
    gdp_replay_ring_slots,
    gdp_replay_state_dtype,
    gdp_replay_state_shape,
    gdp_state_dtype,
)
from vllm.models.nemotron_shortcut.nvidia.gdp_replay import (
    validate_gdp_replay,
)
from vllm.models.nemotron_shortcut.nvidia.model import check_supported

# The geometry the op supports: K / Q 128, V 64, 3 householder steps, width 4.
KEY_DIM, VALUE_DIM, HOUSEHOLDER, CONV_KERNEL = 128, 64, 3, 4


def _replay_shape(heads: int, tp_size: int, num_spec: int, *, fp8: bool = False):
    return gdp_replay_state_shape(
        tp_size,
        heads,
        heads,
        KEY_DIM,
        VALUE_DIM,
        CONV_KERNEL,
        HOUSEHOLDER,
        num_spec,
        fp8=fp8,
    )


@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize("heads,tp_size", [(16, 1), (16, 8)])
def test_replay_page_has_the_op_shapes(heads, tp_size, num_spec):
    tokens = 1 + num_spec
    local = heads // tp_size
    conv_channels = local * (HOUSEHOLDER * (VALUE_DIM + KEY_DIM) + KEY_DIM)
    ring = gdp_replay_ring_slots(tokens)

    assert _replay_shape(heads, tp_size, num_spec) == (
        (gdp_replay_conv_rows(tokens), conv_channels),
        (local, VALUE_DIM, KEY_DIM),
        (local, 2, ring, HOUSEHOLDER, KEY_DIM),
        (local, 2, ring, HOUSEHOLDER, VALUE_DIM),
        (local, 2, ring),
    )
    assert conv_channels == 704 * local


@pytest.mark.parametrize("tokens", range(1, 9))
def test_ring_sizes_match_flashinfer(tokens):
    replay = pytest.importorskip("flashinfer.gdp_conv_replay_decode")
    assert gdp_replay_ring_slots(tokens) == replay.hist_slots(tokens, "banked")
    assert gdp_replay_conv_rows(tokens) == replay.conv_state_rows(tokens)


@pytest.mark.parametrize("ssm_dtype", ["auto", "float32", "fp8"])
@pytest.mark.parametrize("num_spec", [0, 7])
@pytest.mark.parametrize("local_heads", [2, 10])
def test_replay_states_are_16_byte_aligned(local_heads, num_spec, ssm_dtype):
    """`bind_kv_cache` packs the states back to back, and the op needs every
    state, and the block stride, 16-byte aligned."""
    shapes = _replay_shape(local_heads, 1, num_spec, fp8=ssm_dtype == "fp8")
    dtypes = gdp_replay_state_dtype(torch.bfloat16, "auto", ssm_dtype)
    offset = 0
    for shape, dtype in zip(shapes, dtypes, strict=True):
        assert offset % 16 == 0
        offset += prod(shape) * dtype.itemsize
    assert offset % 16 == 0


@pytest.mark.parametrize("ssm_dtype", ["auto", "float16", "bfloat16", "float32"])
def test_replay_checkpoint_dtype(ssm_dtype):
    """Auto and explicit FP16 select the same native prefill and decode state."""
    page = gdp_replay_state_dtype(torch.bfloat16, "auto", ssm_dtype)
    expected = torch.float16 if ssm_dtype == "auto" else getattr(torch, ssm_dtype)
    assert page[1] == expected


def test_mtp3_fp8_page_includes_both_scale_pools():
    shapes = _replay_shape(16, 8, 3, fp8=True)
    dtypes = gdp_replay_state_dtype(torch.bfloat16, "auto", "fp8")
    assert shapes[-2:] == ((2, 64), (2, 2, 12, 3))
    assert dtypes == (
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float8_e4m3fn,
        torch.float32,
        torch.float32,
        torch.float32,
    )
    assert (
        sum(
            prod(shape) * dtype.itemsize
            for shape, dtype in zip(shapes, dtypes, strict=True)
        )
        == 2 * 33920
    )


@pytest.mark.parametrize("ssm_dtype", ["float16", "bfloat16", "fp8"])
def test_reduced_precision_state_requires_replay(ssm_dtype):
    with pytest.raises(ValueError, match="--use-replayssm"):
        gdp_state_dtype(torch.bfloat16, "auto", ssm_dtype)


@pytest.mark.parametrize("ssm_dtype", ["auto", "float32"])
def test_no_replay_keeps_fp32(ssm_dtype):
    assert gdp_state_dtype(torch.bfloat16, "auto", ssm_dtype) == (
        torch.bfloat16,
        torch.float32,
    )


@pytest.mark.parametrize("calculator", [gdp_state_dtype, gdp_replay_state_dtype])
def test_int8_state_is_unsupported(calculator):
    with pytest.raises(ValueError, match="int8"):
        calculator(torch.bfloat16, "auto", "int8")


@pytest.mark.parametrize("use_replayssm,blocks", [(False, 3), (True, 0)])
def test_replay_reserves_no_per_draft_state_blocks(use_replayssm, blocks):
    """Replay verifies the whole window off one checkpoint."""
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(use_replayssm=use_replayssm),
        num_spec_tokens_for_verification=3,
    )
    assert get_mamba_num_speculative_blocks(vllm_config) == blocks


def _vllm_config(
    heads=16,
    tp_size=8,
    num_spec=3,
    prefix_caching=False,
    key_dim=KEY_DIM,
    kv_transfer=False,
    dtype=torch.bfloat16,
    conv_cache_dtype="auto",
    ubatching=False,
    adaptive_verification=False,
    stochastic_rounding=False,
    philox_rounds=0,
    ssm_dtype="auto",
) -> SimpleNamespace:
    """The fields `validate_gdp_replay` reads."""
    text_config = SimpleNamespace(
        gdp_num_heads=heads,
        gdp_key_head_dim=key_dim,
        gdp_head_dim=VALUE_DIM,
        gdp_num_householder=HOUSEHOLDER,
        gdp_conv_kernel=CONV_KERNEL,
    )
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            use_replayssm=True,
            enable_prefix_caching=prefix_caching,
            mamba_cache_dtype=conv_cache_dtype,
            mamba_ssm_cache_dtype=ssm_dtype,
        ),
        model_config=SimpleNamespace(
            hf_text_config=text_config,
            architecture="X",
            dtype=dtype,
            manages_replayssm=heads is not None,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=1,
            use_ubatching=ubatching,
        ),
        speculative_config=SimpleNamespace(
            enable_adaptive_verification=adaptive_verification
        ),
        num_speculative_tokens=num_spec,
        kv_transfer_config=(
            SimpleNamespace(is_kv_transfer_instance=True) if kv_transfer else None
        ),
        mamba_config=SimpleNamespace(
            enable_stochastic_rounding=stochastic_rounding,
            stochastic_rounding_philox_rounds=philox_rounds,
        ),
    )


@pytest.fixture
def sm100(monkeypatch):
    monkeypatch.setattr(
        gdp_replay_module.current_platform,
        "is_device_capability_family",
        lambda capability: capability == 100,
    )


@pytest.mark.parametrize("dtype", ["auto", "float16", "bfloat16", "float32"])
def test_invalid_replay_never_falls_back_to_native_decode(sm100, dtype):
    config = _vllm_config(num_spec=0)
    config.cache_config.mamba_ssm_cache_dtype = dtype
    with pytest.raises(ValueError, match="needs speculative decoding"):
        check_supported(config)


def test_fp32_replay_rejects_pipeline_parallelism(sm100):
    config = _vllm_config()
    config.parallel_config.pipeline_parallel_size = 2
    config.cache_config.mamba_ssm_cache_dtype = "float32"
    config.cache_config.kv_cache_dtype_skip_layers = []
    config.attention_config = SimpleNamespace(hisparse_config=None)
    with pytest.raises(ValueError, match="Pipeline parallelism"):
        check_supported(config)


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_validator_accepts_a_supported_config(sm100, prefix_caching):
    validate_gdp_replay(_vllm_config(prefix_caching=prefix_caching))


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"key_dim": 64}, "key head dim 128"),
        ({"tp_size": 16}, "even number of GDP heads per TP rank"),
        ({"num_spec": 8}, "1 to 7 speculative tokens"),
        ({"num_spec": 0}, "needs speculative decoding"),
        ({"dtype": torch.float16}, "bfloat16 model and conv cache"),
        ({"conv_cache_dtype": "float32"}, "bfloat16 model and conv cache"),
        ({"ubatching": True}, "microbatching"),
        ({"adaptive_verification": True}, "adaptive verification"),
        ({"kv_transfer": True}, "does not support KV connectors"),
        ({"ssm_dtype": "fp8", "prefix_caching": True}, "--no-enable-prefix-caching"),
    ],
)
def test_validator_rejects_what_the_op_cannot_run(sm100, overrides, match):
    with pytest.raises(ValueError, match=match):
        validate_gdp_replay(_vllm_config(**overrides))


@pytest.mark.parametrize(
    "overrides,warns",
    [({}, False), ({"stochastic_rounding": True}, True), ({"philox_rounds": 5}, True)],
)
def test_validator_warns_about_the_rounding_options_replay_ignores(
    sm100, caplog_vllm, disable_log_dedup, overrides, warns
):
    """Replay always rounds with a shared seed, so the Mamba options that pick
    the rounding are accepted but do not apply."""
    validate_gdp_replay(_vllm_config(**overrides))
    assert (
        "rounds its FP16 or BF16 checkpoint with a shared seed" in caplog_vllm.text
    ) is warns


@pytest.mark.parametrize(
    "use_replayssm,heads,expected",
    [(True, 16, True), (True, None, False), (False, 16, False)],
)
def test_replayssm_is_model_managed_only_on_models_that_declare_it(
    use_replayssm, heads, expected
):
    """`--use-replayssm` leaves ReplaySSM to the model only when the model class
    declares `manages_replayssm`, not for any model with GDP layers."""
    config = _vllm_config(heads=heads)
    config.cache_config.use_replayssm = use_replayssm
    assert VllmConfig.use_model_managed_replayssm.fget(config) is expected


@pytest.mark.parametrize("heads,expected", [(16, False), (None, True)])
def test_gdp_replay_stays_off_the_mamba2_flashinfer_replay(heads, expected):
    """`--mamba-backend flashinfer` selects Mamba-2's FlashInfer ReplaySSM
    (its page alignment and autotune runs) only on models without GDP layers."""
    config = _vllm_config(heads=heads)
    config.mamba_config = SimpleNamespace(backend=MambaBackendEnum.FLASHINFER)
    config.use_model_managed_replayssm = VllmConfig.use_model_managed_replayssm.fget(
        config
    )
    assert VllmConfig.use_flashinfer_replayssm.fget(config) is expected
