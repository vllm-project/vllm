# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GDP replay page (`--use-replayssm` on GDP layers) matches FlashInfer's
`gdp_conv_replay` contract: five states per block in the op's shapes and
dtypes, each starting 16-byte aligned in the packed page."""

from math import prod
from types import SimpleNamespace

import pytest
import torch

from vllm.config import KVTransferConfig, VllmConfig
from vllm.config.mamba import MambaBackendEnum
from vllm.model_executor.layers.mamba.abstract import get_mamba_num_speculative_blocks
from vllm.models.nemotron_shortcut.nvidia import gdp_replay as gdp_replay_module
from vllm.models.nemotron_shortcut.nvidia.gdp import (
    gdp_replay_conv_rows,
    gdp_replay_ring_slots,
    gdp_replay_state_dtype,
    gdp_replay_state_shape,
)
from vllm.models.nemotron_shortcut.nvidia.gdp_replay import (
    GdpReplayPage,
    validate_gdp_replay,
)
from vllm.v1.kv_cache_interface import MambaSpec

# The geometry the op supports: K / Q 128, V 64, 3 householder steps, width 4.
KEY_DIM, VALUE_DIM, HOUSEHOLDER, CONV_KERNEL = 128, 64, 3, 4


def _replay_shape(heads: int, tp_size: int, num_spec: int):
    return gdp_replay_state_shape(
        tp_size, heads, heads, KEY_DIM, VALUE_DIM, CONV_KERNEL, HOUSEHOLDER, num_spec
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


@pytest.mark.parametrize("ssm_dtype", ["auto", "float32"])
@pytest.mark.parametrize("num_spec", [0, 7])
@pytest.mark.parametrize("local_heads", [2, 10])
def test_replay_states_are_16_byte_aligned(local_heads, num_spec, ssm_dtype):
    """`bind_kv_cache` packs the states back to back, and the op needs every
    state, and the block stride, 16-byte aligned."""
    shapes = _replay_shape(local_heads, 1, num_spec)
    dtypes = gdp_replay_state_dtype(torch.bfloat16, "auto", ssm_dtype)
    offset = 0
    for shape, dtype in zip(shapes, dtypes, strict=True):
        assert offset % 16 == 0
        offset += prod(shape) * dtype.itemsize
    assert offset % 16 == 0


@pytest.mark.parametrize("ssm_dtype", ["auto", "float16", "bfloat16", "float32"])
def test_prefill_resumes_only_the_selected_checkpoints(ssm_dtype):
    """A chunk must resume from storage precision and leave adjacent pages intact."""
    spec = MambaSpec(
        block_size=16,
        shapes=_replay_shape(2, 1, 3),
        dtypes=gdp_replay_state_dtype(torch.bfloat16, "auto", ssm_dtype),
    )
    raw = torch.zeros(4, 1, 1, spec.page_size_bytes + 16, dtype=torch.int8)
    page = GdpReplayPage._make(spec.split_states(raw))
    slots = torch.tensor([3, 1], dtype=torch.int32)
    state = torch.linspace(-1, 1, 2 * 2 * 64 * 128).view(2, 2, 64, 128)
    page.store_checkpoint(slots, state)
    initial = page.load_checkpoint(slots.flip(0), torch.tensor([True, False]))
    expected = state[1].to(page.checkpoint.dtype).float()
    assert initial.dtype == torch.float32
    assert torch.equal(initial[0], expected)
    assert not initial[1].any()
    assert torch.equal(page.checkpoint[3], state[0].to(page.checkpoint.dtype))
    assert not raw[::2].any()
    assert not raw[..., spec.page_size_bytes :].any()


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
    kv_transfer: str | None = None,
    dtype=torch.bfloat16,
    conv_cache_dtype="auto",
    ubatching=False,
    adaptive_verification=False,
    stochastic_rounding=False,
    philox_rounds=0,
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
            KVTransferConfig(kv_connector=kv_transfer, kv_role="kv_both")
            if kv_transfer
            else None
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


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_validator_accepts_a_supported_config(sm100, prefix_caching):
    validate_gdp_replay(_vllm_config(prefix_caching=prefix_caching))


def _multi_connector(*names: str) -> KVTransferConfig:
    return KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [{"kv_connector": n, "kv_role": "kv_both"} for n in names]
        },
    )


@pytest.mark.parametrize(
    "names,match",
    [
        (("NixlConnector", "OffloadingConnector"), None),
        (("NixlConnector", "LMCacheConnectorV1"), "connectors, not"),
    ],
)
def test_validator_checks_every_connector_of_a_multi_connector(sm100, names, match):
    config = _vllm_config(prefix_caching=True)
    config.kv_transfer_config = _multi_connector(*names)
    if match is None:
        validate_gdp_replay(config)
    else:
        with pytest.raises(ValueError, match=match):
            validate_gdp_replay(config)


@pytest.mark.parametrize("connector", ["NixlConnector", "OffloadingConnector"])
def test_validator_accepts_nixl_and_offload_connectors(sm100, connector):
    validate_gdp_replay(_vllm_config(kv_transfer=connector, prefix_caching=True))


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
        ({"kv_transfer": "LMCacheConnectorV1"}, "connectors, not"),
        (
            {"kv_transfer": "OffloadingConnector", "prefix_caching": False},
            "enable prefix caching",
        ),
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
