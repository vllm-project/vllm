# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import logging
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch

from vllm.config import (
    LoadConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.models.utils import get_draft_quant_config
from vllm.platforms import current_platform

DEVICE_TYPE = current_platform.device_type
DEVICES = (
    [f"{DEVICE_TYPE}:{i}" for i in range(min(torch.accelerator.device_count(), 2))]
    if not current_platform.is_cpu()
    else ["cpu"]
)


# A quantized draft checkpoint's compressed-tensors config (W4A16, group 64): as
# in real checkpoints, its targets name the unfused projections.
_PROJ = r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
W4A16_QUANT_CONFIG = {
    "quant_method": "compressed-tensors",
    "format": "pack-quantized",
    "config_groups": {
        "group_0": {
            "format": "pack-quantized",
            "targets": [rf"re:.*layers\.\d+\.{_PROJ}$"],
            "weights": {
                "num_bits": 4,
                "type": "int",
                "symmetric": True,
                "strategy": "group",
                "group_size": 64,
                "dynamic": False,
            },
            "input_activations": None,
            "output_activations": None,
        }
    },
    "ignore": [],
}
TINY_QWEN3 = {
    "model_type": "qwen3",
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "vocab_size": 1024,
    "max_position_embeddings": 2048,
    "rms_norm_eps": 1e-6,
    "torch_dtype": "bfloat16",
}


def _model_dir(path: Path, **fields) -> str:
    path.mkdir()
    (path / "config.json").write_text(json.dumps(TINY_QWEN3 | fields))
    return str(path)


def _dflash_vllm_config(
    tmp_path: Path,
    draft_architecture: str,
    draft_quant: dict | None,
) -> VllmConfig:
    """A target and a DFlash draft built from config files only (no weights)."""
    target = ModelConfig(
        model=_model_dir(tmp_path / "target", architectures=["Qwen3ForCausalLM"]),
        skip_tokenizer_init=True,
    )
    draft_fields = {
        "architectures": [draft_architecture],
        "dflash_config": {"mask_token_id": 0, "target_layer_ids": [0, 1]},
        "block_size": 4,
    }
    if draft_quant is not None:
        draft_fields["quantization_config"] = draft_quant
    speculative_config = SpeculativeConfig(
        model=_model_dir(tmp_path / "draft", **draft_fields),
        method="dflash",
        num_speculative_tokens=3,
        target_model_config=target,
        target_parallel_config=ParallelConfig(),
    )
    return VllmConfig(
        model_config=target,
        speculative_config=speculative_config,
        load_config=LoadConfig(),
    )


def _weights(quant_config: CompressedTensorsConfig, layer_name: str):
    scheme = quant_config.get_scheme_dict(torch.nn.Module(), layer_name=layer_name)
    return scheme["weights"] if scheme is not None else None


@pytest.mark.parametrize("architecture", ["DFlashDraftModel", "DFlash2DraftModel"])
def test_get_draft_quant_config_quantizes_fused_layers(tmp_path, architecture):
    """A quantized draft's fused layers (qkv_proj, gate_up_proj) get the
    checkpoint's scheme, like the unfused ones.

    Regression test for #53116: the draft's quant config had no
    packed_modules_mapping, so fused layers matched no target and were
    built unquantized."""
    vllm_config = _dflash_vllm_config(tmp_path, architecture, W4A16_QUANT_CONFIG)

    quant_config = get_draft_quant_config(vllm_config)

    assert isinstance(quant_config, CompressedTensorsConfig)
    for layer in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj"):
        weights = _weights(quant_config, f"model.layers.0.{layer}")
        assert weights is not None, layer
        assert weights.num_bits == 4, layer
        assert weights.group_size == 64, layer


def test_get_draft_quant_config_unquantized_draft(tmp_path):
    """An unquantized draft has no quant config."""
    vllm_config = _dflash_vllm_config(tmp_path, "DFlashDraftModel", None)

    assert get_draft_quant_config(vllm_config) is None


def test_get_draft_quant_config_without_draft_model():
    mock_speculative_config = Mock(spec=SpeculativeConfig)
    mock_speculative_config.draft_model_config = None

    mock_vllm_config = Mock(spec=VllmConfig)
    mock_vllm_config.speculative_config = mock_speculative_config
    mock_vllm_config.load_config = Mock(spec=LoadConfig)

    result = get_draft_quant_config(mock_vllm_config)

    assert result is None


@pytest.fixture
def default_device(device):
    original = torch.get_default_device()
    torch.set_default_device(device)
    yield
    torch.set_default_device(original)


@torch.inference_mode()
@pytest.mark.parametrize("device", DEVICES)
def test_fc_layer_quant_config_usage(
    default_vllm_config, dist_init, device, default_device
) -> None:
    import torch

    from vllm.model_executor.layers.linear import ReplicatedLinear

    if current_platform.is_cuda_alike():
        torch.accelerator.set_device_index(device)

    input_size = 256
    output_size = 128

    fc_no_quant = ReplicatedLinear(
        input_size=input_size,
        output_size=output_size,
        bias=False,
        params_dtype=torch.float16,
        quant_config=None,
        prefix="fc",
    )

    assert fc_no_quant.quant_config is None
    assert fc_no_quant.input_size == input_size
    assert fc_no_quant.output_size == output_size

    mock_quant_config = Mock()
    mock_quant_config.online_quantization_config = None
    fc_with_quant = ReplicatedLinear(
        input_size=input_size,
        output_size=output_size,
        bias=False,
        params_dtype=torch.float16,
        quant_config=mock_quant_config,
        prefix="fc",
    )

    assert fc_with_quant.quant_config == mock_quant_config

    # Check forward pass
    x = torch.randn(2, input_size, dtype=torch.float16)
    output, _ = fc_no_quant(x)
    assert output.shape == (2, output_size)


def test_maybe_remap_kv_scale_name():
    from vllm.model_executor.model_loader.weight_utils import maybe_remap_kv_scale_name

    params_dict = {
        "layers.0.self_attn.kv_scale": Mock(),
        "layers.1.self_attn.kv_scale": Mock(),
    }

    name = "layers.0.self_attn.some_scale"
    remapped = maybe_remap_kv_scale_name(name, params_dict)

    assert remapped in params_dict or remapped == name or remapped is None


def test_eagle3_lm_head_receives_quant_config():
    """Eagle3LlamaForCausalLM must pass quant_config to ParallelLMHead.

    Without quant_config, quantized lm_head weights (e.g. INT8 per-channel)
    in Eagle3 drafter checkpoints fail to load because ParallelLMHead doesn't
    expect weight_packed tensors.
    """
    from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM

    mock_quant_config = Mock()

    mock_hf_config = Mock()
    mock_hf_config.draft_vocab_size = 1000
    mock_hf_config.hidden_size = 256
    mock_hf_config.vocab_size = 32000
    mock_hf_config.logit_scale = 1.0

    mock_vllm_config = Mock()
    mock_vllm_config.speculative_config.draft_model_config.hf_config = mock_hf_config
    mock_vllm_config.model_config.get_num_layers.return_value = 32

    with (
        patch("vllm.model_executor.models.llama_eagle3.LlamaModel") as MockModel,
        patch("vllm.model_executor.models.llama_eagle3.ParallelLMHead") as MockLMHead,
        patch("vllm.model_executor.models.llama_eagle3.LogitsProcessor"),
        patch(
            "vllm.model_executor.models.llama_eagle3.get_draft_quant_config",
            return_value=mock_quant_config,
        ),
    ):
        MockModel.return_value.use_aux_hidden_state = True

        Eagle3LlamaForCausalLM(vllm_config=mock_vllm_config)

        MockLMHead.assert_called_once()
        call_kwargs = MockLMHead.call_args.kwargs
        assert "quant_config" in call_kwargs, (
            "ParallelLMHead must receive quant_config for quantized lm_head weights"
        )
        assert call_kwargs["quant_config"] is mock_quant_config, (
            "ParallelLMHead must receive the draft model's quant_config"
        )


# ---------------------------------------------------------------------------
# Draft quant config promotion: drafts without a HF quantization_config are
# offered to the registered backends that override the
# from_draft_checkpoint hook.
# ---------------------------------------------------------------------------


@contextmanager
def _reset_promotion_candidates():
    """Isolate a test from the process-wide promotion candidate cache."""
    from vllm.model_executor.models import utils as models_utils

    saved = (
        models_utils._promotion_candidates,
        models_utils._promotion_candidates_registry,
    )
    models_utils._promotion_candidates = None
    models_utils._promotion_candidates_registry = ()
    try:
        yield
    finally:
        (
            models_utils._promotion_candidates,
            models_utils._promotion_candidates_registry,
        ) = saved


def _draft_vllm_config() -> Mock:
    mock_draft_model_config = Mock(spec=ModelConfig)
    mock_draft_model_config.model = "fake/draft"
    mock_draft_model_config.hf_config = Mock()
    mock_draft_model_config.revision = None

    mock_speculative_config = Mock(spec=SpeculativeConfig)
    mock_speculative_config.draft_model_config = mock_draft_model_config

    mock_vllm_config = Mock(spec=VllmConfig)
    mock_vllm_config.speculative_config = mock_speculative_config
    mock_vllm_config.load_config = Mock(spec=LoadConfig)
    return mock_vllm_config


def _fake_backend(
    *,
    claim: bool = False,
    error: Exception | None = None,
    override_hook: bool = True,
):
    """A QuantizationConfig subclass with a scripted promotion hook.

    With ``override_hook=False`` the class keeps the base class's default
    ``from_draft_checkpoint`` instead of overriding it.
    """

    class FakeBackend(QuantizationConfig):
        calls = 0

        def get_name(self):
            return "fake"

        def get_supported_act_dtypes(self):
            return [torch.float16]

        @classmethod
        def get_min_capability(cls):
            return 0

        @staticmethod
        def get_config_filenames():
            return []

        @classmethod
        def from_config(cls, config):
            return cls()

        def get_quant_method(self, layer, prefix):
            return None

        @classmethod
        def from_draft_checkpoint(cls, model_name, hf_config=None, revision=None):
            cls.calls += 1
            if error is not None:
                raise error
            return cls() if claim else None

    if not override_hook:
        del FakeBackend.from_draft_checkpoint
    return FakeBackend


def _promote_with_fake_registry(backends: dict) -> QuantizationConfig | None:
    """Run get_draft_quant_config with no HF quant config and a fake
    QUANTIZATION_METHODS registry mapping method names to backend classes
    (or to an exception, for a backend that fails to resolve)."""

    def lookup(method: str):
        backend = backends[method]
        if isinstance(backend, Exception):
            raise backend
        return backend

    with (
        _reset_promotion_candidates(),
        patch.object(VllmConfig, "get_quantization_config", return_value=None),
        patch(
            "vllm.model_executor.layers.quantization.QUANTIZATION_METHODS",
            list(backends),
        ),
        patch(
            "vllm.model_executor.layers.quantization.get_quantization_config",
            side_effect=lookup,
        ),
    ):
        return get_draft_quant_config(_draft_vllm_config())


def test_draft_quant_promotion_first_claiming_backend_wins():
    declines = _fake_backend()
    first = _fake_backend(claim=True)
    second = _fake_backend(claim=True)

    result = _promote_with_fake_registry(
        {"declines": declines, "first": first, "second": second}
    )

    assert isinstance(result, first)
    assert declines.calls == 1
    assert first.calls == 1
    # Registry order decides: a later claiming backend is never asked.
    assert second.calls == 0


def test_draft_quant_promotion_skips_failing_backends():
    raising = _fake_backend(error=RuntimeError("cannot read checkpoint"))
    claiming = _fake_backend(claim=True)

    result = _promote_with_fake_registry(
        {
            "raising": raising,
            "unresolvable": RuntimeError("no such method"),
            "claiming": claiming,
        }
    )

    assert isinstance(result, claiming)
    assert raising.calls == 1
    assert claiming.calls == 1


def test_draft_quant_promotion_no_claim_returns_none():
    result = _promote_with_fake_registry({"a": _fake_backend(), "b": _fake_backend()})

    assert result is None


def test_draft_quant_config_from_hf_skips_promotion():
    mock_quant_config = Mock()
    with (
        patch.object(
            VllmConfig, "get_quantization_config", return_value=mock_quant_config
        ),
        patch(
            "vllm.model_executor.models.utils._promote_draft_quant_config"
        ) as mock_promote,
    ):
        result = get_draft_quant_config(_draft_vllm_config())

    assert result is mock_quant_config
    mock_promote.assert_not_called()


def _candidates_with_fake_registry(backends: dict) -> list:
    """Run the promotion candidate scan against a fake registry (see
    _promote_with_fake_registry for the registry encoding)."""

    def lookup(method: str):
        backend = backends[method]
        if isinstance(backend, Exception):
            raise backend
        return backend

    from vllm.model_executor.models.utils import _draft_promotion_candidates

    with (
        patch(
            "vllm.model_executor.layers.quantization.QUANTIZATION_METHODS",
            list(backends),
        ),
        patch(
            "vllm.model_executor.layers.quantization.get_quantization_config",
            side_effect=lookup,
        ),
    ):
        return _draft_promotion_candidates()


def test_draft_promotion_candidates_only_include_hook_overrides():
    plain = _fake_backend(override_hook=False)
    overriding = _fake_backend(claim=True)

    with _reset_promotion_candidates():
        candidates = _candidates_with_fake_registry(
            {"plain": plain, "overriding": overriding, "broken": RuntimeError("x")}
        )

    # Backends that keep the default hook are never promotion candidates,
    # and a backend that fails to resolve is skipped, not fatal.
    assert candidates == [overriding]


def test_draft_promotion_candidates_refresh_when_registry_grows():
    first = _fake_backend(claim=True)
    second = _fake_backend(claim=True)

    with _reset_promotion_candidates():
        assert _candidates_with_fake_registry({"first": first}) == [first]
        # Registering another method (as a plugin would) invalidates the
        # cached scan instead of freezing the first result.
        assert _candidates_with_fake_registry({"first": first, "second": second}) == [
            first,
            second,
        ]


# ---------------------------------------------------------------------------
# DFlash load_weights filter: only a stale unquantized .weight entry with a
# quantized sibling is dropped; everything else streams through untouched.
# ---------------------------------------------------------------------------

_DFLASH_PARAM_NAMES = {
    "layers.0.self_attn.qkv_proj.trellis",
    "layers.0.self_attn.qkv_proj.suh",
    "layers.0.self_attn.qkv_proj.svh",
    "layers.0.self_attn.o_proj.weight",
    "layers.0.mlp.gate_up_proj.trellis",
    "layers.0.mlp.gate_up_proj.suh",
    "layers.0.mlp.gate_up_proj.svh",
    "embed_tokens.weight",
}


def _dflash_filter(stream):
    from vllm.model_executor.models.qwen3_dflash import (
        DFlashQwen3Model,
        _drop_stale_unquantized_weights,
    )

    return _drop_stale_unquantized_weights(
        stream, DFlashQwen3Model.hf_to_vllm_mapper, _DFLASH_PARAM_NAMES
    )


def test_dflash_filter_drops_only_stale_unquantized_weights(caplog):
    tensor = torch.zeros(1)
    stream = iter(
        [
            # Stale .weight next to the layer's quantized storage: dropped.
            ("layers.0.self_attn.q_proj.weight", tensor),
            # The quantized storage itself: kept.
            ("layers.0.self_attn.q_proj.trellis", tensor),
            # A typo'd key is not the filter's business: kept, so the loader
            # raises on it exactly as it did before the filter existed.
            ("layers.0.self_attn.q_prjo.trellis", tensor),
            # A real unquantized parameter: kept.
            ("layers.0.self_attn.o_proj.weight", tensor),
            # Stale .weight behind a stacked (gate/up) mapping: dropped.
            ("layers.0.mlp.gate_proj.weight", tensor),
            ("layers.0.mlp.gate_proj.trellis", tensor),
            # A .weight with no quantized sibling anywhere: kept.
            ("layers.1.self_attn.q_proj.weight", tensor),
            # Buffers are not parameters but load fine: kept.
            ("rotary_emb.inv_freq", tensor),
        ]
    )

    with caplog.at_level(
        logging.WARNING, logger="vllm.model_executor.models.qwen3_dflash"
    ):
        kept = [name for name, _ in _dflash_filter(stream)]

    assert kept == [
        "layers.0.self_attn.q_proj.trellis",
        "layers.0.self_attn.q_prjo.trellis",
        "layers.0.self_attn.o_proj.weight",
        "layers.0.mlp.gate_proj.trellis",
        "layers.1.self_attn.q_proj.weight",
        "rotary_emb.inv_freq",
    ]
    assert "Dropped 2 stale unquantized weight(s)" in caplog.text


def test_dflash_filter_streams_weights():
    pulled = 0

    def stream():
        nonlocal pulled
        for _ in range(10):
            pulled += 1
            yield ("layers.0.self_attn.o_proj.weight", torch.zeros(1))

    result = _dflash_filter(stream())

    # A lazy iterator, not a materialized list: pulling one entry from the
    # filter pulls exactly one entry from the source stream.
    assert iter(result) is result
    next(result)
    assert pulled == 1


# ---------------------------------------------------------------------------
# DFlashQwen3Model must resolve the draft's own quant config itself: the
# vllm_config it is handed derives from the target's config, so its
# quant_config field holds the target's config unless a caller overwrote it.
# ---------------------------------------------------------------------------


class _StubDFlashDecoderLayer(torch.nn.Module):
    """Construction-only decoder layer stand-in (no attention internals)."""

    def __init__(self, *args, **kwargs):
        super().__init__()


def _dflash_hf_config():
    from transformers import Qwen3Config

    hf_config = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        max_position_embeddings=256,
    )
    hf_config.eagle_config = {}
    hf_config.dflash_config = {"use_aux_hidden_state": False}
    return hf_config


def _construct_dflash_model(mock_vllm_config, draft_quant_config):
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model

    with (
        patch(
            "vllm.model_executor.models.qwen3_dflash.get_draft_quant_config",
            return_value=draft_quant_config,
        ) as mock_resolve,
        patch(
            "vllm.model_executor.models.qwen3_dflash.get_current_vllm_config",
            return_value=mock_vllm_config,
        ),
        patch(
            "vllm.model_executor.models.qwen3_dflash.VocabParallelEmbedding",
            side_effect=lambda num_embeddings, embedding_dim, prefix="": (
                torch.nn.Embedding(num_embeddings, embedding_dim)
            ),
        ),
        patch(
            "vllm.model_executor.models.qwen3_dflash.RMSNorm",
            side_effect=lambda hidden_size, eps=None: torch.nn.Identity(),
        ),
        patch.object(DFlashQwen3Model, "decoder_layer_cls", _StubDFlashDecoderLayer),
    ):
        model = DFlashQwen3Model(vllm_config=mock_vllm_config)
    return model, mock_resolve


@pytest.mark.parametrize("draft_quant_config", [Mock(name="draft"), None])
def test_dflash_model_ignores_target_quant_config(draft_quant_config):
    """Regression test: with the target's quant config sitting in
    vllm_config.quant_config (a dataclasses.replace copy that no caller
    overwrote), the model must still end up with the draft's own resolved
    config, including None for an unquantized draft."""
    mock_vllm_config = Mock()
    mock_vllm_config.speculative_config.draft_model_config.hf_config = (
        _dflash_hf_config()
    )
    mock_vllm_config.model_config.dtype = torch.bfloat16
    mock_vllm_config.quant_config = Mock(name="target")

    model, mock_resolve = _construct_dflash_model(mock_vllm_config, draft_quant_config)

    mock_resolve.assert_called_once_with(mock_vllm_config)
    assert model.quant_config is draft_quant_config


def test_dflash_lm_head_resolves_its_own_quant_config():
    """DFlashQwen3ForCausalLM must not alias the inner model's quant_config
    onto itself or lm_head: lm_head resolves its own config, so it never
    shares the object the inner model already passed through
    apply_vllm_mapper, and is_layer_skipped("lm_head") sees the same
    unmutated config as on main."""
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3ForCausalLM

    model_quant_config = Mock(name="model")
    lm_head_quant_config = Mock(name="lm_head")

    mock_hf_config = Mock()
    mock_hf_config.draft_vocab_size = 1000
    mock_hf_config.vocab_size = 1000
    mock_hf_config.hidden_size = 256
    mock_hf_config.logit_scale = 1.0
    mock_hf_config.has_own_lm_head = True

    mock_vllm_config = Mock()
    mock_vllm_config.speculative_config.draft_model_config.hf_config = mock_hf_config
    mock_vllm_config.model_config.get_total_num_hidden_layers.return_value = 32
    mock_vllm_config.model_config.get_vocab_size.return_value = 1000

    mock_inner_model = Mock()
    mock_inner_model.quant_config = model_quant_config

    with (
        patch.object(DFlashQwen3ForCausalLM, "model_cls") as MockModelCls,
        patch("vllm.model_executor.models.qwen3_dflash.ParallelLMHead") as MockLMHead,
        patch("vllm.model_executor.models.qwen3_dflash.LogitsProcessor"),
        patch(
            "vllm.model_executor.models.qwen3_dflash.get_draft_quant_config",
            return_value=lm_head_quant_config,
        ) as mock_resolve,
    ):
        MockModelCls.return_value = mock_inner_model
        model = DFlashQwen3ForCausalLM(vllm_config=mock_vllm_config)

    mock_resolve.assert_called_once_with(mock_vllm_config)
    call_kwargs = MockLMHead.call_args.kwargs
    assert call_kwargs["quant_config"] is lm_head_quant_config
    assert call_kwargs["quant_config"] is not model_quant_config
    assert not hasattr(model, "quant_config")
