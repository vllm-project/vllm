# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for draft config overrides used by SpeculativeConfig.

Callable `hf_overrides` on the target model config (e.g. the
`dummy_hf_overrides` shrink used by `tests/models/test_initialization.py`)
must also be applied when building the draft `ModelConfig`. Otherwise a
draft belonging to a large target model is instantiated at full size even
when the target itself is shrunk — which is what kept spec-decode archs like
`EagleMistralLarge3ForCausalLM` stuck at `is_available_online=False`
("TODO: revert once figuring out OOM in CI").
"""

import functools
import json
from unittest.mock import MagicMock, patch

import pytest
from transformers import AutoConfig, Glm5NextConfig, PreTrainedConfig

from vllm.config.model import ModelConfig
from vllm.config.parallel import ParallelConfig
from vllm.config.speculative import SpeculativeConfig

_YARN_ROPE_PARAMETERS = {
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "rope_type": "yarn",
    "rope_theta": 10_000_000,
    "partial_rotary_factor": 0.25,
    "factor": 4.0,
    "original_max_position_embeddings": 262_144,
}


def _make_hf_config(**kwargs) -> PreTrainedConfig:
    """Create a mock PreTrainedConfig with optional overrides."""
    defaults = dict(
        architectures=["LlamaForCausalLM"],
        model_type="llama",
        num_hidden_layers=64,
    )
    defaults.update(kwargs)
    return PreTrainedConfig(**defaults)


@pytest.mark.cpu_test
def test_non_rope_dict_overrides_are_not_forwarded_to_draft():
    """Non-rope dict patches stay target-only; the draft keeps arch mapping."""
    composed = SpeculativeConfig.compose_draft_hf_overrides({"num_hidden_layers": 1})
    hf_config = composed(_make_hf_config(model_type="deepseek_v3"))
    assert hf_config.architectures == ["DeepSeekMTPModel"]
    assert getattr(hf_config, "num_hidden_layers", None) != 1


@pytest.mark.cpu_test
def test_max_position_embeddings_dict_override_stays_target_only():
    """Independent drafts must keep the max-model-len clamp (#63909 regression)."""
    composed = SpeculativeConfig.compose_draft_hf_overrides(
        {"max_position_embeddings": 1234}
    )
    hf_config = composed(_make_hf_config(model_type="deepseek_v3"))
    assert hf_config.architectures == ["DeepSeekMTPModel"]
    assert getattr(hf_config, "max_position_embeddings", None) != 1234


@pytest.mark.cpu_test
@pytest.mark.parametrize("aux_hidden_state", ["hc_mean", "hc_mix"])
def test_aux_hidden_state_dict_override_is_forwarded_to_draft(
    aux_hidden_state: str,
):
    """Draft-consumed `aux_hidden_state` overrides reach the draft config."""
    composed = SpeculativeConfig.compose_draft_hf_overrides(
        {"aux_hidden_state": aux_hidden_state, "num_hidden_layers": 1}
    )
    hf_config = composed(
        _make_hf_config(
            architectures=["DFlash2DraftModel"],
            model_type="dflash2",
        )
    )
    assert getattr(hf_config, "aux_hidden_state", None) == aux_hidden_state
    assert getattr(hf_config, "num_hidden_layers", None) != 1


@pytest.mark.cpu_test
def test_none_overrides_fall_back_to_arch_mapping():
    """None overrides fall back directly to the architecture mapping."""
    composed = SpeculativeConfig.compose_draft_hf_overrides(None)
    hf_config = composed(_make_hf_config(model_type="deepseek_v3"))
    assert hf_config.architectures == ["DeepSeekMTPModel"]


_DSPARK_CONFIG = "vllm.v1.worker.gpu.spec_decode.dspark.config.DSparkSpeculatorConfig"
_SELF_CONTAINED_DRAFT_SPECULATORS = {
    "Gemma4DSparkModel": _DSPARK_CONFIG,
    "DSparkMiniMaxDraftModel": _DSPARK_CONFIG,
}


def _make_speculative_config(
    hf_kwargs: dict,
    architecture: str,
    target_model: str = "target",
    **speculative_kwargs,
) -> SpeculativeConfig:
    hf_config = SpeculativeConfig.hf_config_override(_make_hf_config(**hf_kwargs))
    draft = MagicMock(
        hf_config=hf_config,
        hf_text_config=hf_config,
        architectures=hf_config.architectures,
        max_model_len=128,
        # Self-contained DSpark draft models declare their speculator.
        speculator_config_class=_SELF_CONTAINED_DRAFT_SPECULATORS.get(
            hf_config.architectures[0]
        ),
    )
    draft.registry.inspect_model_cls.return_value = (None, architecture)
    target = MagicMock(
        model=target_model, max_model_len=128, quantization=None, hf_overrides={}
    )
    target.hf_config.model_type = hf_kwargs["model_type"]
    target.using_transformers_backend.return_value = False
    speculative_kwargs.setdefault("model", "draft")

    with patch("vllm.config.ModelConfig", return_value=draft):
        return SpeculativeConfig(
            **speculative_kwargs,
            target_model_config=target,
            target_parallel_config=ParallelConfig(),
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("hf_kwargs", "n_predict", "architecture"),
    [
        (
            dict(
                model_type="deepseek_v4",
                num_nextn_predict_layers=3,
                dspark_block_size=5,
            ),
            3,
            "DSparkDraftModel",
        ),
        (
            dict(
                model_type="deepseek_v41",
                num_nextn_predict_layers=3,
                dspark_block_size=5,
            ),
            3,
            "DSparkV41DraftModel",
        ),
        (
            dict(
                model_type="gemma4_text",
                architectures=["Gemma4DSparkModel"],
                block_size=5,
            ),
            None,
            "Gemma4DSparkModel",
        ),
    ],
)
@pytest.mark.parametrize("speculative_kwargs", [{"num_speculative_tokens": 5}, {}])
def test_dspark_width_is_independent_of_mtp_stages(
    hf_kwargs, n_predict, architecture, speculative_kwargs
):
    config = _make_speculative_config(
        hf_kwargs, architecture, method="dspark", **speculative_kwargs
    )

    assert config.num_speculative_tokens == 5
    assert getattr(config.draft_model_config.hf_config, "n_predict", None) == n_predict
    assert config.draft_model_config.hf_config.architectures == [architecture]


@pytest.mark.cpu_test
@pytest.mark.parametrize("case", ["embedded", "independent"])
def test_dspark_online_targets(tmp_path, case):
    """An embedded DeepSeek DSpark draft takes the target's online targets; a
    separate draft checkpoint does not."""
    from vllm.config import LoadConfig
    from vllm.config.quantization import resolve_quantization_config
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.online.fp8 import (
        Fp8PerBlockOnlineMoEMethod,
    )
    from vllm.model_executor.model_loader.weight_utils import get_quant_config

    config = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "num_hidden_layers": 4,
            "hidden_size": 512,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "vocab_size": 1024,
            "max_position_embeddings": 1024,
            "num_nextn_predict_layers": 1,
            "dspark_block_size": 5,
        },
    }
    for name in ("target", "independent"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(config))
    target = ModelConfig(
        model=str(tmp_path / "target"),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        quantization_config=resolve_quantization_config(
            None, {"targets": {"*ffn.experts*": "fp8_per_block"}}
        ),
    )
    spec = SpeculativeConfig(
        method="dspark",
        model=str(tmp_path / "independent") if case == "independent" else None,
        num_speculative_tokens=5,
        target_model_config=target,
        target_parallel_config=ParallelConfig(),
    )
    draft = spec.draft_model_config
    online = get_quant_config(draft, LoadConfig()).online_quantization_config
    if case == "embedded":
        assert online is not None
        selected = online.resolve_quant_method_cls(
            RoutedExperts, "model.layers.4.ffn.experts"
        )
        assert selected is not None and selected[-1] is Fp8PerBlockOnlineMoEMethod
    else:
        assert online is None


def _make_minimax_dspark_hf_kwargs() -> dict:
    return dict(
        model_type="minimax_m3_vl",
        architectures=["DSparkMiniMaxDraftModel"],
        quantization_config={
            "quant_method": "mxfp8",
            "ignored_layers": ["language_model.model.dspark.fc"],
        },
        text_config=_make_hf_config(
            architectures=["DSparkMiniMaxDraftModel"],
            model_type="",
            num_hidden_layers=5,
            dspark_block_size=7,
            dspark_markov_rank=256,
            dflash_config={"block_size": 7},
        ),
    )


@pytest.mark.cpu_test
def test_minimax_dspark_draft_promotes_text_config():
    """The MiniMax DSpark draft ships a VL wrapper config. It must keep its own
    draft class (not MiniMax MTP or DeepSeek DSpark), with the DSpark keys and
    the wrapper's quantization config on the promoted text config."""
    hf_kwargs = _make_minimax_dspark_hf_kwargs()
    config = _make_speculative_config(
        hf_kwargs, "DSparkMiniMaxDraftModel", method="dspark"
    )

    hf_config = config.draft_model_config.hf_config
    assert hf_config is hf_kwargs["text_config"]
    assert hf_config.architectures == ["DSparkMiniMaxDraftModel"]
    assert config.num_speculative_tokens == 7
    assert hf_config.quantization_config == hf_kwargs["quantization_config"]
    assert hf_config.markov_rank == 256
    assert hf_config.dflash_config["causal"] is False


@pytest.mark.cpu_test
def test_minimax_dspark_defaults_to_dspark_subfolder(tmp_path):
    """With only method="dspark", MiniMax-M3 loads the draft checkpoint shipped
    in the target's dspark/ subfolder, with its own quantization config."""
    (tmp_path / "dspark").mkdir()
    (tmp_path / "dspark" / "config.json").write_text("{}")
    config = _make_speculative_config(
        _make_minimax_dspark_hf_kwargs(),
        "DSparkMiniMaxDraftModel",
        target_model=str(tmp_path),
        model=None,
        method="dspark",
    )

    assert config.model == str(tmp_path / "dspark")
    assert config.quantization is None
    assert config.num_speculative_tokens == 7


@pytest.mark.cpu_test
def test_minimax_dspark_without_subfolder_raises(tmp_path):
    with pytest.raises(ValueError, match="no draft checkpoint in the 'dspark/'"):
        _make_speculative_config(
            _make_minimax_dspark_hf_kwargs(),
            "DSparkMiniMaxDraftModel",
            target_model=str(tmp_path),
            model=None,
            method="dspark",
        )


_EAGLE3_TARGET_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 16,
    "vocab_size": 1000,
    "max_position_embeddings": 128,
}

_EAGLE3_DRAFT_CONFIG = {
    **_EAGLE3_TARGET_CONFIG,
    "architectures": ["Eagle3LlamaForCausalLM"],
    "num_hidden_layers": 1,
    "draft_vocab_size": 500,
    "target_hidden_size": 64,
    "eagle_config": {
        "use_aux_hidden_state": True,
        "eagle_aux_hidden_state_layer_ids": [1, 2, 3],
    },
}


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "draft_dir,subfolder",
    [("eagle3", None), ("draft", "draft")],
    ids=["method-default", "explicit"],
)
def test_draft_from_target_subfolder(tmp_path, draft_dir, subfolder):
    """Without `model`, the draft is taken from `subfolder` of the target
    checkpoint, which defaults to the method name."""
    (tmp_path / "config.json").write_text(json.dumps(_EAGLE3_TARGET_CONFIG))
    (tmp_path / draft_dir).mkdir()
    (tmp_path / draft_dir / "config.json").write_text(json.dumps(_EAGLE3_DRAFT_CONFIG))
    target = ModelConfig(
        model=str(tmp_path),
        tokenizer=str(tmp_path),
        skip_tokenizer_init=True,
        max_model_len=128,
    )

    spec = SpeculativeConfig(
        method="eagle3",
        subfolder=subfolder,
        num_speculative_tokens=3,
        target_model_config=target,
        target_parallel_config=ParallelConfig(),
    )

    assert spec.model == str(tmp_path / draft_dir)
    assert spec.draft_model_config.hf_config.architectures == ["Eagle3LlamaForCausalLM"]


@pytest.mark.cpu_test
def test_mtp_stages_are_independent_of_dspark_width():
    hf_kwargs = dict(
        model_type="deepseek_v4", num_nextn_predict_layers=3, dspark_block_size=5
    )
    config = _make_speculative_config(
        hf_kwargs, "DeepSeekV4MTPModel", method="mtp", num_speculative_tokens=6
    )

    assert config.num_speculative_tokens == 6
    assert config.draft_model_config.hf_config.n_predict == 3
    assert config.draft_model_config.hf_config.architectures == ["DeepSeekV4MTPModel"]

    with pytest.raises(ValueError, match="must be divisible by n_predict=3"):
        _make_speculative_config(
            hf_kwargs, "DeepSeekV4MTPModel", method="mtp", num_speculative_tokens=5
        )


@pytest.mark.cpu_test
def test_dict_yarn_overrides_reach_the_draft_config():
    """CLI nested YaRN overrides must apply when the draft has text_config."""
    composed = SpeculativeConfig.compose_draft_hf_overrides(
        {"text_config": {"rope_parameters": _YARN_ROPE_PARAMETERS}}
    )
    nested = PreTrainedConfig(
        architectures=["LlamaForCausalLM"],
        model_type="llama",
        num_hidden_layers=4,
    )
    base = PreTrainedConfig(
        architectures=["LlamaForCausalLM"],
        model_type="llama",
        num_hidden_layers=4,
        text_config=nested,
    )
    hf_config = composed(base)
    text_cfg = getattr(hf_config, "text_config", None)
    assert text_cfg is not None
    rope = getattr(text_cfg, "rope_parameters", None)
    assert rope is not None
    assert rope["rope_type"] == "yarn"
    assert rope["factor"] == 4.0


@pytest.mark.cpu_test
def test_nested_overrides_skip_flat_draft_config():
    """External flat drafters must not get a bare text_config dict."""
    composed = SpeculativeConfig.compose_draft_hf_overrides(
        {"text_config": {"rope_parameters": _YARN_ROPE_PARAMETERS}}
    )
    hf_config = composed(_make_hf_config(model_type="llama"))
    # flat llama config has no text_config; nested key must be skipped
    assert getattr(hf_config, "text_config", None) is None


@pytest.mark.cpu_test
def test_top_level_rope_parameters_replace_on_draft():
    """Top-level rope keys reach the draft; unrelated keys stay target-only."""
    composed = SpeculativeConfig.compose_draft_hf_overrides(
        {
            "num_hidden_layers": 1,
            "rope_parameters": _YARN_ROPE_PARAMETERS,
        }
    )
    hf_config = composed(_make_hf_config(model_type="deepseek_v3"))
    assert hf_config.architectures == ["DeepSeekMTPModel"]
    assert getattr(hf_config, "num_hidden_layers", None) != 1
    rope = getattr(hf_config, "rope_parameters", None)
    assert rope is not None
    assert rope["rope_type"] == "yarn"
    assert rope["factor"] == 4.0


@pytest.mark.cpu_test
def test_callable_overrides_reach_the_draft_config():
    """A callable override (config-to-config transform) composes with the
    architecture-mapping override and is applied to the draft config."""

    def shrink(hf_config: PreTrainedConfig) -> PreTrainedConfig:
        hf_config.num_hidden_layers = 1
        return hf_config

    composed = SpeculativeConfig.compose_draft_hf_overrides(shrink)
    assert composed is not SpeculativeConfig.hf_config_override

    out = composed(_make_hf_config())
    # The shrink transform must have been applied to the draft config.
    assert out.num_hidden_layers == 1


@pytest.mark.cpu_test
def test_arch_mapping_applies_before_callable_override():
    """The static arch-mapping override runs first, so the user callable
    observes (and may adjust) the post-mapping config."""
    seen_architectures: list[str] = []

    def record(hf_config: PreTrainedConfig) -> PreTrainedConfig:
        seen_architectures.append(hf_config.architectures[0])
        return hf_config

    composed = SpeculativeConfig.compose_draft_hf_overrides(record)

    # MiMo is one of the arch-mapped model types: hf_config_override
    # rewrites architectures to ["MiMoMTPModel"].
    mimo = _make_hf_config(
        architectures=["MiMoForCausalLM"],
        model_type="mimo",
        num_nextn_predict_layers=1,
    )
    composed(mimo)
    assert seen_architectures == ["MiMoMTPModel"]


@pytest.mark.cpu_test
def test_inkling_override_exposes_all_mtp_depths():
    """Verify Inkling MTP overrides expose all draft depths without clamping."""
    text_config = _make_hf_config(
        architectures=["InklingForCausalLM"],
        model_type="inkling_text",
        local_layer_ids=[1, 3],
    )
    config = _make_hf_config(
        architectures=["InklingForConditionalGeneration"],
        model_type="inkling_mm_model",
        text_config=text_config,
        mtp_config={
            "num_nextn_predict_layers": 8,
            "local_layer_ids": [0, 2, 4],
        },
    )

    out = SpeculativeConfig.hf_config_override(config)

    assert out is text_config
    assert out.model_type == "inkling_mtp"
    assert out.architectures == ["InklingMTPModel"]
    # Multi-module MTP: every checkpoint depth is exposed (module i drafts
    # speculative token i), no longer clamped to the first depth.
    assert out.n_predict == 8
    assert out.num_nextn_predict_layers == 8
    assert out.chain_hidden_post_norm is False
    assert out.local_layer_ids == [0, 2, 4]


def _module_level_shrink(hf_config: PreTrainedConfig) -> PreTrainedConfig:
    """Helper transform to shrink layers for pickling tests."""
    hf_config.num_hidden_layers = 1
    return hf_config


@pytest.mark.cpu_test
def test_composed_override_is_picklable():
    """The draft `ModelConfig` is sent to spawned engine-core processes, so
    the composed override must be picklable. A nested local closure is not
    (it raised `Can't get local object` on DFlashDraftModel); a
    `functools.partial` over a module-referenceable static method is.
    Guard against regressing to a closure."""
    composed = SpeculativeConfig.compose_draft_hf_overrides(_module_level_shrink)

    assert isinstance(composed, functools.partial)
    assert composed.func is SpeculativeConfig._apply_composed_hf_override

    out = composed(_make_hf_config())
    assert out.num_hidden_layers == 1


def _make_mtp_speculative_config(
    override: bool | None,
    checkpoint_value: bool,
) -> SpeculativeConfig:
    """Helper to construct an MTP SpeculativeConfig for index share testing."""
    draft_hf_config = _make_hf_config(
        architectures=["Qwen4ExpMTP"],
        model_type="qwen4_exp_mtp",
        n_predict=1,
        index_share_for_mtp_iteration=checkpoint_value,
    )
    draft_model_config = MagicMock(
        model="draft",
        hf_config=draft_hf_config,
        hf_text_config=draft_hf_config,
        architectures=draft_hf_config.architectures,
        max_model_len=128,
        speculator_config_class=None,
    )
    target_model_config = MagicMock(
        model="target",
        max_model_len=128,
        quantization=None,
        hf_overrides={},
    )
    target_model_config.using_transformers_backend.return_value = False

    with patch("vllm.config.ModelConfig", return_value=draft_model_config):
        return SpeculativeConfig(
            model="draft",
            method="mtp",
            num_speculative_tokens=1,
            index_share_for_mtp_iteration=override,
            target_model_config=target_model_config,
            target_parallel_config=ParallelConfig(),
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("override", "checkpoint_value", "expected"),
    [(None, True, True), (False, True, False), (True, False, True)],
)
def test_mtp_index_share_override(
    override: bool | None, checkpoint_value: bool, expected: bool
):
    """Verify that index_share_for_mtp_iteration can be overridden on draft
    hf_config."""
    speculative_config = _make_mtp_speculative_config(override, checkpoint_value)
    assert (
        speculative_config.draft_model_config.hf_config.index_share_for_mtp_iteration
        is expected
    )


@pytest.mark.cpu_test
def test_glm5_next_mtp_override_promotes_index_share():
    """The flag lives on text_config, but the MTP proposers read the draft config."""
    config = Glm5NextConfig(
        architectures=["Glm5NextForConditionalGeneration"],
        text_config={
            "num_nextn_predict_layers": 1,
            "index_share_for_mtp_iteration": True,
        },
    )

    draft_config = SpeculativeConfig.hf_config_override(config)

    assert draft_config.architectures == ["Glm5NextMTPModel"]
    assert draft_config.n_predict == 1
    assert draft_config.index_share_for_mtp_iteration is True


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("model_type", "model_impl", "architecture"),
    [
        ("glm4_moe", "transformers", "TransformersMoEForMTP"),
        ("glm4_moe", "auto", "Glm4MoeMTPModel"),
        # Does not follow the Transformers MTP standard (no `num_mtp_layers`)
        ("qwen3_next", "transformers", "Qwen3NextMTP"),
    ],
)
def test_mtp_draft_architecture_follows_target_model_impl(
    tmp_path, model_type: str, model_impl: str, architecture: str
):
    """The MTP draft of a Transformers backend target uses the Transformers backend
    too if the model follows the Transformers MTP standard, while other targets keep
    their native MTP draft."""
    config = AutoConfig.for_model(model_type, num_nextn_predict_layers=1)
    config.architectures = [config.__class__.__name__.replace("Config", "ForCausalLM")]
    config.save_pretrained(tmp_path)
    target = ModelConfig(str(tmp_path), model_impl=model_impl, skip_tokenizer_init=True)

    speculative_config = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=1,
        target_model_config=target,
        target_parallel_config=ParallelConfig(),
    )

    assert speculative_config.method == "mtp"
    draft = speculative_config.draft_model_config
    assert draft.architecture == architecture
    assert draft.hf_config.n_predict == 1


@pytest.mark.cpu_test
@pytest.mark.parametrize("model_param", [None, "draft_model"])
def test_mtp_num_speculative_tokens_default_from_n_predict(model_param: str | None):
    """Verify that when num_speculative_tokens is not provided, SpeculativeConfig
    derives draft model from target if omitted, and defaults num_speculative_tokens
    from the draft model config's n_predict without raising TypeError."""
    draft_hf_config = _make_hf_config(
        architectures=["Qwen4ExpMTP"],
        model_type="qwen4_exp_mtp",
        n_predict=1,
    )
    draft_model_config = MagicMock(
        model=model_param or "target_model_weights",
        hf_config=draft_hf_config,
        architectures=draft_hf_config.architectures,
        max_model_len=128,
        speculator_config_class=None,
    )
    target_model_config = MagicMock(
        model="target_model",
        model_weights="target_model_weights",
        max_model_len=128,
        quantization=None,
        hf_overrides={},
    )
    target_model_config.using_transformers_backend.return_value = False

    with patch("vllm.config.ModelConfig", return_value=draft_model_config):
        spec_config = SpeculativeConfig(
            model=model_param,
            method="mtp",
            num_speculative_tokens=None,
            target_model_config=target_model_config,
            target_parallel_config=ParallelConfig(),
        )

    expected_model = model_param or "target_model_weights"
    assert spec_config.model == expected_model
    assert spec_config.num_speculative_tokens == 1
    assert spec_config.method == "mtp"


@pytest.mark.cpu_test
def test_mtp_num_speculative_tokens_warning_when_defaulted_above_one(caplog):
    """Verify that when num_speculative_tokens is omitted but defaults to
    n_predict > 1 for MTP, the multiple-forward warning is emitted."""
    import logging

    vllm_logger = logging.getLogger("vllm")
    old_propagate = vllm_logger.propagate
    vllm_logger.propagate = True

    draft_hf_config = _make_hf_config(
        architectures=["Qwen4ExpMTP"],
        model_type="qwen4_exp_mtp",
        n_predict=2,
    )
    draft_model_config = MagicMock(
        model="target_model_weights",
        hf_config=draft_hf_config,
        architectures=draft_hf_config.architectures,
        max_model_len=128,
        speculator_config_class=None,
    )
    target_model_config = MagicMock(
        model="target_model",
        model_weights="target_model_weights",
        max_model_len=128,
        quantization=None,
        hf_overrides={},
    )
    target_model_config.using_transformers_backend.return_value = False

    try:
        with (
            patch(
                "vllm.config.ModelConfig",
                return_value=draft_model_config,
            ),
            caplog.at_level("WARNING"),
        ):
            spec_config = SpeculativeConfig(
                model=None,
                method="mtp",
                num_speculative_tokens=None,
                target_model_config=target_model_config,
                target_parallel_config=ParallelConfig(),
            )
    finally:
        vllm_logger.propagate = old_propagate

    assert spec_config.num_speculative_tokens == 2
    assert any(
        "Enabling num_speculative_tokens > 1 will run multiple times" in record.message
        for record in caplog.records
    )


@pytest.mark.cpu_test
def test_mtp_num_speculative_tokens_missing_n_predict_raises_value_error():
    """Verify that when num_speculative_tokens is omitted and draft config
    does not specify n_predict, a clear ValueError is raised instead of TypeError."""
    draft_hf_config = _make_hf_config(
        architectures=["Qwen4ExpMTP"],
        model_type="qwen4_exp_mtp",
        n_predict=None,
    )
    draft_model_config = MagicMock(
        model="target_model_weights",
        hf_config=draft_hf_config,
        architectures=draft_hf_config.architectures,
        max_model_len=128,
        speculator_config_class=None,
    )
    target_model_config = MagicMock(
        model="target_model",
        model_weights="target_model_weights",
        max_model_len=128,
        quantization=None,
        hf_overrides={},
    )
    target_model_config.using_transformers_backend.return_value = False

    with (
        patch("vllm.config.ModelConfig", return_value=draft_model_config),
        pytest.raises(
            ValueError,
            match="num_speculative_tokens` was not provided",
        ),
    ):
        SpeculativeConfig(
            model=None,
            method="mtp",
            num_speculative_tokens=None,
            target_model_config=target_model_config,
            target_parallel_config=ParallelConfig(),
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("model_param", [None, "draft_model"])
@pytest.mark.parametrize("block_size_key", ["block_size", "dspark_block_size"])
def test_dspark_num_speculative_tokens_default_from_block_size(
    model_param: str | None, block_size_key: str
):
    """Verify that when num_speculative_tokens is omitted, DSpark configurations
    providing only block_size or dspark_block_size default num_speculative_tokens
    properly without raising ValueError, across both explicit and omitted models."""
    draft_hf_config = _make_hf_config(
        architectures=["Qwen3OmniDSparkModel"],
        model_type="qwen3",
        **{block_size_key: 5},
    )
    expected_model = model_param or "target_model"
    draft_model_config = MagicMock(
        model=expected_model,
        hf_config=draft_hf_config,
        architectures=draft_hf_config.architectures,
        max_model_len=128,
        speculator_config_class=_SELF_CONTAINED_DRAFT_SPECULATORS.get(
            draft_hf_config.architectures[0]
        ),
    )
    target_model_config = MagicMock(
        model="target_model",
        max_model_len=128,
        quantization=None,
        hf_overrides={},
    )

    with (
        patch("vllm.config.ModelConfig", return_value=draft_model_config),
        patch("vllm.config.speculative._validate_qwen3_omni_dspark"),
    ):
        spec_config = SpeculativeConfig(
            model=model_param,
            method="dspark",
            num_speculative_tokens=None,
            target_model_config=target_model_config,
            target_parallel_config=ParallelConfig(),
        )

    assert spec_config.model == expected_model
    assert spec_config.num_speculative_tokens == 5
    assert spec_config.method == "dspark"
