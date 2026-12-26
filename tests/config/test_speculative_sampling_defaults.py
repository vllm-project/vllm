from types import SimpleNamespace

import pytest

from vllm.config.speculative import SpeculativeConfig
from vllm.v1.worker.gpu.spec_decode.standalone_ar.config import (
    StandaloneARSpeculatorConfig,
)


@pytest.mark.parametrize("method", ["ngram", "suffix"])
def test_non_logit_drafters_default_to_block_and_greedy(method: str):
    cfg = SpeculativeConfig(method=method, num_speculative_tokens=4)
    assert cfg.rejection_sample_method == "block"
    assert cfg.draft_sample_method == "greedy"


@pytest.mark.parametrize("method", ["ngram", "suffix"])
def test_non_logit_drafters_reject_explicit_probabilistic(method: str):
    with pytest.raises(ValueError, match="not supported"):
        SpeculativeConfig(
            method=method,
            num_speculative_tokens=4,
            draft_sample_method="probabilistic",
        )


def test_local_argmax_reduction_resolves_to_greedy_when_unset(monkeypatch):
    monkeypatch.setattr(StandaloneARSpeculatorConfig, "configure", lambda spec: None)
    cfg = SpeculativeConfig(
        method="draft_model",
        model="facebook/opt-125m",
        num_speculative_tokens=4,
        use_local_argmax_reduction=True,
    )
    assert cfg.rejection_sample_method == "block"
    assert cfg.draft_sample_method == "greedy"


def test_local_argmax_reduction_rejects_explicit_probabilistic(monkeypatch):
    monkeypatch.setattr(StandaloneARSpeculatorConfig, "configure", lambda spec: None)
    with pytest.raises(ValueError, match="use_local_argmax_reduction"):
        SpeculativeConfig(
            method="draft_model",
            model="facebook/opt-125m",
            num_speculative_tokens=4,
            use_local_argmax_reduction=True,
            draft_sample_method="probabilistic",
        )


def test_neural_drafter_defaults_to_block_and_probabilistic(monkeypatch):
    monkeypatch.setattr(StandaloneARSpeculatorConfig, "configure", lambda spec: None)
    cfg = SpeculativeConfig(
        method="draft_model",
        model="facebook/opt-125m",
        num_speculative_tokens=4,
    )
    assert cfg.rejection_sample_method == "block"
    assert cfg.draft_sample_method == "probabilistic"


def test_single_forward_defaults_probabilistic_and_block():
    from vllm.v1.worker.gpu.spec_decode.single_forward.config import (
        SingleForwardSpeculatorConfig,
    )

    assert SingleForwardSpeculatorConfig.supports_probabilistic_drafting is True

    spec = SimpleNamespace(
        num_speculative_tokens=None,
        draft_lm_head_quantization=None,
        draft_sample_method=None,
        rejection_sample_method=None,
    )
    SingleForwardSpeculatorConfig.apply_defaults(spec)
    assert spec.draft_sample_method == "probabilistic"
    assert spec.rejection_sample_method == "block"


def test_draft_temperature_scale_with_unset_draft_sample_method(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.standalone_ar.config import (
        StandaloneARSpeculatorConfig,
    )

    monkeypatch.setattr(StandaloneARSpeculatorConfig, "configure", lambda spec: None)
    cfg = SpeculativeConfig(
        method="draft_model",
        model="facebook/opt-125m",
        num_speculative_tokens=4,
        draft_temperature_scale=0.7,
    )
    assert cfg.draft_sample_method == "probabilistic"
    assert cfg.rejection_sample_method == "block"


def test_lilicorr_defaults_standard_rejection(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.lilicorr.config import (
        LiLiCorrSpeculatorConfig,
    )

    monkeypatch.setattr(DFlashSpeculatorConfig, "configure", lambda spec: None)
    spec = SimpleNamespace(rejection_sample_method=None)
    LiLiCorrSpeculatorConfig.configure(spec)
    assert spec.rejection_sample_method == "standard"
