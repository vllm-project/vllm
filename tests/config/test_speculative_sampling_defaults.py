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
