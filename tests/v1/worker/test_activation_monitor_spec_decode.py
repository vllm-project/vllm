# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Activation monitors with speculators that read aux hidden states."""

import pytest
import torch
from transformers import Qwen3Config

from tests.v1.worker.test_activation_monitor import (
    CPU,
    HIDDEN,
    NUM_LAYERS,
    _write_probe,
)
from vllm.config import (
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.activation_monitor import load_activation_monitor
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.activation_monitor import (
    ActivationMonitorRunner,
    init_activation_monitor,
)
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode import speculator_config as speculator_config_module
from vllm.v1.worker.gpu.spec_decode.eagle.config import Eagle3SpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    resolve_eagle3_aux_layers,
    set_eagle3_aux_hidden_state_layers,
)

_TINY_QWEN3 = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=NUM_LAYERS,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=32,
    vocab_size=128,
    max_position_embeddings=128,
)
# Drafts per batch size: [min batch size, max batch size, draft tokens].
_DYNAMIC_DRAFTS = [[1, 4, 3], [5, 64, 1]]


def _speculative_config(
    tmp_path,
    method,
    eagle3_layers=(3, 1),
    draft_kind=None,
    dflash_architecture="DFlashDraftModel",
    **kwargs,
):
    """A real speculative config over a tiny Qwen3 target, built offline.
    The DFlash and EAGLE-3 drafters both read aux layers 1 and 3. `draft_kind`
    is the kind of draft checkpoint, by default the method's."""
    draft_kind = draft_kind or method
    if draft_kind == "dflash":
        draft = Qwen3Config(architectures=[dflash_architecture], **_TINY_QWEN3)
        # The outputs of target layers 0 and 2.
        draft.dflash_config = {"target_layer_ids": [0, 2], "block_size": 4}
    elif draft_kind == "eagle3":
        draft = Qwen3Config(architectures=["LlamaForCausalLMEagle3"], **_TINY_QWEN3)
        if eagle3_layers is not None:
            # Out of forward order, as some EAGLE-3 checkpoints list them.
            draft.eagle_aux_hidden_state_layer_ids = list(eagle3_layers)
    elif draft_kind == "dspark":
        draft = Qwen3Config(architectures=["DSparkDraftModel"], **_TINY_QWEN3)
        draft.target_layer_ids = [0, 2]
        draft.block_size = 4
    if draft_kind in ("dflash", "eagle3", "dspark"):
        draft_path = tmp_path / f"{draft_kind}-draft"
        draft.save_pretrained(draft_path)
        kwargs["model"] = str(draft_path)
    return SpeculativeConfig(
        method=method,
        num_speculative_tokens=kwargs.pop("num_speculative_tokens", 3),
        target_model_config=_target_model_config(tmp_path),
        target_parallel_config=ParallelConfig(),
        **kwargs,
    )


def _target_model_config(tmp_path):
    """The config of a tiny Qwen3 target, built offline."""
    target_path = tmp_path / "target"
    if not target_path.exists():
        Qwen3Config(architectures=["Qwen3ForCausalLM"], **_TINY_QWEN3).save_pretrained(
            target_path
        )
    return ModelConfig(str(target_path), skip_tokenizer_init=True)


class _CustomEagle3SpeculatorConfig(Eagle3SpeculatorConfig):
    speculator_class = Eagle3SpeculatorConfig.speculator_class


def _monitor_config(tmp_path):
    probe_path = tmp_path / "probe"
    probe_path.mkdir()
    return _write_probe(
        probe_path,
        {"layers.1.weight": torch.zeros(1, HIDDEN), "bias": torch.zeros(1)},
        architecture="linear",
        tap_ids=["layer.1.input"],
    )


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("dflash", {}),
        ("dflash", {"num_speculative_tokens_per_batch_size": _DYNAMIC_DRAFTS}),
        ("eagle3", {}),
        ("eagle3", {"num_speculative_tokens_per_batch_size": _DYNAMIC_DRAFTS}),
    ],
)
def test_monitor_accepts_aux_sharing_speculators(tmp_path, method, kwargs):
    spec_config = _speculative_config(tmp_path, method, **kwargs)
    _monitor_config(tmp_path).verify_with_speculative_config(spec_config)


def _extends_dflash(architecture, config_name):
    return pytest.param(
        "dflash",
        {"dflash_architecture": architecture},
        f"not {config_name} ",
        id=config_name,
    )


@pytest.mark.parametrize(
    ("method", "kwargs", "match"),
    [
        pytest.param(
            "dflash",
            {"enable_adaptive_verification": True},
            "adaptive verification",
            id="dflash-adaptive-verification",
        ),
        pytest.param(
            "eagle3",
            {"enable_adaptive_verification": True},
            "adaptive verification",
            id="eagle3-adaptive-verification",
        ),
        # Reads aux hidden states like DFlash, but is not validated.
        pytest.param("dspark", {}, "support only DFlash and EAGLE-3", id="dspark"),
        # Speculators that extend DFlash run with method "dflash", but read
        # and use the aux hidden states in their own ways.
        _extends_dflash("DFlash2DraftModel", "DFlash2SpeculatorConfig"),
        _extends_dflash("DSpineDraftModel", "DSpineSpeculatorConfig"),
        _extends_dflash("LiLiCorrDraftModel", "LiLiCorrSpeculatorConfig"),
        _extends_dflash("DFlashQwen3XPressModel", "XPressSpeculatorConfig"),
        # A custom speculator, even one that extends EAGLE-3.
        pytest.param(
            "custom_eagle3",
            {"draft_kind": "eagle3"},
            "method 'custom_eagle3'",
            id="custom-eagle3",
        ),
    ],
)
def test_monitor_rejects_unsupported_speculation(
    tmp_path, monkeypatch, method, kwargs, match
):
    # Register the custom method for this test only.
    monkeypatch.setattr(speculator_config_module, "_CUSTOM_CONFIGS", {})
    speculator_config_module.register_speculative_method(
        "custom_eagle3", _CustomEagle3SpeculatorConfig
    )
    spec_config = _speculative_config(tmp_path, method, **kwargs)
    config = _monitor_config(tmp_path)
    with pytest.raises(NotImplementedError, match=match):
        config.verify_with_speculative_config(spec_config)


def _target_model(model_config):
    """The tiny Qwen3 target, with random weights."""
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    vllm_config = VllmConfig(model_config=model_config)
    with set_current_vllm_config(vllm_config):
        return Qwen3ForCausalLM(vllm_config=vllm_config)


@pytest.mark.parametrize(
    ("method", "eagle3_layers", "layers"),
    [
        # DFlash's target_layer_ids count layer outputs.
        ("dflash", None, (1, 3)),
        # As the draft config lists them.
        ("eagle3", (3, 1), (3, 1)),
        # The target's (2, num_layers // 2, num_layers - 3).
        ("eagle3", None, (2, 2, 1)),
    ],
    ids=["dflash", "eagle3", "eagle3-default-layers"],
)
def test_resolve_drafter_aux_layers(tmp_path, dist_init, method, eagle3_layers, layers):
    """The layers a drafter reads, which its setup and the monitor's both
    resolve: the draft config's, as listed, else the target's defaults."""
    spec_config = _speculative_config(tmp_path, method, eagle3_layers=eagle3_layers)
    model = _target_model(spec_config.target_model_config)
    assert resolve_eagle3_aux_layers(model, spec_config) == layers


@pytest.fixture
def gpu_platform(monkeypatch):
    """VllmConfig accepts a monitor, and speculative decoding, only on CUDA
    and ROCm."""
    from vllm.config.vllm import current_platform

    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(
        current_platform, "uses_standalone_cpu_model_runner", lambda: False
    )


def _init_monitor(tmp_path, spec_config, tap_layers):
    """The tiny target model and the runner init_activation_monitor builds
    for it, with a linear probe on `tap_layers`."""
    model_config = (
        _target_model_config(tmp_path)
        if spec_config is None
        else spec_config.target_model_config
    )
    model = _target_model(model_config)
    hidden = _TINY_QWEN3["hidden_size"]
    config = _write_probe(
        tmp_path,
        {f"layers.{i}.weight": torch.randn(1, hidden) for i in tap_layers},
        architecture="linear",
        tap_ids=[f"layer.{i}.input" for i in tap_layers],
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        speculative_config=spec_config,
        activation_monitor_config=config,
    )
    return model, init_activation_monitor(model, vllm_config, CPU)


def _aux_hidden_states(layers, num_tokens=4):
    """One aux hidden state per layer, filled with its layer index."""
    hidden = _TINY_QWEN3["hidden_size"]
    return [torch.full((num_tokens, hidden), float(i)) for i in layers]


@pytest.mark.parametrize(
    ("method", "eagle3_layers"),
    [("dflash", None), ("eagle3", (3, 1)), ("eagle3", None)],
    ids=["dflash", "eagle3", "eagle3-default-layers"],
)
def test_drafter_and_monitor_share_residual_taps(
    tmp_path, dist_init, gpu_platform, method, eagle3_layers
):
    """With the runner built by init_activation_monitor, the decoder returns
    the drafter's and the probe's layers once each, in forward order, and
    each consumer reads its own: the drafter the same layers as without a
    monitor."""
    spec_config = _speculative_config(tmp_path, method, eagle3_layers=eagle3_layers)
    # The layers the drafter reads without a monitor.
    model = _target_model(spec_config.target_model_config)
    set_eagle3_aux_hidden_state_layers(model, spec_config)
    drafter_layers = model.model.aux_hidden_state_layers

    model, runner = _init_monitor(tmp_path, spec_config, tap_layers=(2, 3))
    layers = model.model.aux_hidden_state_layers
    assert layers == (1, 2, 3)
    aux_hidden_states = _aux_hidden_states(layers)
    runner.check_aux_hidden_states(aux_hidden_states)
    # A decoder that skips a layer fails the dummy runs.
    with pytest.raises(ValueError, match="one aux hidden state per layer"):
        runner.check_aux_hidden_states(aux_hidden_states[1:])

    drafter_aux_hidden_states = runner.drafter_aux_hidden_states(aux_hidden_states)
    assert drafter_aux_hidden_states is not None
    assert [int(h[0, 0]) for h in drafter_aux_hidden_states] == list(drafter_layers)

    batch = InputBatch.make_dummy(1, 4, InputBuffers(4, 8, CPU))
    runner.add_request(batch.req_ids[0], SamplingParams(return_activation_scores=True))
    scored = runner.score(aux_hidden_states, batch)
    assert scored is not None
    expected = runner.monitor(
        [h[batch.logits_indices] for h in _aux_hidden_states((2, 3))]
    )
    torch.testing.assert_close(scored[0], expected, atol=0, rtol=0)


@pytest.mark.parametrize("method", [None, "ngram"], ids=["no-speculator", "ngram"])
def test_monitor_alone_reads_only_its_layers(tmp_path, dist_init, gpu_platform, method):
    """Without a drafter that reads aux hidden states, the decoder returns
    only the probe's layers, and the speculator gets none: MTP and EAGLE-1
    would take any it gets for EAGLE-3's."""
    spec_config = None if method is None else _speculative_config(tmp_path, method)
    model, runner = _init_monitor(tmp_path, spec_config, tap_layers=(2,))
    assert model.model.aux_hidden_state_layers == (2,)
    assert runner.drafter_aux_hidden_states(_aux_hidden_states((2,))) is None


class _RecordingDecoder:
    """Records the aux layers it is asked to return."""

    def __init__(self):
        self.calls = []

    def set_aux_hidden_state_layers(self, layers):
        self.calls.append(layers)


@pytest.mark.parametrize("method", [None, "eagle3"], ids=["no-speculator", "eagle3"])
def test_runner_sets_aux_layers_once(tmp_path, method):
    """The decoder is told its layers exactly once: some decoders, such as
    the Transformers backend, add hooks on every call."""
    spec_config = None if method is None else _speculative_config(tmp_path, method)
    runner = ActivationMonitorRunner(
        load_activation_monitor(_monitor_config(tmp_path), HIDDEN, NUM_LAYERS, CPU)
    )
    model = _RecordingDecoder()
    runner.set_aux_layers(model, spec_config)
    # The probe's layer 1 and, for EAGLE-3, the drafter's layers 1 and 3.
    assert model.calls == [(1,) if method is None else (1, 3)]
