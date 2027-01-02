# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The draft calibration scale (draft logits divided by it before sampling
and verification): which setting is in force, which values are refused, and
the speculative configs `{"method": "single_forward"}` and
`{"method": "double_forward"}` give a ZAYA1.5 diffusion checkpoint."""

from types import SimpleNamespace

import pytest
from transformers import ZayaConfig

from vllm.config import (
    AttentionConfig,
    CompilationConfig,
    CUDAGraphMode,
    KernelConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
)
from vllm.config.utils import is_runtime_default
from vllm.model_executor.models.config import ZayaForCausalLMConfig
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.single_forward.config import (
    DEFAULT_DRAFT_TEMPERATURE_SCALE,
    DoubleForwardSpeculatorConfig,
    SingleForwardSpeculatorConfig,
    resolve_draft_temperature_scales,
)

pytestmark = pytest.mark.cpu_test

# The checkpoint's `single_forward` block as in ZAYA1.5-8B-Diffusion's config.json
_SINGLE_FORWARD = {
    "block_size": 16,
    "draft_head_type": "dspark_markov",
    "markov_rank": 256,
    "mask_token_id": 4,
}
# Two draft steps: one row per drafts accepted in the previous step (0 to 2)
_TABLE = [[0.5, 0.6], [0.7, 0.8], [0.9, 1.0]]
_DEFAULT = [[DEFAULT_DRAFT_TEMPERATURE_SCALE["single_forward"]] * 2] * 3
_CHECKPOINT = {**_SINGLE_FORWARD, "draft_temperature_scale": 0.7}
# Where the scale in force comes from
_FROM_OPTIONS, _FROM_CHECKPOINT = (
    "speculator_options",
    "checkpoint single_forward config",
)


@pytest.mark.parametrize(
    "options, single_forward, scales, source",
    [
        (None, None, _DEFAULT, "default"),
        (None, _SINGLE_FORWARD, _DEFAULT, "default"),
        (None, _CHECKPOINT, [[0.7] * 2] * 3, _FROM_CHECKPOINT),
        (
            None,
            {**_SINGLE_FORWARD, "draft_temperature_scale_table": _TABLE},
            _TABLE,
            _FROM_CHECKPOINT,
        ),
        # Options without calibration keys leave the checkpoint's
        ({"ar_seed": True}, _CHECKPOINT, [[0.7] * 2] * 3, _FROM_CHECKPOINT),
        # Any calibration option replaces the checkpoint's; 1 turns it off
        ({"draft_temperature_scale": 0.8}, _CHECKPOINT, [[0.8] * 2] * 3, _FROM_OPTIONS),
        ({"draft_temperature_scale_table": _TABLE}, _CHECKPOINT, _TABLE, _FROM_OPTIONS),
        ({"draft_temperature_scale": 1.0}, _CHECKPOINT, None, _FROM_OPTIONS),
        ({"draft_temperature_scale": 1}, None, None, _FROM_OPTIONS),
    ],
)
def test_scale_in_force(options, single_forward, scales, source):
    resolved, _, resolved_source = resolve_draft_temperature_scales(
        options, single_forward, "single_forward", 2
    )
    assert (resolved, resolved_source) == (scales, source)


@pytest.mark.parametrize(
    "method, scale", [("single_forward", 0.6), ("double_forward", 0.8)]
)
def test_default_scale_follows_method(method, scale):
    """Without a scale in the options or the checkpoint, each method gets the
    scale ZAYA1.5 is calibrated at for it."""
    resolved, _, source = resolve_draft_temperature_scales(
        None, _SINGLE_FORWARD, method, 2
    )
    assert (resolved, source) == ([[scale] * 2] * 3, "default")


@pytest.mark.parametrize(
    "bad",
    [
        {"draft_temperature_scale": 0.0},
        {"draft_temperature_scale": float("nan")},
        {"draft_temperature_scale": 100.0},
        {"draft_temperature_scale": True},
        {"draft_temperature_scale": "0.6"},
        {"draft_temperature_scale_table": [[0.6, 0.6]] * 2},  # needs 3 rows
        {"draft_temperature_scale_table": [[0.6]] * 3},  # needs 2 columns
        {"draft_temperature_scale_table": [[0.6, 0.0]] * 3},
        {"draft_temperature_scale": 0.6, "draft_temperature_scale_table": _TABLE},
    ],
)
def test_bad_scales_are_refused(bad):
    with pytest.raises(ValueError, match="from speculator_options"):
        resolve_draft_temperature_scales(bad, None, "single_forward", 2)
    with pytest.raises(ValueError, match="from checkpoint single_forward config"):
        resolve_draft_temperature_scales(
            None, {**_SINGLE_FORWARD, **bad}, "single_forward", 2
        )
    # A valid option replaces the checkpoint's keys, bad ones included
    resolve_draft_temperature_scales(
        {"draft_temperature_scale": 0.6},
        {**_SINGLE_FORWARD, **bad},
        "single_forward",
        2,
    )


@pytest.fixture(scope="module")
def target(tmp_path_factory) -> ModelConfig:
    """A tiny ZAYA1.5 diffusion checkpoint's config (no weights)."""
    path = tmp_path_factory.mktemp("zaya_single_forward")
    config = ZayaConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
        moe_intermediate_size=64,
        router_hidden_size=32,
    )
    config.single_forward = _SINGLE_FORWARD
    config.save_pretrained(path)
    return ModelConfig(str(path), skip_tokenizer_init=True)


def _speculative_config(
    target: ModelConfig, method: str = "single_forward", **kwargs
) -> SpeculativeConfig:
    return SpeculativeConfig(
        method=method,
        target_model_config=target,
        target_parallel_config=ParallelConfig(),
        **kwargs,
    )


@pytest.mark.parametrize(
    "method, kwargs, num_speculative_tokens, options",
    [
        (
            "single_forward",
            {},
            SingleForwardSpeculatorConfig.NUM_SPECULATIVE_TOKENS,
            None,
        ),
        (
            "double_forward",
            {},
            DoubleForwardSpeculatorConfig.NUM_SPECULATIVE_TOKENS,
            {"ar_seed": True, "draft_canvas_rows": 16},
        ),
        # An explicit draft count keeps double-forward drafting plain (no AR seed)
        ("double_forward", {"num_speculative_tokens": 7}, 7, None),
    ],
)
def test_defaults(target, method, kwargs, num_speculative_tokens, options):
    spec = _speculative_config(target, method, **kwargs)
    assert spec.num_speculative_tokens == num_speculative_tokens
    assert spec.speculator_options == options
    assert spec.draft_sample_method == "probabilistic"
    assert spec.rejection_sample_method == "block"


@pytest.mark.parametrize(
    "options, match",
    [
        ({"draft_temperature": 0.6}, "Unknown single_forward speculator_options"),
        ({"draft_temperature_scale": 0.0}, "from speculator_options"),
        # AR seeding needs the separate draft forward of double_forward
        ({"ar_seed": True}, r"Unknown single_forward speculator_options \['ar_seed'\]"),
    ],
)
def test_bad_options_are_refused(target, options, match):
    with pytest.raises(ValueError, match=match):
        _speculative_config(target, speculator_options=options)


@pytest.mark.parametrize(
    "method, kwargs, max_num_batched_tokens, tokens",
    [
        # The canvas runs after each request's scheduled rows
        ("single_forward", {}, 2048, 2048 + 256 * 16),
        # Drafting runs the newest token and the canvas in a forward of its own
        ("double_forward", {}, 2048, 256 * (16 + 1)),
        ("double_forward", {}, 8192, 8192),
        (
            "double_forward",
            {
                "num_speculative_tokens": 7,
                "speculator_options": {"draft_canvas_rows": 8},
            },
            2048,
            256 * (8 + 1),
        ),
    ],
)
def test_max_num_target_forward_tokens(
    target, method, kwargs, max_num_batched_tokens, tokens
):
    speculator = _speculative_config(target, method, **kwargs).speculator_config
    assert (
        speculator.max_num_target_forward_tokens(max_num_batched_tokens, 256) == tokens
    )


@pytest.mark.parametrize(
    "rocm, cudagraph_mode, expected",
    [
        (True, None, CUDAGraphMode.FULL_DECODE_ONLY),
        (True, CUDAGraphMode.PIECEWISE, CUDAGraphMode.PIECEWISE),
        (False, None, None),
    ],
)
def test_single_forward_cudagraph_mode(
    target, monkeypatch, rocm, cudagraph_mode, expected
):
    """On ROCm the canvas and joint kernels run inside the decode graphs, so an
    unset cudagraph_mode defaults to FULL_DECODE_ONLY there; a set one is kept.
    Elsewhere it stays unset for the optimization level to decide."""
    compilation_config = CompilationConfig(cudagraph_mode=cudagraph_mode)
    vllm_config = SimpleNamespace(
        model_config=target,
        speculative_config=_speculative_config(target),
        kernel_config=KernelConfig(),
        attention_config=AttentionConfig(),
        compilation_config=compilation_config,
        parallel_config=ParallelConfig(),
        scheduler_config=SchedulerConfig.default_factory(),
    )
    monkeypatch.setattr(current_platform, "is_rocm", lambda: rocm)

    ZayaForCausalLMConfig.verify_and_update_config(vllm_config)

    mode = compilation_config.cudagraph_mode
    assert (None if is_runtime_default(mode) else mode) == expected
