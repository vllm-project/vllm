# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from typing import Any

import pytest

from vllm.config import AuxOutputConfig, EPLBConfig, ParallelConfig, VllmConfig
from vllm.config.utils import hash_config
from vllm.distributed.aux_output_connector.connector import object_put_timeout_s
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform

pytestmark = pytest.mark.cpu_test


def _config(
    *,
    pp: int = 1,
    dcp: int = 1,
    pcp: int = 1,
    distributed_executor_backend: str = "mp",
    object_key_prefix: str | None = None,
    sequence_parallel_moe: bool = False,
    runner_type: str = "generate",
    is_moe: bool = True,
    sliding_window: int | None = None,
    attention_chunk_size: int | None = None,
    enable_prefix_caching: bool = True,
    adaptive_verification: bool = False,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            runner_type=runner_type,
            is_moe=is_moe,
            get_sliding_window=lambda: sliding_window,
            attention_chunk_size=attention_chunk_size,
        ),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp,
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=pcp,
            distributed_executor_backend=distributed_executor_backend,
            use_sequence_parallel_moe=sequence_parallel_moe,
        ),
        aux_output_config=AuxOutputConfig(
            enable_return_routed_experts=True, object_key_prefix=object_key_prefix
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=enable_prefix_caching,
        ),
        speculative_config=(
            SimpleNamespace(enable_adaptive_verification=True)
            if adaptive_verification
            else None
        ),
    )


def test_aux_output_config_defaults():
    config = AuxOutputConfig()

    assert not config.enabled
    assert not config.enable_return_routed_experts
    assert config.max_bytes is None


@pytest.mark.parametrize("layers", [[], [-2], [-1, 1], [-1, -1], [2, 1], [1, 1]])
def test_hidden_state_layer_ids_reject_invalid_order_or_indices(layers):
    with pytest.raises(ValueError):
        AuxOutputConfig(hidden_state_layer_ids=layers, object_key_prefix="aux")


def test_hidden_state_layer_ids_validation_and_pp_compatibility():
    with pytest.raises(ValueError, match="require object_key_prefix"):
        AuxOutputConfig(hidden_state_layer_ids=[1, 2])
    config = AuxOutputConfig(hidden_state_layer_ids=[1, 2], object_key_prefix="aux")
    assert config.enabled
    assert config.aux_fields == frozenset({"hidden_states"})
    assert config.intermediate_hidden_state_layers == (1, 2)
    assert hash_config(config) != hash_config(AuxOutputConfig())
    assert hash_config(config) != hash_config(
        AuxOutputConfig(hidden_state_layer_ids=[1], object_key_prefix="aux")
    )

    combined = AuxOutputConfig(
        hidden_state_layer_ids=[1, 2, -1], object_key_prefix="aux"
    )
    assert combined.aux_fields == frozenset({"hidden_states"})
    assert combined.intermediate_hidden_state_layers == (1, 2)

    final_only = AuxOutputConfig(hidden_state_layer_ids=[-1], object_key_prefix="aux")
    assert final_only.aux_fields == frozenset({"hidden_states"})
    assert final_only.intermediate_hidden_state_layers == ()
    pp_final_cfg = _config(is_moe=False, pp=2)
    pp_final_cfg.aux_output_config = final_only
    VllmConfig._verify_aux_output_compatibility(pp_final_cfg)

    pp_cfg = _config(is_moe=False, pp=2)
    pp_cfg.aux_output_config = combined
    with pytest.raises(ValueError, match="pipeline parallelism"):
        VllmConfig._verify_aux_output_compatibility(pp_cfg)


def test_aux_output_capture_changes_compilation_hash():
    disabled = AuxOutputConfig()
    enabled = AuxOutputConfig(enable_return_routed_experts=True)

    assert hash_config(disabled) != hash_config(enabled)


def test_legacy_routed_experts_flag_updates_aux_output_config():
    args = EngineArgs(enable_return_routed_experts=True)

    assert args.aux_output_config.enabled
    assert args.aux_output_config.enable_return_routed_experts


@pytest.mark.parametrize("as_config", [False, True], ids=["dict", "config"])
def test_legacy_routed_experts_flag_enables_an_object_key_prefix(as_config):
    aux_output_config = {"object_key_prefix": "run-1"}
    args = EngineArgs(
        enable_return_routed_experts=True,
        aux_output_config=(
            AuxOutputConfig(**aux_output_config) if as_config else aux_output_config
        ),
    )

    assert args.aux_output_config.object_key_prefix == "run-1"
    assert args.aux_output_config.enable_return_routed_experts


def test_object_put_timeout_follows_execute_model_timeout(monkeypatch):
    # Not the default execute-model timeout: the derived default follows it.
    monkeypatch.setenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "500")
    assert object_put_timeout_s() == 400.0


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"runner_type": "pooling"}, "only supports generate runners"),
        ({"is_moe": False}, "only supports MoE models"),
        ({"enable_prefix_caching": False}, "requires prefix caching"),
        (
            {"adaptive_verification": True},
            "adaptive speculative verification",
        ),
        ({"pp": 2}, "pipeline parallelism"),
        (
            {"pcp": 2, "distributed_executor_backend": "external_launcher"},
            "external_launcher",
        ),
        (
            {
                "pcp": 2,
                "distributed_executor_backend": "external_launcher",
                "object_key_prefix": "run-1",
            },
            "external_launcher",
        ),
    ],
)
def test_aux_output_connector_rejects_unsupported_configuration(kwargs, error):
    with pytest.raises(ValueError, match=error):
        VllmConfig._verify_aux_output_compatibility(_config(**kwargs))


@pytest.mark.parametrize("enable_eplb", [False, True])
def test_covariance_rejects_return_routed_experts(monkeypatch, enable_eplb):
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    parallel = ParallelConfig(
        enable_expert_parallel=True,
        tensor_parallel_size=2,
        enable_eplb=enable_eplb,
        eplb_config=EPLBConfig(initial_placement="covariance"),
        distributed_executor_backend="mp",
    )
    with pytest.raises(ValueError, match="--enable-return-routed-experts.*renumbers"):
        VllmConfig(
            parallel_config=parallel,
            aux_output_config=AuxOutputConfig(enable_return_routed_experts=True),
        )


@pytest.mark.parametrize("dcp", [2, 4])
def test_aux_output_config_allows_decode_context_parallelism(dcp):
    VllmConfig._verify_aux_output_compatibility(_config(dcp=dcp))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pcp": 2},
        {"pcp": 4},
        {"pcp": 2, "dcp": 2},
        {"sequence_parallel_moe": True},
        {"pcp": 2, "sequence_parallel_moe": True},
    ],
)
def test_aux_output_config_allows_prefill_context_parallelism(kwargs):
    VllmConfig._verify_aux_output_compatibility(_config(**kwargs))


@pytest.mark.parametrize(
    "kwargs",
    [{"sliding_window": 4096}, {"attention_chunk_size": 4096}],
)
def test_aux_output_config_defers_attention_layout_to_kv_config(kwargs):
    VllmConfig._verify_aux_output_compatibility(_config(**kwargs))


def test_aux_output_guards_are_inactive_when_capture_is_disabled():
    config: Any = VllmConfig.__new__(VllmConfig)
    config.model_config = SimpleNamespace()
    config.aux_output_config = AuxOutputConfig()

    config._verify_aux_output_compatibility()


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"object_key_prefix": ""}, "non-empty"),
        ({"object_key_prefix": "runs/1"}, "without '/'"),
    ],
    ids=["empty-prefix", "slash"],
)
def test_object_key_prefix_config_is_validated(kwargs, error):
    with pytest.raises(ValueError, match=error):
        AuxOutputConfig(**{"enable_return_routed_experts": True, **kwargs})


def test_hidden_states_config_validation_and_dense_pp_compatibility():
    with pytest.raises(ValueError, match="require object_key_prefix"):
        AuxOutputConfig(enable_return_hidden_states=True)

    cfg = AuxOutputConfig(
        enable_return_hidden_states=True, object_key_prefix="opd-run-1"
    )
    assert cfg.enabled
    assert cfg.aux_fields == frozenset({"hidden_states"})
    assert hash_config(AuxOutputConfig()) == hash_config(cfg)

    # Dense models and PP > 1 are supported for hidden_states without routed_experts.
    dense_pp_cfg = _config(is_moe=False, pp=4)
    dense_pp_cfg.aux_output_config = cfg
    VllmConfig._verify_aux_output_compatibility(dense_pp_cfg)

    # PCP > 1 remains rejected because token rows are sharded across PCP ranks.
    pcp_cfg = _config(is_moe=False, pcp=2)
    pcp_cfg.aux_output_config = cfg
    with pytest.raises(ValueError, match="prefill context parallelism"):
        VllmConfig._verify_aux_output_compatibility(pcp_cfg)


def test_topk_logprobs_config_validation_and_dense_pp_compatibility():
    with pytest.raises(ValueError):
        AuxOutputConfig(return_topk_logprobs=0, object_key_prefix="topk-run")
    with pytest.raises(ValueError):
        AuxOutputConfig(return_topk_logprobs=-4, object_key_prefix="topk-run")
    with pytest.raises(ValueError, match="require object_key_prefix"):
        AuxOutputConfig(return_topk_logprobs=128)

    cfg = AuxOutputConfig(
        return_topk_logprobs=128,
        enable_return_hidden_states=True,
        object_key_prefix="topk-run",
    )
    assert cfg.enabled
    assert cfg.aux_fields == frozenset({"hidden_states", "topk_logprobs"})
    assert hash_config(AuxOutputConfig()) == hash_config(cfg)

    # Dense models and PP > 1 are supported without routed_experts.
    dense_pp_cfg = _config(is_moe=False, pp=4)
    dense_pp_cfg.aux_output_config = cfg
    VllmConfig._verify_aux_output_compatibility(dense_pp_cfg)

    # PCP > 1 remains rejected.
    pcp_cfg = _config(is_moe=False, pcp=2)
    pcp_cfg.aux_output_config = cfg
    with pytest.raises(ValueError, match="prefill context parallelism"):
        VllmConfig._verify_aux_output_compatibility(pcp_cfg)


def test_aux_output_config_is_disabled_for_draft_runner():
    # Draft models (including dense MTP/EAGLE heads) derive VllmConfig from the
    # target via replace(vllm_config, model_config=draft_model_config).
    cfg = _config(runner_type="draft", is_moe=False)
    assert cfg.aux_output_config.enabled

    VllmConfig._verify_aux_output_compatibility(cfg)

    assert not cfg.aux_output_config.enabled
    assert cfg.aux_output_config == AuxOutputConfig()
