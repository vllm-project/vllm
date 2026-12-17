# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from pydantic import ValidationError
from transformers import MixtralConfig

from vllm.config import ParallelConfig, SchedulerConfig, SpeculativeConfig, VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.nccl_ep import get_default_nccl_ep_config, resolve_nccl_ep_config
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform


def test_nccl_ep_defaults_to_static_rank_major():
    config = ParallelConfig(
        data_parallel_size=2,
        enable_expert_parallel=True,
        all2all_backend="nccl_ep",
    )
    mode = config.resolved_nccl_ep_config
    assert mode == get_default_nccl_ep_config()
    assert (mode.algorithm, mode.layout) == ("ll", "rank_major")
    assert not mode.uses_batched_experts


@pytest.mark.parametrize(
    ("overrides", "expected_prefill_capacity", "expected_decode_capacity", "tp_size"),
    [
        pytest.param({}, 64, 4, 1, id="auto"),
        pytest.param({}, None, None, 2, id="tp-single-default"),
        pytest.param({"decode": None}, None, None, 1, id="explicit-null"),
        pytest.param(
            {"decode": {"max_tokens_per_rank": 16}}, 64, 16, 1, id="explicit-decode"
        ),
        pytest.param(
            {"decode": {"max_tokens_per_rank": 16}}, 64, 16, 2, id="tp-explicit-decode"
        ),
        pytest.param(
            {"prefill": {"max_tokens_per_rank": 128}}, 128, 4, 1, id="explicit-prefill"
        ),
        pytest.param(
            {"algorithm": "ht", "layout": "flat"}, None, None, 1, id="ht-default"
        ),
        pytest.param(
            {"algorithm": "ht", "layout": "flat", "decode": {}}, 64, 4, 1, id="ht-flat"
        ),
        pytest.param(
            {"algorithm": "ht", "layout": "expert_major", "decode": {}},
            64,
            4,
            1,
            id="ht-expert-major",
        ),
        pytest.param({"layout": "expert_major"}, None, None, 1, id="ll-em-default"),
        pytest.param({"layout": "expert_major", "decode": {}}, 64, 4, 1, id="ll-em"),
    ],
)
def test_vllm_config_resolves_nccl_ep_groups(
    overrides, expected_prefill_capacity, expected_decode_capacity, tp_size
):
    config = VllmConfig(
        parallel_config=ParallelConfig(
            data_parallel_size=2,
            tensor_parallel_size=tp_size,
            enable_expert_parallel=True,
            all2all_backend="nccl_ep",
            distributed_executor_backend="mp",
            nccl_ep_config={"algorithm": "ll", "layout": "rank_major", **overrides},
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=64,
            is_encoder_decoder=False,
            max_num_batched_tokens=64,
            max_num_seqs=4,
        ),
    )

    mode = config.parallel_config.resolved_nccl_ep_config
    assert mode is not None
    assert (
        mode.prefill.max_tokens_per_rank if mode.prefill else None,
        mode.decode.max_tokens_per_rank if mode.decode else None,
    ) == (expected_prefill_capacity, expected_decode_capacity)


@pytest.fixture
def mixtral_ep_args(tmp_path):
    MixtralConfig(
        architectures=["MixtralForCausalLM"],
        num_hidden_layers=2,
        num_local_experts=2,
    ).save_pretrained(tmp_path)

    return EngineArgs(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        load_format="dummy",
        enforce_eager=True,
        data_parallel_size=2,
        enable_expert_parallel=True,
        all2all_backend="nccl_ep",
        distributed_executor_backend="mp",
        max_model_len=64,
        max_num_batched_tokens=64,
        max_num_seqs=4,
    )


@pytest.mark.parametrize("sleep_mode", [False, True], ids=["awake", "sleep"])
def test_engine_args_applies_default_nccl_ep_decode_capacity(
    mixtral_ep_args, sleep_mode
):
    mixtral_ep_args.enable_sleep_mode = sleep_mode
    config = mixtral_ep_args.create_engine_config()

    mode = config.parallel_config.resolved_nccl_ep_config
    assert mode is not None and mode.prefill is not None and mode.decode is not None
    assert mode.prefill.max_tokens_per_rank == 64
    assert mode.decode.max_tokens_per_rank == 4


@pytest.mark.parametrize("backend", ["nccl_ep", "allgather_reducescatter"])
def test_engine_args_rejects_comm_suspend_only_for_nccl_ep(mixtral_ep_args, backend):
    mixtral_ep_args.all2all_backend = backend
    mixtral_ep_args.enable_sleep_mode = True
    mixtral_ep_args.enable_nccl_comm_suspend = True
    if backend == "nccl_ep":
        with pytest.raises(
            ValueError, match="NCCL-EP cannot be used with --enable-nccl-comm-suspend"
        ):
            mixtral_ep_args.create_engine_config()
        return

    config = mixtral_ep_args.create_engine_config()
    assert config.model_config.enable_nccl_comm_suspend
    assert config.parallel_config.resolved_nccl_ep_config is None


def test_llm_rejects_nccl_ep_with_elastic_ep(mixtral_ep_args):
    from vllm import LLM

    mixtral_ep_args.data_parallel_size = 1
    mixtral_ep_args.tensor_parallel_size = 2
    mixtral_ep_args.enable_eplb = True
    mixtral_ep_args.eplb_config.use_async = False
    mixtral_ep_args.enable_elastic_ep = True
    with pytest.raises(
        ValueError, match="NCCL-EP cannot be used with --enable-elastic-ep"
    ):
        LLM.from_engine_args(mixtral_ep_args)


def test_llm_rejects_nccl_ep_comm_suspend(mixtral_ep_args):
    from vllm import LLM

    mixtral_ep_args.data_parallel_size = 1
    mixtral_ep_args.tensor_parallel_size = 2
    mixtral_ep_args.enable_nccl_comm_suspend = True
    with pytest.raises(
        ValueError, match="NCCL-EP cannot be used with --enable-nccl-comm-suspend"
    ):
        LLM.from_engine_args(mixtral_ep_args)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA graphs")
def test_engine_args_preserves_nccl_ep_dbo_decode_graph(tmp_path):
    MixtralConfig(
        architectures=["MixtralForCausalLM"], num_hidden_layers=2, num_local_experts=2
    ).save_pretrained(tmp_path)
    config = EngineArgs(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        load_format="dummy",
        enable_expert_parallel=True,
        all2all_backend="nccl_ep",
        data_parallel_size=2,
        distributed_executor_backend="mp",
        enable_dbo=True,
        dbo_decode_token_threshold=2,
        max_model_len=64,
        max_num_batched_tokens=64,
        max_num_seqs=4,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [2, 4],
        },
    ).create_engine_config()
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    mode = config.parallel_config.resolved_nccl_ep_config
    assert mode is not None
    assert (mode.algorithm, mode.layout) == ("ll", "rank_major")


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(89),
    reason="Requires FP8-capable CUDA GPU",
)
def test_engine_args_defaults_nccl_ep_to_rank_major_for_fp8(mixtral_ep_args):
    mixtral_ep_args.quantization = "fp8"
    config = mixtral_ep_args.create_engine_config()

    mode = config.parallel_config.resolved_nccl_ep_config
    assert mode is not None
    assert (mode.algorithm, mode.layout) == ("ll", "rank_major")
    assert not mode.uses_batched_experts


def test_draft_eplb_override_preserves_resolved_nccl_ep_capacities():
    config = VllmConfig(
        parallel_config=ParallelConfig(
            data_parallel_size=2,
            enable_expert_parallel=True,
            all2all_backend="nccl_ep",
            distributed_executor_backend="mp",
            nccl_ep_config={
                "prefill": {"algorithm": "ll", "layout": "rank_major"},
                "decode": {"max_tokens_per_rank": "auto"},
            },
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=64,
            is_encoder_decoder=False,
            max_num_batched_tokens=64,
            max_num_seqs=4,
        ),
    )
    speculative_config = SpeculativeConfig(
        method="ngram", num_speculative_tokens=1, draft_enable_eplb=False
    )

    draft_config = speculative_config.apply_draft_eplb_overrides(config)

    mode = draft_config.parallel_config.resolved_nccl_ep_config
    assert mode is not None and mode.prefill is not None and mode.decode is not None
    assert mode.prefill.max_tokens_per_rank == 64
    assert mode.decode.max_tokens_per_rank == 4


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"algorithm": "ht", "layout": "rank_major"}, "does not support ht/rank"),
        ({"algorithm": "ll", "layout": "flat"}, "does not support ll/flat"),
        ({"algorithm": "ll"}, "Field required"),
        (
            {
                "algorithm": "ll",
                "layout": "rank_major",
                "decode": {"role": "decode"},
            },
            "Unexpected keyword argument",
        ),
        (
            {"algorithm": "ll", "layout": "rank_major", "role": "decode"},
            "Unexpected keyword argument",
        ),
    ],
)
def test_nccl_ep_config_rejects_invalid_overrides(overrides, error):
    with pytest.raises(ValidationError, match=error):
        resolve_nccl_ep_config(overrides)


def test_parallel_config_accepts_nccl_ep_nested_group_modes():
    config = ParallelConfig(
        data_parallel_size=2,
        enable_expert_parallel=True,
        all2all_backend="nccl_ep",
        nccl_ep_config={
            "prefill": {
                "algorithm": "ll",
                "layout": "rank_major",
                "max_tokens_per_rank": "auto",
            },
            "decode": {
                "algorithm": "ll",
                "layout": "rank_major",
                "max_tokens_per_rank": 4,
            },
        },
    )

    mode = config.resolved_nccl_ep_config
    assert mode is not None and mode.prefill is not None and mode.decode is not None
    assert (mode.algorithm, mode.layout) == ("ll", "rank_major")
    assert (mode.prefill.algorithm, mode.prefill.layout) == ("ll", "rank_major")
    assert (mode.decode.algorithm, mode.decode.layout) == ("ll", "rank_major")
    assert (mode.prefill.max_tokens_per_rank, mode.decode.max_tokens_per_rank) == (
        "auto",
        4,
    )


@pytest.mark.parametrize(
    ("decode_overrides", "expected"),
    [({}, ("ll", "expert_major")), ({"layout": "rank_major"}, ("ll", "rank_major"))],
)
def test_nccl_ep_nested_group_modes_inherit_missing_fields(decode_overrides, expected):
    mode = resolve_nccl_ep_config(
        {
            "algorithm": "ht",
            "layout": "expert_major",
            "prefill": {"algorithm": "ll"},
            "decode": {"max_tokens_per_rank": 4, **decode_overrides},
        }
    )

    assert mode.prefill is not None and mode.decode is not None
    assert (mode.algorithm, mode.layout) == ("ll", "expert_major")
    assert (mode.prefill.algorithm, mode.prefill.layout) == ("ll", "expert_major")
    assert (mode.decode.algorithm, mode.decode.layout) == expected


def test_vllm_config_accepts_distinct_nccl_ep_modes_with_the_same_expert_format():
    overrides = {
        "prefill": {"algorithm": "ht", "layout": "flat"},
        "decode": {"algorithm": "ll", "layout": "rank_major"},
    }
    parallel_config = ParallelConfig(
        data_parallel_size=2,
        enable_expert_parallel=True,
        all2all_backend="nccl_ep",
        nccl_ep_config=overrides,
    )
    config = VllmConfig(
        parallel_config=parallel_config,
        scheduler_config=SchedulerConfig(
            max_model_len=128,
            is_encoder_decoder=False,
            max_num_batched_tokens=128,
            max_num_seqs=32,
        ),
    )
    effective = config.parallel_config.resolved_nccl_ep_config
    assert effective is not None
    assert effective.prefill is not None and effective.decode is not None
    assert effective.prefill.max_tokens_per_rank == 128
    assert effective.decode.max_tokens_per_rank == 32
    assert (effective.prefill.algorithm, effective.prefill.layout) == ("ht", "flat")
    assert (effective.decode.algorithm, effective.decode.layout) == ("ll", "rank_major")


@pytest.mark.parametrize("batched_phase", ["prefill", "decode"])
def test_nccl_ep_rejects_groups_with_different_expert_formats(batched_phase):
    overrides = {
        "algorithm": "ht",
        "layout": "flat",
        "decode": {},
        batched_phase: {"algorithm": "ll", "layout": "expert_major"},
    }
    if batched_phase == "prefill":
        overrides["decode"] = {"algorithm": "ht", "layout": "flat"}
    with pytest.raises(ValueError, match="same expert input format"):
        ParallelConfig(
            data_parallel_size=2,
            enable_expert_parallel=True,
            all2all_backend="nccl_ep",
            nccl_ep_config=overrides,
        )


def test_nccl_ep_rejects_invalid_nested_decode_mode():
    with pytest.raises(ValueError, match="does not support ll/flat"):
        resolve_nccl_ep_config(
            {
                "prefill": {"algorithm": "ll", "layout": "rank_major"},
                "decode": {"layout": "flat"},
            }
        )


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("capacity", [0, -1, True, "4", "dynamic"])
def test_nccl_ep_rejects_invalid_group_capacity(phase, capacity):
    with pytest.raises(ValidationError, match="max_tokens_per_rank"):
        resolve_nccl_ep_config(
            {
                "algorithm": "ll",
                "layout": "rank_major",
                phase: {"max_tokens_per_rank": capacity},
            }
        )


@pytest.mark.parametrize(
    ("overrides", "max_decode_tokens", "expected"),
    [
        ({}, 32, (None, None)),
        ({"prefill": {"max_tokens_per_rank": "auto"}}, 32, (128, None)),
        ({"decode": {"max_tokens_per_rank": "auto"}}, 32, (128, 32)),
        ({"decode": {"max_tokens_per_rank": "auto"}}, 256, (128, 128)),
        ({"decode": {"max_tokens_per_rank": 128}}, 32, (128, 128)),
        (
            {
                "prefill": {"max_tokens_per_rank": 256},
                "decode": {"max_tokens_per_rank": "auto"},
            },
            192,
            (256, 128),
        ),
        (
            {
                "prefill": {"max_tokens_per_rank": 256},
                "decode": {"max_tokens_per_rank": 4},
            },
            32,
            (256, 4),
        ),
    ],
)
def test_nccl_ep_resolves_group_capacities(overrides, max_decode_tokens, expected):
    mode = resolve_nccl_ep_config(
        {"algorithm": "ll", "layout": "rank_major", **overrides}
    )
    effective = mode.resolve_group_capacities(
        max_num_batched_tokens=128, max_decode_tokens=max_decode_tokens
    )

    assert (effective.algorithm, effective.layout) == ("ll", "rank_major")
    assert (
        effective.prefill.max_tokens_per_rank if effective.prefill else None,
        effective.decode.max_tokens_per_rank if effective.decode else None,
    ) == expected


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        (
            {"prefill": {"max_tokens_per_rank": 127}},
            r"prefill\.max_tokens_per_rank must be at least max_num_batched_tokens",
        ),
        (
            {
                "decode": {
                    "algorithm": "ht",
                    "layout": "flat",
                    "max_tokens_per_rank": 128,
                }
            },
            r"decode\.max_tokens_per_rank must be smaller",
        ),
        (
            {"decode": {"max_tokens_per_rank": 129}},
            r"decode\.max_tokens_per_rank must be smaller",
        ),
    ],
)
def test_nccl_ep_rejects_incompatible_group_capacities(overrides, error):
    mode = resolve_nccl_ep_config(
        {"algorithm": "ll", "layout": "rank_major", **overrides}
    )
    with pytest.raises(ValueError, match=error):
        mode.resolve_group_capacities(max_num_batched_tokens=128, max_decode_tokens=32)


@pytest.mark.parametrize(
    ("algorithm", "layout", "uses_batched_experts"),
    [
        ("ht", "flat", False),
        ("ht", "expert_major", False),
        ("ll", "rank_major", False),
        ("ll", "expert_major", True),
    ],
)
def test_parallel_config_accepts_nccl_ep_static_mode(
    algorithm, layout, uses_batched_experts
):
    config = ParallelConfig(
        data_parallel_size=2,
        enable_expert_parallel=True,
        all2all_backend="nccl_ep",
        nccl_ep_config={"algorithm": algorithm, "layout": layout},
    )

    mode = config.resolved_nccl_ep_config
    assert mode is not None
    assert (mode.algorithm, mode.layout) == (algorithm, layout)
    assert mode.uses_batched_experts == uses_batched_experts
    assert config.use_batched_dp_moe == uses_batched_experts


@pytest.mark.parametrize(
    ("algorithm", "layout"),
    [
        ("ht", "flat"),
        ("ht", "expert_major"),
        ("ll", "rank_major"),
        ("ll", "expert_major"),
    ],
)
@pytest.mark.parametrize("tp", [1, 2])
def test_nccl_ep_dbo_accepts_static_layouts(algorithm, layout, tp):
    config = ParallelConfig(
        tensor_parallel_size=tp,
        data_parallel_size=2,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
        all2all_backend="nccl_ep",
        nccl_ep_config={"algorithm": algorithm, "layout": layout, "decode": None},
        enable_dbo=True,
    )
    assert config.num_ubatches == 2
    assert config.dbo_schedule == "dispatch-combine-overlap"


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"ubatch_size": 2}, "NCCL-EP microbatching requires --enable-dbo"),
        (
            {"enable_dbo": True, "dbo_schedule": "all-reduce-overlap"},
            "all-reduce-overlap needs tensor parallelism",
        ),
    ],
)
def test_nccl_ep_microbatching_constraints(options, error):
    with pytest.raises(ValueError, match=error):
        ParallelConfig(
            data_parallel_size=2,
            distributed_executor_backend="mp",
            enable_expert_parallel=True,
            all2all_backend="nccl_ep",
            **options,
        )


def test_nccl_ep_static_mode_enables_sequence_parallel_moe():
    config = ParallelConfig(
        data_parallel_size=2,
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        all2all_backend="nccl_ep",
        nccl_ep_config={"algorithm": "ht", "layout": "flat"},
        distributed_executor_backend="mp",
    )

    assert config.use_sequence_parallel_moe


def test_nccl_ep_tp_only_uses_local_experts():
    parallel = ParallelConfig(
        data_parallel_size=1,
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        all2all_backend="nccl_ep",
        distributed_executor_backend="mp",
    )
    assert not parallel.use_sequence_parallel_moe
    assert not parallel.use_all2all
