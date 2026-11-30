# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import full_layer
from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.config import ParallelConfig
from vllm.config.parallel import EPLBConfig
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu import eplb_utils, model_runner
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.utils import _get_dspark_parallel_config
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    DraftModelSpeculatorConfig,
)


@dataclass(slots=True)
class _FakeHFConfig:
    model_type: str


@dataclass(slots=True)
class _FakeModelConfig:
    hf_config: _FakeHFConfig


@dataclass(slots=True)
class _FakeEPLBConfig:
    num_redundant_experts: int = 0


@dataclass(slots=True)
class _FakeParallelConfig:
    pipeline_parallel_size: int = 2
    tensor_parallel_size: int = 8
    enable_eplb: bool = True
    eplb_config: _FakeEPLBConfig = field(
        default_factory=lambda: _FakeEPLBConfig(num_redundant_experts=32)
    )
    enable_elastic_ep: bool = True

    def __post_init__(self) -> None:
        if not self.enable_eplb and self.eplb_config.num_redundant_experts:
            raise ValueError("redundant experts require EPLB")
        if self.enable_elastic_ep and not self.enable_eplb:
            raise ValueError("elastic EP requires EPLB")


@pytest.mark.parametrize("model_type", ["deepseek_v4", "deepseek_v41"])
@pytest.mark.skipif(
    current_platform.is_rocm(),
    reason="DSV4/DSV41 EPLB is disabled on ROCm",
)
def test_dspark_parallel_config_preserves_eplb_for_dsv4_and_dsv41(
    model_type: str,
):
    target_config = _FakeParallelConfig()
    draft_model_config = _FakeModelConfig(
        hf_config=_FakeHFConfig(model_type=model_type)
    )

    draft_config = _get_dspark_parallel_config(
        target_config,
        tensor_parallel_size=4,
        draft_model_config=draft_model_config,
    )

    assert target_config.pipeline_parallel_size == 2
    assert target_config.tensor_parallel_size == 8
    assert target_config.enable_eplb
    assert target_config.eplb_config.num_redundant_experts == 32
    assert target_config.enable_elastic_ep

    assert draft_config is not target_config
    assert draft_config.pipeline_parallel_size == 1
    assert draft_config.tensor_parallel_size == 4
    assert draft_config.enable_eplb
    assert draft_config.eplb_config.num_redundant_experts == 32
    assert not draft_config.enable_elastic_ep
    assert draft_config.eplb_config is target_config.eplb_config


def test_dspark_parallel_config_can_disable_draft_eplb():
    target_config = _FakeParallelConfig()
    draft_model_config = _FakeModelConfig(
        hf_config=_FakeHFConfig(model_type="deepseek_v41")
    )

    draft_config = _get_dspark_parallel_config(
        target_config,
        tensor_parallel_size=4,
        draft_model_config=draft_model_config,
        draft_enable_eplb=False,
    )

    assert not draft_config.enable_eplb
    assert draft_config.eplb_config.num_redundant_experts == 0
    assert target_config.enable_eplb
    assert target_config.eplb_config.num_redundant_experts == 32


@pytest.mark.parametrize("pcp_size", [1, 4])
@pytest.mark.parametrize("dcp_size", [1, 4])
@pytest.mark.parametrize("use_mla", [False, True])
def test_draft_context_parallelism_without_changing_target(pcp_size, dcp_size, use_mla):
    target_parallel = ParallelConfig(
        tensor_parallel_size=4,
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=dcp_size,
        cp_kv_cache_interleave_size=16,
        distributed_executor_backend="mp",
    )

    class CapturedConfig(Exception):
        pass

    class _TargetConfig:
        def __init__(self, parallel_config, speculative_config):
            self.parallel_config = parallel_config
            self.speculative_config = speculative_config

        @property
        def scheduler_config(self):
            raise CapturedConfig(self)

    target_config = _TargetConfig(
        parallel_config=target_parallel,
        speculative_config=SimpleNamespace(
            method="dflash",
            num_speculative_tokens=2,
            draft_model_config=None,
            draft_decode_context_parallel_size=dcp_size if use_mla else 1,
        ),
    )

    with pytest.raises(CapturedConfig) as captured:
        DFlashSpeculator(target_config, device=None)
    draft_parallel = captured.value.args[0].parallel_config
    assert draft_parallel.tensor_parallel_size == 4
    assert draft_parallel.prefill_context_parallel_size == pcp_size
    assert draft_parallel.decode_context_parallel_size == (dcp_size if use_mla else 1)
    assert draft_parallel.cp_kv_cache_interleave_size == 16
    assert target_parallel.prefill_context_parallel_size == pcp_size
    assert target_parallel.decode_context_parallel_size == dcp_size
    assert target_parallel.cp_kv_cache_interleave_size == 16


@pytest.mark.parametrize("draft_enable_eplb", [False, True])
@pytest.mark.parametrize("target_redundant_experts", [0, 16])
def test_dspark_pcp_only_eplb_respects_draft_enable_eplb(
    monkeypatch, draft_enable_eplb: bool, target_redundant_experts: int
):
    """PCP-only EP + EPLB (#68282): DSpark preserves physical PCP topology so
    initialization does not fail with TP=PCP=DP=1, draft EPLB config and
    registration follow `draft_enable_eplb`, and target settings stay intact."""
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)

    target_parallel = ParallelConfig(
        tensor_parallel_size=1,
        prefill_context_parallel_size=16,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(num_redundant_experts=target_redundant_experts),
        distributed_executor_backend="mp",
    )

    class CapturedConfig(Exception):
        pass

    class _TargetConfig:
        def __init__(self, parallel_config, speculative_config):
            self.parallel_config = parallel_config
            self.speculative_config = speculative_config

        @property
        def scheduler_config(self):
            raise CapturedConfig(self)

    draft_model_config = SimpleNamespace(
        model="dspark-v41",
        hf_config=SimpleNamespace(model_type="deepseek_v41"),
        is_moe=True,
    )
    spec_config = fake_speculative_config(
        method="dspark",
        draft_model_config=draft_model_config,
        draft_decode_context_parallel_size=1,
        draft_enable_eplb=draft_enable_eplb,
        num_speculative_tokens=2,
    )
    target_config = _TargetConfig(
        parallel_config=target_parallel,
        speculative_config=spec_config,
    )

    with pytest.raises(CapturedConfig) as captured:
        DSparkSpeculator(target_config, device=None)
    init_parallel = captured.value.args[0].parallel_config
    assert init_parallel.prefill_context_parallel_size == 16
    assert init_parallel.enable_eplb

    draft_parallel = _get_dspark_parallel_config(
        init_parallel,
        tensor_parallel_size=1,
        draft_model_config=draft_model_config,
        draft_enable_eplb=draft_enable_eplb,
    )
    assert draft_parallel.prefill_context_parallel_size == 16
    assert draft_parallel.enable_eplb is draft_enable_eplb
    assert draft_parallel.eplb_config.num_redundant_experts == (
        target_redundant_experts if draft_enable_eplb else 0
    )

    # Target topology, EPLB enablement, and redundant expert count stay intact.
    assert target_parallel.prefill_context_parallel_size == 16
    assert target_parallel.enable_eplb
    assert target_parallel.eplb_config.num_redundant_experts == target_redundant_experts

    # Draft EPLB registration follows `draft_enable_eplb`; target still registers.
    add_model_calls: list[tuple[object, object, str | None]] = []
    fake_state = SimpleNamespace(
        add_model=lambda model, cfg, model_name=None: add_model_calls.append(
            (model, cfg, model_name)
        )
    )
    controller = eplb_utils.EPLBController(target_parallel, torch.device("cpu"))
    controller.state = fake_state
    draft_model = SimpleNamespace(is_moe=True)
    target_model = SimpleNamespace(is_moe=True)
    target_model_config = SimpleNamespace(model="deepseek-v41")
    monkeypatch.setattr(
        eplb_utils,
        "get_mixture_of_experts_model",
        lambda model: model if getattr(model, "is_moe", False) else None,
    )
    registered_state: list[object] = []
    speculator = SimpleNamespace(
        model=draft_model,
        set_eplb_state=registered_state.append,
    )

    draft_added = controller.maybe_register_speculator(
        speculator, spec_config, load_dummy_weights=False
    )
    target_added = controller.maybe_register_model(target_model, target_model_config)

    assert draft_added is draft_enable_eplb
    assert target_added is True
    expected_calls: list[tuple[object, object, str | None]] = [
        (target_model, target_model_config, None)
    ]
    if draft_enable_eplb:
        expected_calls.insert(
            0, (draft_model, draft_model_config, "dspark-v41 (draft)")
        )
        assert registered_state == [fake_state]
    else:
        assert registered_state == []
    assert add_model_calls == expected_calls


@pytest.mark.parametrize("dflash", [False, True])
@pytest.mark.parametrize("use_mla", [False, True])
@pytest.mark.parametrize(
    "window_config",
    [
        {},
        {"sliding_window": 2051},
        # Windowed layers resolved from the DFlash config alone.
        {"dflash_config": {"use_swa": True, "swa_window_size": 2051}},
        {"layer_types": ["full_attention", "sliding_attention"]},
    ],
)
def test_default_draft_decode_context_parallel_size(dflash, use_mla, window_config):
    spec = SimpleNamespace(
        target_parallel_config=SimpleNamespace(decode_context_parallel_size=4),
        draft_model_config=SimpleNamespace(
            use_mla=use_mla,
            hf_config=SimpleNamespace(**window_config),
            get_sliding_window=lambda: window_config.get("sliding_window"),
        ),
    )
    config_cls = DFlashSpeculatorConfig if dflash else DraftModelSpeculatorConfig
    # Only full-attention MLA DFlash drafts shard their cache with the target.
    expected = 1 if dflash and (not use_mla or window_config) else 4
    assert config_cls.default_draft_decode_context_parallel_size(spec) == expected


@pytest.mark.parametrize("draft_dcp_size", [1, 4])
def test_dflash_rejects_windowed_draft_layers_under_dcp(monkeypatch, draft_dcp_size):
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash_module

    layers = {
        "draft.0.attn": SimpleNamespace(sliding_window=None),
        "draft.1.attn": SimpleNamespace(sliding_window=128),
    }
    monkeypatch.setattr(DraftModelSpeculator, "load_model", lambda self, _: None)
    monkeypatch.setattr(
        dflash_module,
        "get_layers_from_vllm_config",
        lambda _config, _type, names: {name: layers[name] for name in names},
    )
    speculator = object.__new__(DFlashSpeculator)
    speculator.vllm_config = None
    speculator.dcp_size = draft_dcp_size
    speculator.draft_attn_layer_names = set(layers)

    if draft_dcp_size == 1:
        speculator.load_model(None)
    else:
        with pytest.raises(ValueError, match=r"\['draft.1.attn'\]"):
            speculator.load_model(None)


@pytest.mark.parametrize("configured_dcp", [1, 4])
def test_attention_uses_draft_dcp_setting_inside_target_process_group(
    monkeypatch, configured_dcp
):
    import vllm.config as config_module
    from vllm.distributed import parallel_state
    from vllm.v1.attention.backend import AttentionImplBase, AttentionMetadata

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=configured_dcp)
    )
    monkeypatch.setattr(
        config_module, "get_current_vllm_config_or_none", lambda: config
    )

    monkeypatch.setattr(
        parallel_state, "_DCP", SimpleNamespace(world_size=4, rank_in_group=2)
    )
    impl: AttentionImplBase[AttentionMetadata] = AttentionImplBase()
    assert impl.dcp_world_size == configured_dcp
    assert impl.dcp_rank == (0 if configured_dcp == 1 else 2)


@pytest.mark.parametrize("draft_dcp_size", [1, 4])
def test_runner_marks_only_replicated_draft_caches(monkeypatch, draft_dcp_size):
    layer = full_layer(
        AttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
    )
    monkeypatch.setattr(
        model_runner,
        "get_kv_cache_layer_configs",
        lambda _: {"target": layer, "draft": layer},
    )
    runner = object.__new__(model_runner.GPUModelRunner)
    runner.vllm_config = None
    runner.dcp_size = 4
    runner.speculator = object.__new__(DFlashSpeculator)
    runner.speculator.dcp_size = draft_dcp_size
    runner.speculator.draft_attn_layer_names = {"draft"}

    layer_configs = runner.get_kv_cache_layer_configs()

    assert layer_configs["target"].spec.dcp_sharded
    assert layer_configs["draft"].spec.dcp_sharded == (draft_dcp_size == 4)
