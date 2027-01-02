# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import full_layer
from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.config import EPLBConfig, LoadConfig, ParallelConfig, SpeculativeConfig
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu import eplb_utils, model_runner
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.utils import _get_dspark_parallel_config
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    DraftModelSpeculatorConfig,
)


class _FakeSpecConfig(SpeculativeConfig):
    @property
    def speculator_config(self):
        return DSparkSpeculatorConfig(self)


@dataclass(slots=True)
class _FakeHFConfig:
    model_type: str


@dataclass(slots=True)
class _FakeModelConfig:
    hf_config: _FakeHFConfig


@dataclass(slots=True)
class _FakeEPLBConfig:
    num_redundant_experts: int = 0
    initial_placement: str | None = None


@dataclass(slots=True)
class _FakeParallelConfig:
    pipeline_parallel_size: int = 2
    tensor_parallel_size: int = 8
    enable_eplb: bool = True
    eplb_config: _FakeEPLBConfig = field(
        default_factory=lambda: _FakeEPLBConfig(num_redundant_experts=32)
    )
    enable_elastic_ep: bool = True
    data_parallel_index: int = 0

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


@pytest.mark.parametrize(
    ("enable_eplb", "draft_enable_eplb"),
    [
        (False, True),
        (True, True),
        (True, False),
    ],
)
def test_dspark_parallel_config_preserves_data_parallel_index(
    monkeypatch, enable_eplb: bool, draft_enable_eplb: bool
):
    if enable_eplb:
        monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)

    target_config = ParallelConfig(
        tensor_parallel_size=2,
        data_parallel_size=2,
        data_parallel_rank=1,
        enable_expert_parallel=enable_eplb,
        enable_eplb=enable_eplb,
        eplb_config=EPLBConfig(num_redundant_experts=2 if enable_eplb else 0),
        distributed_executor_backend="mp",
    )
    # Independent dense DP ranks reset data_parallel_rank to 0 while keeping
    # the original replica index in data_parallel_index.
    target_config.reconfigure_for_independent_dp_rank()
    assert target_config.data_parallel_rank == 0
    assert target_config.data_parallel_index == 1

    draft_model_config = _FakeModelConfig(
        hf_config=_FakeHFConfig(model_type="deepseek_v4")
    )

    draft_config = _get_dspark_parallel_config(
        target_config,
        tensor_parallel_size=2,
        draft_model_config=draft_model_config,
        draft_enable_eplb=draft_enable_eplb,
    )

    assert draft_config.data_parallel_index == 1
    assert target_config.data_parallel_index == 1
    assert draft_config.enable_eplb == (enable_eplb and draft_enable_eplb)


@pytest.mark.parametrize(
    ("draft_enable_eplb", "resolved_redundant_experts"),
    [(False, None), (True, 2)],
)
def test_load_dspark_model_preserves_data_parallel_index_after_draft_overrides(
    monkeypatch,
    draft_enable_eplb: bool,
    resolved_redundant_experts: int | None,
):
    """Draft EPLB overrides call replace() again and must not drop the DP index."""
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)

    target_parallel = ParallelConfig(
        tensor_parallel_size=2,
        data_parallel_size=2,
        data_parallel_rank=1,
        enable_expert_parallel=draft_enable_eplb,
        enable_eplb=draft_enable_eplb,
        eplb_config=EPLBConfig(num_redundant_experts=2 if draft_enable_eplb else 0),
        distributed_executor_backend="mp",
    )
    target_parallel.reconfigure_for_independent_dp_rank()
    assert target_parallel.data_parallel_rank == 0
    assert target_parallel.data_parallel_index == 1

    draft_model_config = _FakeModelConfig(
        hf_config=_FakeHFConfig(model_type="deepseek_v4")
    )

    class _FakeDraftSpecConfig:
        apply_draft_overrides = SpeculativeConfig.apply_draft_overrides
        apply_draft_eplb_overrides = SpeculativeConfig.apply_draft_eplb_overrides
        _apply_draft_eplb_override = SpeculativeConfig._apply_draft_eplb_override

    spec_config = _FakeDraftSpecConfig()
    spec_config.draft_model_config = draft_model_config
    spec_config.draft_parallel_config = ParallelConfig(
        tensor_parallel_size=2, distributed_executor_backend="mp"
    )
    spec_config.attention_backend = None
    spec_config.moe_backend = None
    spec_config.kv_cache_dtype = None
    spec_config.draft_load_config = None
    spec_config.draft_enable_eplb = draft_enable_eplb
    spec_config.resolved_draft_num_redundant_experts = resolved_redundant_experts

    @dataclass(slots=True)
    class _FakeAttentionConfig:
        backend: object | None = None
        use_non_causal: bool = False

    @dataclass(slots=True)
    class _FakeCacheConfig:
        cache_dtype: str = "auto"
        kv_cache_dtype_per_layer: dict[str, str] = field(default_factory=dict)

    @dataclass(slots=True)
    class _FakeVllmConfig:
        parallel_config: ParallelConfig
        speculative_config: object
        attention_config: _FakeAttentionConfig = field(
            default_factory=_FakeAttentionConfig
        )
        cache_config: _FakeCacheConfig = field(default_factory=_FakeCacheConfig)
        load_config: LoadConfig = field(default_factory=LoadConfig)
        quant_config: object | None = None

    target_vllm_config = _FakeVllmConfig(
        parallel_config=target_parallel,
        speculative_config=spec_config,
    )

    class _Captured(Exception):
        pass

    captured: dict[str, object] = {}

    def _fake_get_model(*, vllm_config, model_config):
        captured["vllm_config"] = vllm_config
        raise _Captured

    monkeypatch.setattr("vllm.model_executor.model_loader.get_model", _fake_get_model)
    monkeypatch.setattr(
        "vllm.compilation.backends.set_model_tag",
        lambda _: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        "vllm.model_executor.models.qwen3_dflash.dflash_has_any_non_causal",
        lambda _: False,
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.get_draft_load_config",
        lambda _: LoadConfig(),
    )
    monkeypatch.setattr(
        "vllm.model_executor.models.utils.get_draft_quant_config",
        lambda _: None,
    )

    import vllm.v1.worker.gpu.spec_decode.dspark.utils as dspark_utils

    with pytest.raises(_Captured):
        dspark_utils.load_dspark_model(object(), target_vllm_config)

    draft_vllm_config = captured["vllm_config"]
    assert draft_vllm_config.parallel_config.data_parallel_index == 1
    assert draft_vllm_config.parallel_config.enable_eplb is draft_enable_eplb
    assert draft_vllm_config.parallel_config.eplb_config.num_redundant_experts == (
        resolved_redundant_experts or 0
    )
    assert target_vllm_config.parallel_config.data_parallel_index == 1
    assert target_vllm_config.parallel_config.enable_eplb is draft_enable_eplb
    assert target_vllm_config.parallel_config.eplb_config.num_redundant_experts == (
        2 if draft_enable_eplb else 0
    )


def test_dspark_parallel_config_can_disable_draft_eplb():
    target_config = _FakeParallelConfig(
        eplb_config=_FakeEPLBConfig(num_redundant_experts=32, initial_placement="p.npz")
    )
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
    # the target's placement plan does not apply to a draft without EPLB
    assert draft_config.eplb_config.initial_placement is None
    assert target_config.enable_eplb
    assert target_config.eplb_config.num_redundant_experts == 32
    assert target_config.eplb_config.initial_placement == "p.npz"


def test_dspark_parallel_config_drops_initial_placement_with_draft_eplb(monkeypatch):
    """A DSpark draft that registers with EPLB keeps the target's EPLB
    settings but never loads the target's placement plan."""
    import vllm.v1.worker.gpu.spec_decode.dspark.utils as dspark_utils

    monkeypatch.setattr(dspark_utils, "dspark_draft_supports_eplb", lambda _: True)
    target_config = _FakeParallelConfig(
        eplb_config=_FakeEPLBConfig(num_redundant_experts=32, initial_placement="p.npz")
    )
    draft_config = _get_dspark_parallel_config(
        target_config,
        tensor_parallel_size=4,
        draft_model_config=_FakeModelConfig(
            hf_config=_FakeHFConfig(model_type="deepseek_v41")
        ),
    )

    assert draft_config.enable_eplb
    assert draft_config.eplb_config.num_redundant_experts == 32
    assert draft_config.eplb_config.initial_placement is None
    assert target_config.eplb_config.initial_placement == "p.npz"


@pytest.mark.parametrize("pcp_size", [1, 4])
@pytest.mark.parametrize("dcp_size", [1, 4])
@pytest.mark.parametrize("use_mla", [False, True])
def test_draft_context_parallelism_without_changing_target(pcp_size, dcp_size, use_mla):
    target_parallel = ParallelConfig(
        tensor_parallel_size=4,
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=dcp_size,
        tensor_parallel_group_sizes={"q_proj": 4},
        prefill_context_parallel_group_sizes={"attention": 1},
        decode_context_parallel_group_sizes={"indexer": dcp_size},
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
        speculative_config=fake_speculative_config(
            method="dflash",
            enable_adaptive_verification=False,
            num_speculative_tokens=2,
            draft_model_config=SimpleNamespace(use_mla=use_mla),
            draft_decode_context_parallel_size=dcp_size if use_mla else 1,
        ),
    )

    with pytest.raises(CapturedConfig) as captured:
        DFlashSpeculator(target_config, device=None)
    draft_parallel = captured.value.args[0].parallel_config
    assert draft_parallel.tensor_parallel_size == 4
    # Only an MLA draft with DCP replicates its queries like the target.
    assert draft_parallel.tensor_parallel_group_sizes == (
        {"q_proj": 4} if use_mla and dcp_size > 1 else {}
    )
    for config, num_overrides in ((draft_parallel, 0), (target_parallel, 1)):
        assert len(config.prefill_context_parallel_group_sizes) == num_overrides
        assert len(config.decode_context_parallel_group_sizes) == num_overrides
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
        use_mla=True,
        hf_config=SimpleNamespace(model_type="deepseek_v41"),
        is_moe=True,
    )
    spec_config = object.__new__(_FakeSpecConfig)
    spec_config.method = "dspark"
    spec_config.draft_model_config = draft_model_config
    spec_config.draft_decode_context_parallel_size = 1
    spec_config.draft_enable_eplb = draft_enable_eplb
    spec_config.num_speculative_tokens = 2
    target_config = _TargetConfig(
        parallel_config=target_parallel,
        speculative_config=spec_config,
    )

    with pytest.raises(CapturedConfig) as captured:
        DSparkSpeculator(target_config, device=None)
    init_parallel = captured.value.args[0].parallel_config
    assert init_parallel.prefill_context_parallel_size == 16
    assert init_parallel.enable_eplb is draft_enable_eplb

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
        add_model=lambda model, cfg, model_name=None, is_draft=False: (
            add_model_calls.append((model, cfg, model_name))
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
    runner.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(sliding_window_cache_dtype=None)
    )
    runner.dcp_size = 4
    runner.speculator = object.__new__(DFlashSpeculator)
    runner.speculator.dcp_size = draft_dcp_size
    runner.speculator.draft_attn_layer_names = {"draft"}

    layer_configs = runner.get_kv_cache_layer_configs()

    assert layer_configs["target"].spec.dcp_sharded
    assert layer_configs["draft"].spec.dcp_sharded == (draft_dcp_size == 4)


@pytest.mark.parametrize("pcp_size", [1, 2])
def test_dspark_draft_logits_stay_replicated_under_pcp(monkeypatch, pcp_size: int):
    from vllm.v1.worker.gpu.spec_decode import draft_logits as draft_logits_module
    from vllm.v1.worker.gpu.spec_decode import speculator as speculator_module

    target_parallel = ParallelConfig(
        tensor_parallel_size=2,
        prefill_context_parallel_size=pcp_size,
        distributed_executor_backend="mp",
    )
    speculative_config = SimpleNamespace(
        draft_decode_context_parallel_size=1,
        enable_adaptive_verification=False,
    )
    speculative_config.speculator_config = DSparkSpeculatorConfig(speculative_config)
    target_config = SimpleNamespace(
        parallel_config=target_parallel,
        speculative_config=speculative_config,
        model_config=SimpleNamespace(head_dtype=torch.float32),
    )

    class _StopInit(Exception):
        pass

    created: list[DSparkSpeculator] = []

    def _capture_init(self, config, device):
        self.vllm_config = config
        self.max_num_reqs = 8
        self.num_speculative_steps = 2
        self.vocab_size = 4
        self.device = torch.device("cpu")
        self.draft_watermarker = None
        self.model = SimpleNamespace()
        created.append(self)
        raise _StopInit

    monkeypatch.setattr(DraftModelSpeculator, "__init__", _capture_init)
    with pytest.raises(_StopInit):
        DSparkSpeculator(target_config, device=torch.device("cpu"))

    speculator = created[0]
    monkeypatch.setattr(
        speculator_module, "batch_sharded_sampling_enabled", lambda *_: True
    )
    monkeypatch.setattr(
        draft_logits_module,
        "get_tp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=2),
    )
    speculator._init_draft_logits(target_model=None)

    assert speculator.draft_logits is not None
    assert (speculator.draft_logits.row_mapping is not None) == (pcp_size == 1)
    assert speculator.draft_logits.values.shape[0] == (4 if pcp_size == 1 else 8)


def test_dspark_pcp_dummy_run_resets_block_tables(monkeypatch):
    dummy_calls: list[int] = []
    speculator = object.__new__(DSparkSpeculator)
    speculator.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=128)
    )
    speculator.context_kv_only = False
    speculator.num_query_per_req = 4
    speculator.pcp_manager = object()
    speculator._replicated_pcp_draft = False
    speculator.draft_kv_cache_group_id = 0
    speculator.draft_kv_cache_group_ids = []
    speculator.draft_tokens = torch.zeros((4, 4), dtype=torch.int32)
    speculator.block_tables = SimpleNamespace(
        get_dummy_block_tables=lambda n: dummy_calls.append(n)
    )
    monkeypatch.setattr(speculator, "_store_hidden_states", lambda *_: None)
    monkeypatch.setattr(speculator, "_precompute_context_kv", lambda *_: None)

    input_batch = SimpleNamespace(
        num_reqs=2,
        num_tokens=4,
        seq_lens_cpu_upper_bound=torch.tensor([8, 8], dtype=torch.int32),
    )
    speculator.propose(
        input_batch=input_batch,
        attn_metadata={},
        slot_mappings={},
        last_hidden_states=torch.empty(0),
        aux_hidden_states=None,
        num_sampled=torch.empty(0),
        num_rejected=torch.empty(0),
        last_sampled=torch.empty(0),
        next_prefill_tokens=torch.empty(0),
        temperature=torch.empty(0),
        seeds=torch.empty(0),
        dummy_run=True,
        num_speculative_tokens=0,
    )

    assert dummy_calls == [2]


@pytest.mark.parametrize(
    ("draft_enable_eplb", "model_type"),
    [(False, "deepseek_v41"), (True, "mistral_large_4")],
)
def test_dspark_pcp_only_disables_unused_draft_eplb(
    monkeypatch, draft_enable_eplb: bool, model_type: str
):
    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    target_parallel = ParallelConfig(
        tensor_parallel_size=1,
        prefill_context_parallel_size=4,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(num_redundant_experts=4),
        distributed_executor_backend="mp",
    )

    speculative_config = object.__new__(_FakeSpecConfig)
    speculative_config.draft_enable_eplb = draft_enable_eplb
    speculative_config.draft_decode_context_parallel_size = 1
    speculative_config.enable_adaptive_verification = False
    speculative_config.resolved_draft_num_redundant_experts = None
    speculative_config.draft_model_config = _FakeModelConfig(
        hf_config=_FakeHFConfig(model_type=model_type)
    )
    target_config = SimpleNamespace(
        parallel_config=target_parallel, speculative_config=speculative_config
    )

    class _CapturedConfig(Exception):
        pass

    def _capture_init(self, config, device):
        raise _CapturedConfig(config)

    monkeypatch.setattr(DraftModelSpeculator, "__init__", _capture_init)
    with pytest.raises(_CapturedConfig) as captured:
        DSparkSpeculator(target_config, device=torch.device("cpu"))

    draft_parallel = captured.value.args[0].parallel_config
    assert draft_parallel.prefill_context_parallel_size == 4
    assert not draft_parallel.enable_eplb
    assert draft_parallel.eplb_config.num_redundant_experts == 0
    assert target_parallel.prefill_context_parallel_size == 4
    assert target_parallel.enable_eplb
    assert target_parallel.eplb_config.num_redundant_experts == 4
