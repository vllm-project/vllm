# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the opt-in `skip_draft_when_k0` speculative config option.

The option skips the draft-model forward on decode steps whose
dynamically resolved `num_speculative_tokens` is 0 (the `DSD K=0` sync
pass normally kept for a possible K>0 resume). It never skips a step
that schedules prompt tokens. It is refused for EAGLE-family methods: a
full-attention drafter's acceptance collapses non-recovering after
unsynced K=0 steps (issue #53420).
"""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.config.model import ModelConfig
from vllm.config.parallel import ParallelConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.spec_decode import speculator_config
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
    DFlash2Speculator,
)
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    register_speculative_method,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

MODEL = "facebook/opt-125m"
DYNAMIC_SCHEDULE = [(1, 1, 0), (2, 16, 2)]


def _spec_config(**kwargs) -> SpeculativeConfig:
    target = ModelConfig(model=MODEL)
    parallel = ParallelConfig(pipeline_parallel_size=1, tensor_parallel_size=1)
    defaults = dict(
        method="draft_model",
        model=MODEL,
        target_model_config=target,
        target_parallel_config=parallel,
        num_speculative_tokens=2,
    )
    defaults.update(kwargs)
    return SpeculativeConfig(**defaults)


_VALIDATOR_SPECULATOR_CLASS = {
    "mtp": "vllm.v1.worker.gpu.spec_decode.mtp.speculator.MTPSpeculator",
    "dflash": "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator",
    # Rejected methods resolve to speculators outside the allowlist; the
    # validator's method gate raises before this is consulted.
    "eagle": "vllm.v1.worker.gpu.spec_decode.eagle.speculator.EagleSpeculator",
    "eagle3": "vllm.v1.worker.gpu.spec_decode.eagle.speculator.EagleSpeculator",
    "dspark": "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator",
}


def _validator_target(
    method: str,
    dynamic: bool = True,
    prefill_skip_draft_verification: bool = False,
    prefill_context_kv_only: bool = False,
):
    """Bare config for the validator: only the fields it reads. The
    speculator is what the resolved draft architecture would select;
    `speculator_config` is a derived property, so it is overridden on a
    per-call subclass rather than assigned."""
    speculator_class = _VALIDATOR_SPECULATOR_CLASS.get(
        method, "vllm.v1.worker.gpu.spec_decode.ngram.speculator.NgramGPUSpeculator"
    )

    class _Target(SpeculativeConfig):
        @property
        def speculator_config(self):
            return SimpleNamespace(speculator_class=speculator_class)

    config = _Target.__new__(_Target)
    config.method = method
    config.skip_draft_when_k0 = True
    config.prefill_skip_draft_verification = prefill_skip_draft_verification
    config.prefill_context_kv_only = prefill_context_kv_only
    config.num_speculative_tokens_per_batch_size = DYNAMIC_SCHEDULE if dynamic else None
    return config


@pytest.mark.cpu_test
def test_validator_accepts_mtp():
    _validator_target("mtp")._validate_skip_draft_when_k0(
        warn_without_dynamic_schedule=True
    )  # must not raise


@pytest.mark.cpu_test
def test_refused_for_unvalidated_dspark():
    """DSpark inherits DFlash's propose() and with it the skip, but no DSpark
    checkpoint has been measured across unsynced K=0 steps: refused as
    unvalidated."""
    with pytest.raises(ValueError, match="unvalidated"):
        _validator_target("dspark")._validate_skip_draft_when_k0()


@pytest.mark.cpu_test
def test_validator_accepts_dflash():
    _validator_target("dflash")._validate_skip_draft_when_k0(
        warn_without_dynamic_schedule=True
    )  # must not raise


@pytest.mark.cpu_test
def test_refused_for_explicit_eagle_methods_without_model_access():
    """The rejection must fire before any draft-config work: an
    explicit eagle-family method is refused even with a bogus model
    path (no download / filesystem access happens)."""
    with pytest.raises(ValueError, match="skip_draft_when_k0"):
        SpeculativeConfig(
            method="eagle3",
            model="/nonexistent/path",
            num_speculative_tokens=2,
            skip_draft_when_k0=True,
        )
    with pytest.raises(ValueError, match="skip_draft_when_k0"):
        SpeculativeConfig(
            method="eagle",
            model="/nonexistent/path",
            num_speculative_tokens=2,
            skip_draft_when_k0=True,
        )


@pytest.mark.cpu_test
def test_warning_without_dynamic_schedule(caplog):
    with caplog.at_level("WARNING", logger="vllm.config.speculative"):
        _validator_target("mtp", dynamic=False)._validate_skip_draft_when_k0(
            warn_without_dynamic_schedule=True
        )
    assert any(
        "skip_draft_when_k0 is intended for use with" in rec.message
        for rec in caplog.records
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "field",
    ["prefill_skip_draft_verification", "prefill_context_kv_only"],
)
def test_refused_with_prefill_instance_modes(field):
    """P/D prefill instances must still write/transfer drafter KV, so the
    opt-in is refused with either prefill-only mode."""
    with pytest.raises(ValueError, match="not supported with"):
        _validator_target("mtp", **{field: True})._validate_skip_draft_when_k0()


@pytest.mark.cpu_test
def test_skip_does_not_fire_when_k_unresolved():
    """num_speculative_tokens=None (no dynamic resolution information):
    the skip must not fire — propose proceeds (sentinel)."""
    spec = _bare_speculator(skip=True)
    with pytest.raises(SentinelError):
        _call_propose(spec, _k0_batch(num_reqs=2), num_speculative_tokens=None)


class _ConcreteSpeculator(TargetDependentARSpeculator):
    """Stub making the abstract base instantiable via __new__."""

    def load_draft_model(self, *args, **kwargs):  # pragma: no cover
        raise NotImplementedError


def _bare_speculator(skip: bool) -> TargetDependentARSpeculator:
    """Only the state propose() touches before the K=0 branch."""
    spec = _ConcreteSpeculator.__new__(_ConcreteSpeculator)
    spec.skip_draft_when_k0 = skip
    spec.draft_tokens = torch.zeros(4, 2, dtype=torch.int64)
    spec.num_speculative_steps = 2
    # max_model_len is a derived property on the speculator base.
    spec.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=128))
    spec.hidden_states = torch.zeros(8, 8)
    spec.dtype = torch.float32
    # sentinel on the first method call after the hidden-state copy:
    # if propose() runs past the K=0 skip branch it reaches this and
    # raises, proving the prefill path was entered.
    spec._copy_request_inputs = _sentinel
    return spec


def _sentinel(*args, **kwargs):
    raise SentinelError()


def _k0_batch(num_reqs: int = 2, has_prefill: bool = False):
    return SimpleNamespace(
        num_tokens=num_reqs,
        num_tokens_after_padding=num_reqs,
        num_reqs=num_reqs,
        num_scheduled_tokens=torch.ones(num_reqs, dtype=torch.int64),
        seq_lens_cpu_upper_bound=torch.full((num_reqs,), 8, dtype=torch.int64),
        idx_mapping=torch.arange(num_reqs, dtype=torch.int64),
        has_prefill=has_prefill,
    )


def _dp_sync_state(any_has_prefill: bool) -> DPSyncState:
    return DPSyncState(
        num_tokens_across_dp=torch.ones(2, dtype=torch.int32),
        uniform_token_count=None,
        max_query_len=None,
        eager=True,
        num_reqs=2,
        any_has_prefill=any_has_prefill,
    )


def _call_propose(spec, batch, num_speculative_tokens=0, dp_sync_state=None):
    return spec.propose(
        batch,
        {},
        {},
        torch.zeros(batch.num_tokens, 8),
        None,
        torch.zeros(batch.num_reqs, dtype=torch.int64),  # num_sampled
        torch.zeros(batch.num_reqs, dtype=torch.int64),  # num_rejected
        torch.zeros(4, dtype=torch.int64),  # last_sampled
        torch.zeros(4, dtype=torch.int64),  # next_prefill_tokens
        torch.zeros(4, dtype=torch.float32),  # temperature
        torch.zeros(4, dtype=torch.int64),  # seeds
        num_speculative_tokens=num_speculative_tokens,
        dp_sync_state=dp_sync_state,
    )


@pytest.mark.cpu_test
def test_skip_returns_invalidated_full_width_without_running_prefill():
    """K=0 + flag on: propose returns a full-width [num_reqs, K] buffer of
    invalidated (-1) drafts immediately; the draft prefill path is never
    entered (proved by a sentinel raised from the first prefill-path helper
    propose would otherwise reach)."""
    spec = _bare_speculator(skip=True)
    with patch(
        "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator."
        "prepare_prefill_inputs",
        side_effect=AssertionError("prefill path must not run"),
    ):
        out = _call_propose(spec, _k0_batch(num_reqs=2))  # must NOT raise
    assert out.shape == (2, 2)
    assert out.dtype == torch.int64
    assert torch.all(out == -1)


@pytest.mark.cpu_test
def test_flag_off_still_enters_prefill_path_at_k0():
    """K=0 + flag off (default): behavior unchanged — propose continues
    into the prefill path (sentinel fires), preserving the draft KV
    sync forward."""
    spec = _bare_speculator(skip=False)
    with pytest.raises(SentinelError):
        _call_propose(spec, _k0_batch(num_reqs=2))


@pytest.mark.cpu_test
def test_skip_does_not_fire_when_k_is_positive():
    """K=2 + flag on: no early return — propose proceeds (sentinel)."""
    spec = _bare_speculator(skip=True)
    with pytest.raises(SentinelError):
        _call_propose(spec, _k0_batch(num_reqs=2), num_speculative_tokens=2)


@pytest.mark.cpu_test
def test_skip_does_not_fire_on_prefill_steps():
    """K=0 + flag on + has_prefill=True: never skip a step that schedules
    prompt tokens, since the drafter must still write its prompt KV."""
    spec = _bare_speculator(skip=True)
    with pytest.raises(SentinelError):
        _call_propose(spec, _k0_batch(num_reqs=2, has_prefill=True))


@pytest.mark.cpu_test
def test_skip_uses_agreed_dp_prefill_state():
    """Under DP, a decode-only local batch must not skip when any peer rank
    scheduled prompt tokens (the ranks would diverge on EP collectives)."""
    spec = _bare_speculator(skip=True)
    out = _call_propose(
        spec, _k0_batch(num_reqs=2), dp_sync_state=_dp_sync_state(False)
    )
    assert torch.all(out == -1)
    with pytest.raises(SentinelError):
        _call_propose(spec, _k0_batch(num_reqs=2), dp_sync_state=_dp_sync_state(True))


class SentinelError(Exception):
    pass


# --- DFlash speculator K=0 skip (mirrors the AutoRegressive tests above) ---


def _bare_dflash(skip: bool) -> "DFlash2Speculator":
    """Only the state propose() touches before the K=0 branch. The
    draft_kv_cache_group_id is intentionally absent: propose() reaching the
    forward path raises on it, proving the skip did (or did not) fire."""
    spec = DFlash2Speculator.__new__(DFlash2Speculator)
    spec.skip_draft_when_k0 = skip
    spec.draft_tokens = torch.zeros(4, 7, dtype=torch.int64)
    spec.num_query_per_req = 8
    spec.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=128))
    spec.pcp_manager = None
    # propose() forces K=0 in context_kv_only mode; the fixture is not.
    spec.context_kv_only = False
    return spec


@pytest.mark.cpu_test
def test_dflash_skip_returns_invalidated_full_width_at_k0():
    spec = _bare_dflash(skip=True)
    out = _call_propose(spec, _k0_batch(num_reqs=2))  # must NOT raise
    assert out.shape == (2, 7)
    assert out.dtype == torch.int64
    assert torch.all(out == -1)


@pytest.mark.cpu_test
def test_dflash_flag_off_runs_forward_at_k0():
    spec = _bare_dflash(skip=False)
    with pytest.raises(AttributeError, match="draft_kv_cache_group_id"):
        _call_propose(spec, _k0_batch(num_reqs=2))


@pytest.mark.cpu_test
def test_dflash_skip_does_not_fire_when_k_unresolved_or_positive():
    spec = _bare_dflash(skip=True)
    with pytest.raises(AttributeError, match="draft_kv_cache_group_id"):
        _call_propose(spec, _k0_batch(num_reqs=2), num_speculative_tokens=None)
    with pytest.raises(AttributeError, match="draft_kv_cache_group_id"):
        _call_propose(spec, _k0_batch(num_reqs=2), num_speculative_tokens=7)


@pytest.mark.cpu_test
def test_dflash_skip_never_fires_in_context_kv_only_mode():
    """propose() forces K=0 in context_kv_only mode; the skip must not
    drop the context-K/V pass that is that mode's only output."""
    spec = _bare_dflash(skip=True)
    spec.context_kv_only = True
    with pytest.raises(AttributeError, match="draft_kv_cache_group_id"):
        _call_propose(spec, _k0_batch(num_reqs=2), num_speculative_tokens=7)


@pytest.mark.cpu_test
def test_dflash_skip_does_not_fire_on_prefill_steps():
    """K=0 + flag on + has_prefill=True: never skip a step that schedules
    prompt tokens, since the drafter must still write its context K/V."""
    spec = _bare_dflash(skip=True)
    with pytest.raises(AttributeError, match="draft_kv_cache_group_id"):
        _call_propose(spec, _k0_batch(num_reqs=2, has_prefill=True))


@pytest.mark.cpu_test
def test_dflash_skip_uses_agreed_dp_prefill_state():
    """Under DP, a peer rank scheduling prompt tokens suppresses the skip
    on decode-only ranks too."""
    spec = _bare_dflash(skip=True)
    out = _call_propose(
        spec, _k0_batch(num_reqs=2), dp_sync_state=_dp_sync_state(False)
    )
    assert torch.all(out == -1)
    with pytest.raises(AttributeError, match="draft_kv_cache_group_id"):
        _call_propose(spec, _k0_batch(num_reqs=2), dp_sync_state=_dp_sync_state(True))


@pytest.mark.cpu_test
def test_support_matrix_validator_level():
    """Every method boundary resolves to accept or a specific rejection
    — none fall through to silently ignoring the option."""
    # accepted (measured)
    _validator_target("mtp")._validate_skip_draft_when_k0(
        warn_without_dynamic_schedule=True
    )  # must not raise
    # measured-unsafe: EAGLE family (one EAGLE3 checkpoint collapsed;
    # eagle excluded conservatively — shared full-attention risk)
    for method in ("eagle", "eagle3"):
        with pytest.raises(ValueError, match="not supported"):
            _validator_target(method)._validate_skip_draft_when_k0()
    # unvalidated: dspark inherits DFlash's propose() and with it the
    # skip, but no checkpoint has been measured across unsynced K=0 steps.
    # (Real multi-module/gemma4 drafts route through method='mtp' + draft
    # architecture — covered by test_resolved_speculator_class_gate below.)
    for method in ("dspark",):
        with pytest.raises(ValueError, match="unvalidated"):
            _validator_target(method)._validate_skip_draft_when_k0()
    # accepted since the DFlash propose() gained the K=0 skip
    _validator_target("dflash")._validate_skip_draft_when_k0(
        warn_without_dynamic_schedule=True
    )  # must not raise
    # any other non-mtp method string (including impossible states)
    # -> rejected as out of scope
    for method in ("gemma4", "multi_module_mtp", "medusa", "ngram"):
        with pytest.raises(ValueError, match="validated only for method"):
            _validator_target(method)._validate_skip_draft_when_k0()


@pytest.mark.cpu_test
def test_early_validation_defers_method_inference_placeholder():
    """method='draft_model' is the placeholder for method=None; the
    early (pre-model-access) validation must NOT reject it — the real
    method is inferred later in __post_init__ and checked at the final
    call. Early rejection would block automatically detected MTP."""
    cfg = _validator_target("draft_model")
    cfg._validate_skip_draft_when_k0(early=True)  # deferred: no raise
    # After successful inference the draft checkpoint selects MTP; swap in
    # the config the resolved architecture would produce.
    cfg.__class__ = _validator_target("mtp").__class__
    cfg.method = "mtp"
    cfg._validate_skip_draft_when_k0(warn_without_dynamic_schedule=True)
    cfg.__class__ = _validator_target("eagle").__class__
    cfg.method = "eagle"  # after inference to an unsafe method: rejects
    with pytest.raises(ValueError, match="not supported"):
        cfg._validate_skip_draft_when_k0()


@pytest.mark.cpu_test
def test_real_construction_unresolved_method_defers_then_rejects():
    """End-to-end construction with the flag on and method left to
    inference (placeholder 'draft_model', non-MTP draft): the early
    call defers, construction proceeds, and the FINAL validation
    rejects with a clear message — no silent ignore, no early block of
    legitimate inference."""
    with pytest.raises(ValueError, match="validated only for method"):
        _spec_config(skip_draft_when_k0=True)


@pytest.mark.cpu_test
def test_cli_json_plumbing_via_engine_args():
    """The real CLI path: --speculative-config JSON -> dict (hyphens
    normalized) -> SpeculativeConfig(**kwargs). The flag must survive
    with the correct type and reach validation."""
    import json

    from vllm.engine.arg_utils import EngineArgs

    ea = EngineArgs(
        model=MODEL,
        speculative_config=json.loads(
            '{"method": "draft_model", "model": "' + MODEL + '", '
            '"num_speculative_tokens": 2, "skip-draft-when-k0": true}'
        ),
    )
    # hyphenated CLI key normalized + flag typed bool + final validation
    with pytest.raises(ValueError, match="validated only for method"):
        ea.create_speculative_config(
            ModelConfig(model=MODEL),
            ParallelConfig(pipeline_parallel_size=1, tensor_parallel_size=1),
        )

    ea_false = EngineArgs(
        model=MODEL,
        speculative_config=json.loads(
            '{"method": "draft_model", "model": "' + MODEL + '", '
            '"num_speculative_tokens": 2, "skip_draft_when_k0": false}'
        ),
    )
    spec = ea_false.create_speculative_config(
        ModelConfig(model=MODEL),
        ParallelConfig(pipeline_parallel_size=1, tensor_parallel_size=1),
    )
    assert spec.skip_draft_when_k0 is False


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "method, speculator_class, accepted",
    [
        ("mtp", "vllm.v1.worker.gpu.spec_decode.mtp.speculator.MTPSpeculator", True),
        # DFlash2 inherits DFlash's propose(); it must be accepted.
        (
            "dflash",
            "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2Speculator",
            True,
        ),
        (
            "mtp",
            "vllm.v1.worker.gpu.spec_decode.gemma4.speculator.Gemma4Speculator",
            False,
        ),
        (
            "mtp",
            (
                "vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator."
                "MultiModuleMTPSpeculator"
            ),
            False,
        ),
    ],
)
def test_resolved_speculator_class_gate(
    method: str, speculator_class: str, accepted: bool
):
    """The validator admits by the speculator the draft ARCHITECTURE
    resolves to, not the method string: gemma4 MTP (unmeasured) and
    multi-module MTP (own propose() override) are rejected even under
    method='mtp'; DFlash2 is accepted through inheritance."""
    config = SpeculativeConfig.__new__(SpeculativeConfig)
    config.method = method
    config.skip_draft_when_k0 = True
    config.prefill_skip_draft_verification = False
    config.prefill_context_kv_only = False
    config.num_speculative_tokens_per_batch_size = DYNAMIC_SCHEDULE

    class _Target(SpeculativeConfig):
        @property
        def speculator_config(self):
            return SimpleNamespace(speculator_class=speculator_class)

    config.__class__ = _Target
    if accepted:
        config._validate_skip_draft_when_k0(warn_without_dynamic_schedule=True)
    else:
        with pytest.raises(ValueError, match="validated only for the standard"):
            config._validate_skip_draft_when_k0()


def _bailing_mtp_draft(**hf_attrs) -> ModelConfig:
    """Target ModelConfig whose (callable) hf_overrides also reach the draft
    config, routing method='mtp' to the requested draft architecture: the
    same resolution init_speculator performs."""
    num_modules = hf_attrs.pop("num_modules", 1)

    def _override(cfg):
        cfg.model_type = "bailing_hybrid_mtp"
        cfg.n_predict = num_modules
        cfg.num_nextn_predict_layers = num_modules
        for key, value in hf_attrs.items():
            setattr(cfg, key, value)
        return cfg

    return ModelConfig(model=MODEL, hf_overrides=_override)


def _mtp_spec_config(target_model_config: ModelConfig) -> SpeculativeConfig:
    return SpeculativeConfig(
        method="mtp",
        model=MODEL,
        num_speculative_tokens=2,
        num_speculative_tokens_per_batch_size=DYNAMIC_SCHEDULE,
        skip_draft_when_k0=True,
        target_model_config=target_model_config,
        target_parallel_config=ParallelConfig(
            pipeline_parallel_size=1, tensor_parallel_size=1
        ),
    )


@pytest.mark.cpu_test
def test_real_resolver_accepts_single_module_mtp():
    """Construction-level accept: method='mtp' resolving to the standard
    single-module MTPSpeculator (the measured configuration)."""
    spec = _mtp_spec_config(_bailing_mtp_draft())
    assert spec.skip_draft_when_k0 is True
    assert type(spec.speculator_config).__name__ == "MTPSpeculatorConfig"


@pytest.mark.cpu_test
def test_real_resolver_routes_multi_module_mtp_to_refusal():
    """End-to-end through the real resolver: method='mtp' with a draft
    declaring two MTP modules at K=2 specializes to
    MultiModuleMTPSpeculatorConfig (own propose() override without the
    skip) and construction rejects. The hf_overrides callable flows to
    the draft config, which is what selects the architecture."""
    with pytest.raises(ValueError, match="MultiModuleMTPSpeculator"):
        _mtp_spec_config(_bailing_mtp_draft(num_modules=2))


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "name, accepted",
    [
        ("Inheriting", True),
        ("Overriding", False),
        ("LeafOfOverriding", False),
    ],
)
def test_custom_mtp_subclass_admitted_only_if_it_inherits_propose(
    monkeypatch, name, accepted
):
    """A custom-registered method based on 'mtp' is admitted only when its
    speculator inherits propose() (and with it the skip): one that overrides
    propose() directly or through an intermediate base is refused rather than
    silently ignoring the option."""

    class _Inheriting(MTPSpeculator):
        pass

    class _Overriding(MTPSpeculator):
        def propose(self, *args, **kwargs):
            raise AssertionError

    class _LeafOfOverriding(_Overriding):
        pass

    module = ModuleType("_k0_subclass_probe")
    module.Inheriting = _Inheriting
    module.Overriding = _Overriding
    module.LeafOfOverriding = _LeafOfOverriding
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class _Config(speculator_config.SpeculatorConfig):
        base_method = "mtp"
        speculator_class = f"{module.__name__}.{name}"

    # Registered for this test only (as in test_custom_speculator.py).
    monkeypatch.setattr(speculator_config, "_CUSTOM_CONFIGS", {})
    method = f"k0_subclass_probe_{name}"
    register_speculative_method(method, _Config)

    def construct():
        return _spec_config(
            method=method,
            skip_draft_when_k0=True,
            num_speculative_tokens_per_batch_size=DYNAMIC_SCHEDULE,
        )

    if not accepted:
        with pytest.raises(ValueError, match="validated only for the standard"):
            construct()
    else:
        assert construct().speculator_config.speculator_class.endswith(name)
