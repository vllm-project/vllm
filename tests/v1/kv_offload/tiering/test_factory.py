# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SecondaryTierFactory.

These tests verify:
1. Pre-registration integrity — registered tier module paths can import
   and yield correct SecondaryTierManager subclasses (CI sentinel).
2. Multi-tier creation via factory with correct tier_type propagation.
3. Error paths — missing tier_type, unknown tier_type, duplicate registration.
"""

import threading
from importlib.util import find_spec
from unittest.mock import MagicMock

import pytest

from tests.v1.kv_offload.conftest import make_offloading_config
from vllm.v1.kv_offload.base import OffloadingKVEventsConfig
from vllm.v1.kv_offload.tiering.backpressure import EMABackpressureDetector
from vllm.v1.kv_offload.tiering.base import ParentContext, SecondaryTierManager
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.metrics.cache_hit_source import CacheHitSource

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def restore_registry():
    """Save and restore SecondaryTierFactory._registry between tests."""
    original = dict(SecondaryTierFactory._registry)
    yield
    SecondaryTierFactory._registry = original


def _make_mock_args():
    """Build common mock args for create_secondary_tier."""
    # A spec-mock cannot stand in for ParentContext: its fields are instance
    # attributes, which spec introspection does not see.
    parent_ctx = ParentContext(threading.Lock(), memoryview(bytearray(16)))
    return parent_ctx, MagicMock()  # parent_ctx, offloading_spec


# ---------------------------------------------------------------------------
# Pre-registration integrity (CI sentinel)
# ---------------------------------------------------------------------------


def test_pre_registered_tiers_can_be_imported():
    """CI sentinel: registered tiers import and yield SecondaryTierManager."""
    # Derived from each tier's ``medium``; P2P has none and sets its own.
    expected_sources = {
        "example": CacheHitSource.HOST,
        "fs": CacheHitSource.DISK,
        "obj": CacheHitSource.DISK,
        "p2p": CacheHitSource.P2P,
    }
    for tier_type in SecondaryTierFactory._registry:
        # KVCR is an optional external dependency and may not be installed.
        if tier_type == "kvcr" and find_spec("kvcr") is None:
            continue
        cls = SecondaryTierFactory._registry[tier_type]()
        assert issubclass(cls, SecondaryTierManager)
        assert cls.cache_hit_source == expected_sources.get(
            tier_type, CacheHitSource.EXTERNAL_UNSPECIFIED
        )


def test_example_tier_registered():
    """Example tier is registered."""
    cls = SecondaryTierFactory._registry["example"]()
    assert cls is ExampleSecondaryTierManager


# ---------------------------------------------------------------------------
# Normal path — create_secondary_tier
# ---------------------------------------------------------------------------


def test_create_tier_from_registry():
    """Registered tier_type creates instance with correct tier_type."""
    parent_ctx, offloading_spec = _make_mock_args()
    tier_config = {"type": "example"}

    tier = SecondaryTierFactory.create_secondary_tier(
        tier_config, parent_ctx, offloading_spec
    )

    assert isinstance(tier, SecondaryTierManager)
    assert tier.tier_type == "example"


def test_create_multiple_tiers():
    """Multiple tier configs can be created with correct tier_types."""
    parent_ctx, offloading_spec = _make_mock_args()
    configs = [
        {"type": "example", "custom_param": 1},
        {"type": "example", "custom_param": 2},
    ]

    tiers = [
        SecondaryTierFactory.create_secondary_tier(
            cfg.copy(), parent_ctx, offloading_spec
        )
        for cfg in configs
    ]

    assert len(tiers) == 2
    assert all(tier.tier_type == "example" for tier in tiers)
    assert all(isinstance(tier, ExampleSecondaryTierManager) for tier in tiers)


@pytest.mark.parametrize("tier_type", ["custom_tier", "cpu", "nvme"])
def test_register_new_tier_type(tier_type):
    """Verify that new tier types can be registered and created.

    This is how external projects add custom secondary tiers
    (e.g., llm-d FS backend was upstreamed as "fs" tier via this mechanism).
    """
    # Register a new tier type (reuse example manager for simplicity)
    SecondaryTierFactory.register_tier(
        tier_type,
        "vllm.v1.kv_offload.tiering.example.manager",
        "ExampleSecondaryTierManager",
    )

    parent_ctx, offloading_spec = _make_mock_args()
    tier = SecondaryTierFactory.create_secondary_tier(
        {"type": tier_type, "custom_param": 99},
        parent_ctx,
        offloading_spec,
    )

    assert tier.tier_type == tier_type
    assert isinstance(tier, ExampleSecondaryTierManager)
    # Attribution follows the tier's medium, never its registration name.
    assert tier.cache_hit_source is CacheHitSource.HOST


class _BaseOnlyTier(ExampleSecondaryTierManager):
    """Base-only double: `__init__` runs the base class and skips the Example tier."""

    def __init__(self, **kwargs):
        SecondaryTierManager.__init__(self, **kwargs)


@pytest.mark.parametrize("global_flag, events", [(False, None), (True, [])])
def test_events_require_global_kv_events_flag(global_flag, events):
    """Tier-level opt-in alone is not enough; the global flag gates events."""
    parent_ctx, offloading_spec = _make_mock_args()
    offloading_spec.kv_events_config = OffloadingKVEventsConfig(
        enable_kv_cache_events=global_flag, self_describing_kv_events=False
    )
    SecondaryTierFactory._registry["base_only"] = lambda: _BaseOnlyTier

    tier = SecondaryTierFactory.create_secondary_tier(
        {"type": "base_only", "enable_kv_events": True}, parent_ctx, offloading_spec
    )

    assert tier.events == events


def test_enable_kv_events_rejects_a_string():
    parent_ctx, offloading_spec = _make_mock_args()
    SecondaryTierFactory._registry["base_only"] = lambda: _BaseOnlyTier

    with pytest.raises(ValueError, match="enable_kv_events must be a boolean"):
        SecondaryTierFactory.create_secondary_tier(
            {"type": "base_only", "enable_kv_events": "false"},
            parent_ctx,
            offloading_spec,
        )


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_missing_tier_type_raises():
    """tier_config without 'type' → ValueError."""
    parent_ctx, offloading_spec = _make_mock_args()
    tier_config: dict[str, str] = {}

    with pytest.raises(ValueError, match="must include 'type'"):
        SecondaryTierFactory.create_secondary_tier(
            tier_config, parent_ctx, offloading_spec
        )


@pytest.mark.parametrize("locality", ["local", ""])
def test_invalid_locality_raises(locality):
    """A locality that is not LOCAL or REMOTE → ValueError."""
    parent_ctx, offloading_spec = _make_mock_args()
    tier_config = {"type": "example", "locality": locality}

    with pytest.raises(ValueError, match="Locality"):
        SecondaryTierFactory.create_secondary_tier(
            tier_config, parent_ctx, offloading_spec
        )


def test_unknown_tier_type_raises():
    """Unrecognized tier_type without module_path → ValueError."""
    parent_ctx, offloading_spec = _make_mock_args()
    tier_config = {"type": "nonexistent_tier"}

    with pytest.raises(
        ValueError,
        match=r"Unknown secondary tier type.*also set 'module_path'",
    ):
        SecondaryTierFactory.create_secondary_tier(
            tier_config, parent_ctx, offloading_spec
        )


def test_duplicate_registration_raises():
    """register_tier with existing type → ValueError."""
    with pytest.raises(ValueError, match="is already registered"):
        SecondaryTierFactory.register_tier("example", "some.module", "SomeClass")


# ---------------------------------------------------------------------------
# Out-of-tree dynamic loading via module_path
# ---------------------------------------------------------------------------


def test_create_tier_from_module_path():
    """Full end-to-end: create_secondary_tier with module_path."""
    assert "ExampleSecondaryTierManager" not in SecondaryTierFactory._registry

    parent_ctx, offloading_spec = _make_mock_args()
    tier_config = {
        "type": "ExampleSecondaryTierManager",
        "module_path": "vllm.v1.kv_offload.tiering.example.manager",
        "custom_param": 42,
    }

    tier = SecondaryTierFactory.create_secondary_tier(
        tier_config, parent_ctx, offloading_spec
    )

    assert isinstance(tier, ExampleSecondaryTierManager)
    assert tier.tier_type == "ExampleSecondaryTierManager"


class _CustomFSTier(FileSystemTierManager):
    """A filesystem plugin loaded by class name."""


def test_custom_fs_tier_uses_fs_backpressure_defaults(tmp_path):
    """A filesystem subclass inherits the failure threshold but keeps its name."""
    tier = SecondaryTierFactory.create_secondary_tier(
        {
            "type": "_CustomFSTier",
            "module_path": __name__,
            "root_dir": str(tmp_path),
            "n_read_threads": 1,
            "n_write_threads": 1,
            "backpressure": {"backpressure_cls": "EMABackpressureDetector"},
        },
        ParentContext(threading.Lock(), memoryview(bytearray(16))),
        TieringOffloadingSpec(make_offloading_config()),
    )
    try:
        assert isinstance(tier, _CustomFSTier)
        assert tier.tier_type == "_CustomFSTier"
        detector = tier.bp_detector
        assert detector is not None
        for _ in range(EMABackpressureDetector.DEFAULT_FAILURE_THRESHOLD):
            assert not detector.is_under_pressure()
            detector.on_store_failed()
        assert detector.is_under_pressure()
    finally:
        tier.shutdown()


def test_module_path_invalid_module_raises():
    """Non-existent module_path → ModuleNotFoundError."""
    parent_ctx, offloading_spec = _make_mock_args()
    tier_config = {
        "type": "SomeTier",
        "module_path": "nonexistent.module.path",
    }

    with pytest.raises(ModuleNotFoundError):
        SecondaryTierFactory.create_secondary_tier(
            tier_config, parent_ctx, offloading_spec
        )


def test_module_path_not_subclass_raises():
    """module_path resolving to a non-SecondaryTierManager → AssertionError."""
    tier_config = {
        "type": "MagicMock",
        "module_path": "unittest.mock",
    }

    with pytest.raises(AssertionError):
        SecondaryTierFactory.get_tier_class(tier_config)
