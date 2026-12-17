# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

import pytest

from tests.v1.kv_connector.unit.offloading_connector.test_config import (
    _make_mamba_hybrid_kv_cache_config,
    _make_vllm_config,
)
from tests.v1.kv_connector.unit.offloading_connector.utils import MockOffloadingSpec
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.events import (
    OffloadingEventsTracker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    SchedulerOffloadConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers import (
    OnComputeStoreHandler,
    OnHandoffStoreHandler,
    StoreTriggerHandler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.factory import (  # noqa: E501
    StoreHandlerFactory,
)
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_offload.base import StoreTrigger


def _create_handlers(
    kv_cache_config: KVCacheConfig,
    extra_config: dict[str, Any] | None = None,
    vllm_config=None,
    manager_store_triggers: tuple[StoreTrigger, ...] | None = None,
) -> dict[StoreTrigger, StoreTriggerHandler]:
    vllm_config = vllm_config or _make_vllm_config(extra_config=extra_config)
    spec = MockOffloadingSpec(build_offloading_config(vllm_config, kv_cache_config))
    config = SchedulerOffloadConfig.from_spec(spec, vllm_config, kv_cache_config)
    events_tracker = OffloadingEventsTracker(
        spec.kv_events_config,
        {
            group.group_idx: group.kv_event_group_spec
            for group in config.kv_group_configs
        },
    )
    return StoreHandlerFactory.create_handlers(
        config,
        (
            spec.store_triggers
            if manager_store_triggers is None
            else manager_store_triggers
        ),
        events_tracker,
    )


def test_the_layout_handler_is_added_first():
    """ON_HANDOFF runs before the handlers of the manager, when the layout
    hands off state blocks."""
    handlers = _create_handlers(_make_mamba_hybrid_kv_cache_config())

    assert list(handlers) == [StoreTrigger.ON_HANDOFF, StoreTrigger.ON_COMPUTE]
    assert isinstance(handlers[StoreTrigger.ON_HANDOFF], OnHandoffStoreHandler)
    assert isinstance(handlers[StoreTrigger.ON_COMPUTE], OnComputeStoreHandler)


def test_a_trigger_of_the_layout_and_of_the_manager_raises():
    """test_unsupported_store_triggers_raise covers an empty set, a repeated
    manager trigger, and a trigger that the config cannot name. A manager can
    still ask for on_handoff, and the layout already added it."""
    with pytest.raises(ValueError, match="unique and not empty"):
        _create_handlers(
            _make_mamba_hybrid_kv_cache_config(),
            manager_store_triggers=(StoreTrigger.ON_HANDOFF,),
        )
