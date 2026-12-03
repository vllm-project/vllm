"""F1 scheduler-groundwork check: the async+repair config is NOT enabled in production."""

import pytest

from tests.v1.core.test_scheduler_repair_async_schedule_ahead import (
    _vllm_config,
    make_async_scheduler,
)
from tests.v1.kv_connector.unit.utils import create_scheduler

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def test_async_repair_requires_the_harness_permission():
    """Production refuses the combination; only a harness subclass opts in."""
    with pytest.raises(RuntimeError, match="async scheduling"):
        create_scheduler(_vllm_config("repair"))
    scheduler = make_async_scheduler(policy="repair")
    assert scheduler.repair_kv_load_failures is True
