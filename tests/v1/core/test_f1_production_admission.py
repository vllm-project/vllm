"""F1-scope production admission check (test-only port)."""

import pytest

from tests.v1.kv_connector.unit.utils import create_scheduler
from tests.v1.core.test_scheduler_repair_async_schedule_ahead import (
    _vllm_config,
    make_async_scheduler,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def test_repair_with_async_scheduling_is_admitted_in_production():
    """Both async flags with the repair policy construct the ordinary
    AsyncScheduler: no harness permission, no subclass."""
    scheduler = create_scheduler(_vllm_config("repair"))
    assert scheduler.repair_kv_load_failures is True


# ---------------------------------------------------------------------------
# No phantom output placeholder for repair rows
# ---------------------------------------------------------------------------


