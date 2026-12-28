# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.v1.core.test_prefix_caching import mamba_prompt_hits
from vllm.models.nemotron_shortcut.nvidia.gdp import GDPStateManager
from vllm.v1.request import RequestStatus


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("status", "steps", "length", "expected"),
    [
        (RequestStatus.FINISHED_STOPPED, 4, 751, (704, 512)),
        (RequestStatus.FINISHED_ABORTED, 4, 751, (0, 0)),
        (RequestStatus.RUNNING, 15, 751, (0, 0)),
        (RequestStatus.RUNNING, 16, 751, (704, 512)),
        (RequestStatus.FINISHED_STOPPED, 4, 1265, (1024, 1024)),
        (RequestStatus.RUNNING, 16, 1265, (1024, 1024)),
    ],
)
def test_gdp_prompt_reuse_under_pressure(status, steps, length, expected):
    assert mamba_prompt_hits(GDPStateManager, status, steps, length) == expected
