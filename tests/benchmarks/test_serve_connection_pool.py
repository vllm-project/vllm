# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The benchmark client drops an idle pooled connection before the server does."""

import pytest

from vllm import envs
from vllm.benchmarks import serve

pytestmark = pytest.mark.skip_global_cleanup


def test_client_keepalive_is_below_the_servers(monkeypatch):
    monkeypatch.delenv("VLLM_HTTP_TIMEOUT_KEEP_ALIVE", raising=False)
    server_keepalive = envs.VLLM_HTTP_TIMEOUT_KEEP_ALIVE

    # Below, with room for a close that is still on its way.
    assert server_keepalive >= serve.KEEPALIVE_TIMEOUT * 2
