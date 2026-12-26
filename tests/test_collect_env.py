# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.collect_env import get_env_vars


@pytest.mark.parametrize(
    "name", ["AZURE_STORAGE_ACCOUNT_KEY", "AZURE_STORAGE_CONNECTION_STRING"]
)
def test_env_vars_omit_credentials(monkeypatch: pytest.MonkeyPatch, name: str):
    """The bug report template asks users to post this output publicly."""
    monkeypatch.setenv(name, "credential-value")
    monkeypatch.setenv("VLLM_LOGGING_LEVEL", "DEBUG")

    env_vars = get_env_vars()

    assert "credential-value" not in env_vars
    assert "VLLM_LOGGING_LEVEL=DEBUG" in env_vars
