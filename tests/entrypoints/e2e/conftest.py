# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""API server tests, run against both the Python and the Rust frontend.

The servers these tests launch use the Python frontend unless the CI step (or
the caller) sets `VLLM_USE_RUST_FRONTEND=1`. Mark a test, module, or parameter
the Rust frontend does not support with
`@pytest.mark.skip_rust_frontend("<reason>")`.
"""

import os

import pytest

os.environ.setdefault("VLLM_USE_RUST_FRONTEND", "0")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "skip_rust_frontend(reason): skip when VLLM_USE_RUST_FRONTEND=1",
    )


def pytest_runtest_setup(item):
    marker = item.get_closest_marker("skip_rust_frontend")
    if (
        marker is not None
        and os.environ["VLLM_USE_RUST_FRONTEND"] == "1"
        and not marker.args[0].startswith("not triaged yet")
    ):
        pytest.skip(f"Rust frontend: {marker.args[0]}")
