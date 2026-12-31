# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

import vllm.envs as envs
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.platforms import current_platform

_FAILED = pytest.StashKey[bool]()


def pytest_itemcollected(item):
    # Tests next to the served `/v1/embeddings` mark their own gaps.
    if item.path.parent.name not in ("basic", "embed"):
        item.add_marker(
            pytest.mark.skip_rust_frontend("serves no pooling route but /v1/embeddings")
        )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item):
    report = yield
    # An xfailed test also stopped partway through its body.
    if report.failed or hasattr(report, "wasxfail"):
        item.stash[_FAILED] = True
    return report


@pytest.fixture()
def should_do_global_cleanup_after_test(request) -> bool:
    """Drop the per-test global cleanup on ROCm.

    These tests drive a server in another process, so the full `gc.collect()`
    after each of them has nothing of theirs to release and is most of the
    time of the small ones. The cached env state is refreshed after each test
    below, and the full cleanup runs once per file and after a failed test.
    """
    if current_platform.is_rocm():
        return False
    return not request.node.get_closest_marker("skip_global_cleanup")


@pytest.fixture(autouse=True)
def cleanup_fixture(request, should_do_global_cleanup_after_test: bool):
    """Still clean up after a failed test, so whatever it left behind does not
    fail the tests after it in the same file."""
    yield
    if should_do_global_cleanup_after_test or request.node.stash.get(_FAILED, False):
        cleanup_dist_env_and_memory()


@pytest.fixture(autouse=True)
def _refresh_env_state_after_test():
    yield
    if current_platform.is_rocm():
        from vllm._aiter_ops import rocm_aiter_ops

        # monkeypatch restores os.environ but not these cached values.
        envs.disable_envs_cache()
        rocm_aiter_ops.refresh_env_variables()


@pytest.fixture(scope="module", autouse=True)
def _cleanup_after_module():
    yield
    if current_platform.is_rocm():
        cleanup_dist_env_and_memory()
