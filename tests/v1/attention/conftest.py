# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import os
import tempfile
from types import SimpleNamespace

import pytest

import vllm.envs as envs
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
    parallel_state,
)
from vllm.platforms import current_platform

_FAILED = pytest.StashKey[bool]()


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

    Its full `gc.collect()` is nearly all of the teardown time and costs about
    ten times more than the small attention tests themselves. The cached env
    state the tests read is refreshed after each test below, and the full
    cleanup runs once per file and after a failed test.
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


@pytest.fixture
def dist_init(should_do_global_cleanup_after_test: bool):
    """The root `dist_init`, without its full cleanup when the per-test one is
    off: that `gc.collect()` was over half the time of the MLA files. Tearing
    the groups down is enough for the next test to initialize them again."""
    from tests.utils import ensure_current_vllm_config

    # Close the fd returned by mkstemp; FileStore opens the path itself.
    fd, temp_file = tempfile.mkstemp()
    os.close(fd)
    try:
        with ensure_current_vllm_config():
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{temp_file}",
                local_rank=0,
                backend=current_platform.dist_backend,
            )
            initialize_model_parallel(1, 1)
            yield
        if should_do_global_cleanup_after_test:
            cleanup_dist_env_and_memory()
        else:
            destroy_model_parallel()
            destroy_distributed_environment()
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temp_file)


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


@pytest.fixture
def single_rank_tp(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provide TP rank metadata without initializing distributed."""
    monkeypatch.setattr(
        parallel_state,
        "_TP",
        SimpleNamespace(rank_in_group=0, world_size=1),
    )
