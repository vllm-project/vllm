# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

import vllm.envs as envs
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.platforms import current_platform
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager


@pytest.fixture()
def should_do_global_cleanup_after_test(request) -> bool:
    """Drop the per-test global cleanup on ROCm.

    Most tests here compile a graph, so the heap keeps growing and the full
    `gc.collect()` in the cleanup grows to about two seconds per test late in
    the session. The state the tests need reset is refreshed after each test
    below, and the full cleanup runs once per file.
    """
    if current_platform.is_rocm():
        return False
    return not request.node.get_closest_marker("skip_global_cleanup")


@pytest.fixture(autouse=True)
def _refresh_env_state_after_test():
    yield
    if current_platform.is_rocm():
        from vllm._aiter_ops import rocm_aiter_ops

        # monkeypatch restores os.environ but not these cached values, and the
        # pass selection reads them.
        envs.disable_envs_cache()
        rocm_aiter_ops.refresh_env_variables()


@pytest.fixture(scope="module", autouse=True)
def _cleanup_after_module():
    yield
    if current_platform.is_rocm():
        cleanup_dist_env_and_memory()


@pytest.fixture(autouse=True)
def _workspace_manager_for_compile_passes(cleanup_fixture):
    if not current_platform.is_rocm():
        yield
        return

    # Release workspace tensors before cleanup_fixture flushes the allocator.
    reset_workspace_manager()
    if torch.accelerator.is_available():
        init_workspace_manager(torch.device(0))
    yield
    reset_workspace_manager()


@pytest.fixture(scope="module")
def rocm_aiter_fusion():
    """The ROCm AITER fusion pass module, skipped where AITER cannot run.

    Its patterns name AITER custom ops, which are registered only where AITER is
    usable, so the module is imported lazily.
    """
    from vllm._aiter_ops import is_aiter_found_and_supported

    if not is_aiter_found_and_supported():
        pytest.skip("ROCm with AITER only")
    from vllm.compilation.passes.fusion import rocm_aiter_fusion as fusion_module

    return fusion_module
