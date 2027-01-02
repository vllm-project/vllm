# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.distributed import cleanup_dist_env_and_memory, parallel_state
from vllm.v1.worker.workspace import reset_workspace_manager

NEEDS_CLEAN_ENTRY = frozenset(
    {
        # Fail unless they start from a clean distributed and memory state,
        # which they used to get only as a side effect of the preceding test
        # cleaning up after itself.
        "test_moe_layer.py",
        "test_modular_oai_triton_moe.py",
        "test_ocp_mx_moe.py",
        "test_zero_expert_moe.py",
        # Execute no test on ROCm, where this was measured, so nothing is known
        # about how they behave without the per-test cleanup. Cleaned on entry
        # as a precaution; drop once they have been seen green without it.
        "test_batched_deepgemm.py",
        "test_deepep_deepgemm_moe.py",
        "test_deepep_moe.py",
        "test_deepep_v2_moe.py",
        "test_deepgemm.py",
        "test_grouped_topk.py",
        "test_mxfp4_moe.py",
        "test_silu_mul_per_token_group_quant_fp8_colmajor.py",
        "test_situ_mul_fp8_quant.py",
    }
)


def pytest_addoption(parser):
    parser.addoption(
        "--subtests", action="store", type=str, default=None, help="subtest ids"
    )


@pytest.fixture
def aiter_moe_env(monkeypatch):
    """Enable AITER MoE kernels.

    rocm_aiter_ops caches the env on the class, so it has to be re-derived
    after the change and once more after monkeypatch rolls it back.
    """
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.delenv("VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4", raising=False)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "0")
    rocm_aiter_ops.refresh_env_variables()
    yield
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


@pytest.fixture
def subtests(request):
    return request.config.getoption("--subtests")


@pytest.fixture()
def should_do_global_cleanup_after_test() -> bool:
    """Drop the per-test global cleanup for this directory.

    A full `gc.collect()` plus an emptied caching allocator after each of the
    ~1450 small kernel tests per shard costs more than the tests themselves.
    The tests that depend on isolation get a clean state on entry instead, in
    the hook below.
    """
    return False


_last_path = None
# Whether the last test skipped from its body, leaving the state as it found it.
_skipped_itself = False


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport():
    global _skipped_itself
    report = yield
    if report.when == "call":
        # An xfailed test also reports as skipped, but its body ran.
        _skipped_itself = report.skipped and not hasattr(report, "wasxfail")
    elif not report.passed:
        # Fixtures may have changed state before a skip or failure outside the body.
        _skipped_itself = False
    return report


def pytest_runtest_setup(item):
    # Not tryfirst: the skipping plugin evaluates skip marks in a tryfirst
    # hook, so tests about to be skipped never reach this, while fixture setup
    # still runs afterwards.
    global _last_path
    # Runtime sharding reorders files between builds, so every file also
    # starts clean: no file inherits the GPU memory another file left cached.
    new_file = item.path != _last_path
    _last_path = item.path
    if (
        new_file
        or (item.path.name in NEEDS_CLEAN_ENTRY and not _skipped_itself)
        or "dist_init" in item.fixturenames
        # A single-rank-group test brings its own groups, so only a real mesh a
        # previous test left initialized is worth the `gc.collect()` in
        # `cleanup_dist_env_and_memory`.
        or (
            getattr(item.obj, "_uses_single_rank_groups", False)
            and parallel_state.model_parallel_is_initialized()
        )
    ):
        reset_workspace_manager()
        cleanup_dist_env_and_memory()
