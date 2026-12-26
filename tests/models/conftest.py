# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import os
import tempfile
from pathlib import Path

import pytest

import vllm.envs as envs
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.platforms import current_platform

_FAILED = pytest.StashKey[bool]()
_MODELS_DIR = Path(__file__).parent
# Small unit test files that start no engine outside the runner fixtures below.
_PER_FILE_CLEANUP = frozenset(
    {
        "ergo/test_amd_kernels_routes.py",
        "hy_v4/test_dfly_config.py",
        "hy_v4/test_flash_decode_bench_config.py",
        "hy_v4/test_flash_dp_config.py",
        "hy_v4/test_hy_v4_mrope.py",
        "hy_v4/test_rocm_aiter_mla_sparse.py",
        "hy_v4/test_triton_ihc.py",
        "hy_v4_flash/test_rocm_modules.py",
        "hy_v4_flash/test_rocm_sparse_indices.py",
        "muse_glimmer/test_decoder.py",
        "test_deepseek_dspark_packed_mapping.py",
        "test_deepseek_v41_amd_replay_forward.py",
        "test_deepseek_v41_pcp.py",
        "test_deepseek_v41_replay_batch.py",
        "test_deepseek_v41_replay_start.py",
        "test_deepseek_v4_dspark_rocm.py",
        "test_deepseek_v4_rocm_compressor_gemm_fusion.py",
        "test_deepseek_v4_rocm_wo_a.py",
        "test_deepseek_v4_vl.py",
        "test_deepseek_v4_vl_rocm.py",
        "test_dspark_mla.py",
        "test_dsv41_mono_decode.py",
        "test_dsv4_mono_decode.py",
        "test_muse_spark_fp32_rope.py",
        "test_muse_spark_logits_local.py",
        "test_muse_spark_nvidia_shared_rope.py",
        "test_muse_spark_rocm_fused_markov_sampling.py",
        "test_muse_spark_rocm_loading.py",
        "test_muse_spark_rocm_shared_rope.py",
        "test_registry.py",
    }
)
_ENGINE_FIXTURES = frozenset({"hf_runner", "vllm_runner"})


def _cleans_up_per_file(path: Path) -> bool:
    return (
        current_platform.is_rocm()
        and path.relative_to(_MODELS_DIR).as_posix() in _PER_FILE_CLEANUP
    )


def _skips_global_cleanup(item: pytest.Item) -> bool:
    return _cleans_up_per_file(item.path) and _ENGINE_FIXTURES.isdisjoint(
        item.fixturenames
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
    """Drop the per-test global cleanup on ROCm for the files above, except
    in tests that start an engine through a runner fixture.

    Its full `gc.collect()` walks every object of the models the session has
    imported, which costs far more than these small tests. The cached env
    state the tests read is refreshed after each test below, and the full
    cleanup runs once per file and after a failed test.
    """
    if _skips_global_cleanup(request.node):
        return False
    return not request.node.get_closest_marker("skip_global_cleanup")


@pytest.fixture(autouse=True)
def cleanup_fixture(request, should_do_global_cleanup_after_test: bool):
    """Still clean up after a failed test, so whatever it left behind does not
    fail the tests after it in the same file."""
    yield
    if should_do_global_cleanup_after_test or (
        _skips_global_cleanup(request.node) and request.node.stash.get(_FAILED, False)
    ):
        cleanup_dist_env_and_memory()


@pytest.fixture
def dist_init(request):
    """The root `dist_init`, without its full cleanup when the per-test one is
    off. Tearing the groups down is enough for the next test to initialize
    them again."""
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
        if _skips_global_cleanup(request.node):
            destroy_model_parallel()
            destroy_distributed_environment()
        else:
            cleanup_dist_env_and_memory()
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temp_file)


@pytest.fixture(autouse=True)
def _refresh_env_state_after_test(request):
    yield
    if _skips_global_cleanup(request.node):
        from vllm._aiter_ops import rocm_aiter_ops

        # monkeypatch restores os.environ but not these cached values.
        envs.disable_envs_cache()
        rocm_aiter_ops.refresh_env_variables()


@pytest.fixture(scope="module", autouse=True)
def _cleanup_after_module(request):
    yield
    if _cleans_up_per_file(request.path):
        cleanup_dist_env_and_memory()
