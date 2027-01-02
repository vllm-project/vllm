# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, force_first_config

if HAS_TRITON:
    from vllm.triton_utils import triton

    # Taken before any test installs the first-config patch. Under a global
    # VLLM_TRITON_FORCE_FIRST_CONFIG=1 this is already the patched run.
    _AUTOTUNER_RUN = triton.runtime.autotuner.Autotuner.run


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "autotuned: run the Triton autotuner instead of the first config"
    )


@pytest.fixture(autouse=True)
def require_xpu() -> None:
    if not current_platform.is_xpu():
        pytest.skip("requires XPU")


@pytest.fixture(autouse=True)
def xpu_first_config(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    if not (current_platform.is_xpu() and HAS_TRITON):
        yield
        return
    autotuner = triton.runtime.autotuner.Autotuner
    if request.node.get_closest_marker("autotuned"):
        if autotuner.run is not _AUTOTUNER_RUN or force_first_config.is_installed():
            pytest.skip("needs the autotuner: unset VLLM_TRITON_FORCE_FIRST_CONFIG")
        # Engine processes started by the test read the environment.
        monkeypatch.setenv("VLLM_TRITON_FORCE_FIRST_CONFIG", "0")
        yield
        return
    monkeypatch.setenv("VLLM_TRITON_FORCE_FIRST_CONFIG", "1")
    if not force_first_config.is_installed():
        # Recorded before the install, so the teardown uninstalls the patch.
        monkeypatch.setattr(autotuner, "run", autotuner.run)
        monkeypatch.setattr(force_first_config, "_installed", False)
        force_first_config.install()
    yield


@pytest.fixture
def kernel_env(monkeypatch):
    """`kernel_env(**variables)` sets environment variables that the host
    switches of the Inkling2 XPU kernels read (`VLLM_BATCH_INVARIANT`,
    `VLLM_TRITON_USE_TD`), live: the envs cache is off and the cached
    `use_kernel_autotune` is recomputed, also after the test."""
    from vllm import envs
    from vllm.models.inkling2.xpu.ops.platform import use_kernel_autotune

    # An engine started earlier in the session may have cached envs.
    envs.disable_envs_cache()

    def apply(**variables: str) -> None:
        for name, value in variables.items():
            monkeypatch.setenv(name, value)
        use_kernel_autotune.cache_clear()

    yield apply
    monkeypatch.undo()
    use_kernel_autotune.cache_clear()
