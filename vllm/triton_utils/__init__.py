# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
from typing import TYPE_CHECKING

from packaging.version import Version

import vllm.envs as envs
from vllm.triton_utils.importing import (
    HAS_TRITON,
    TritonLanguagePlaceholder,
    TritonPlaceholder,
)

if TYPE_CHECKING or HAS_TRITON:
    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as tldevice
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.language.core import _aggregate as aggregate  # noqa: E501
else:
    triton = TritonPlaceholder()
    tl = TritonLanguagePlaceholder()
    tldevice = TritonLanguagePlaceholder()
    gluon = TritonLanguagePlaceholder()
    gl = TritonLanguagePlaceholder()
    aggregate = TritonLanguagePlaceholder()

from vllm.triton_utils.tensor_descriptor import (
    tensor_descriptor_compatible,
    use_tensor_descriptor,
)

# Replace Autotuner.run so it always picks the first valid configuration, to
# eliminate autotune variability. Installed here rather than in
# vllm.env_override because importing this package resolves current_platform,
# which must not happen during `import vllm`.
if envs.VLLM_TRITON_FORCE_FIRST_CONFIG:
    from vllm.triton_utils.force_first_config import (
        install as _install_force_first_config,
    )

    _install_force_first_config()


@functools.cache
def triton_version_at_least(version: str) -> bool:
    """Whether Triton is at least `version`, counting its pre-releases."""
    return Version(Version(triton.__version__).base_version) >= Version(version)


LOG2E = 1.4426950408889634
LOGE2 = 0.6931471805599453

__all__ = [
    "HAS_TRITON",
    "triton",
    "tl",
    "tldevice",
    "LOG2E",
    "LOGE2",
    "gluon",
    "gl",
    "aggregate",
    "tensor_descriptor_compatible",
    "use_tensor_descriptor",
    "triton_version_at_least",
]
