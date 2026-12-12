# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.utils.import_utils import has_nixl_ep

pytestmark = pytest.mark.cpu_test


@pytest.mark.skipif(
    has_nixl_ep(), reason="nixl_ep is installed; the guard cannot trigger"
)
def test_nixl_ep_manager_requires_nixl_ep_package():
    """Selecting the nixl_ep backend without the nixl_ep package must fail
    with a clear error when the all2all manager is constructed, instead of
    a NameError during model construction. The guard fires before the cpu
    group is used, so a placeholder group is enough to reach it."""
    from vllm.distributed.device_communicators.all2all import (
        NixlEPAll2AllManager,
    )

    with pytest.raises(AssertionError, match="NIXL EP kernels not found"):
        NixlEPAll2AllManager(object())
