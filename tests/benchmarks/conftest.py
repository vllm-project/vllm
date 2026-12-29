# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest


@pytest.fixture()
def should_do_global_cleanup_after_test(request) -> bool:
    """Only test_forward_cli.py uses the GPU in the pytest process."""
    return request.node.path.name == "test_forward_cli.py"
