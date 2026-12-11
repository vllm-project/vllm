# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest


def pytest_itemcollected(item):
    item.add_marker(pytest.mark.skip_rust_frontend("serves no pooling routes"))
