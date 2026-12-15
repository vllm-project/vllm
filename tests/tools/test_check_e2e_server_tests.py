# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the pre-commit check that keeps API server tests under
`tests/entrypoints/e2e/`.

The hook passes silently on a healthy tree, so CI would not notice a rule that
stopped firing. Each case below asserts the check reports (or ignores) one
pattern.
"""

import pytest

from tools.pre_commit.check_e2e_server_tests import check_file, check_source


@pytest.mark.parametrize(
    "source",
    [
        "from tests.utils import RemoteOpenAIServer\n",
        "from tests.utils import RemoteOpenAIServer as Server\n",
        "from tests.utils import RemoteLaunchRenderServer\n",
        "from ...utils import RemoteOpenAIServerCustom\n",
        "import tests.utils\nserver = tests.utils.RemoteVLLMServer(args)\n",
        # One report per launcher, however often it is used.
        (
            "from tests.utils import RemoteOpenAIServer\n"
            "with RemoteOpenAIServer(m, a) as s:\n    pass\n"
        ),
    ],
)
def test_launcher_reference_is_reported(source):
    assert len(check_source(source)) == 1


@pytest.mark.parametrize(
    "source",
    [
        "from tests.utils import VLLM_PATH\n",
        # Docstrings, strings and comments are not code.
        '"""Starts a RemoteOpenAIServer."""\n',
        "# with RemoteOpenAIServer(...) as server:\n",
    ],
)
def test_other_code_is_ignored(source):
    assert check_source(source) == []


def test_allowlisted_file_is_ignored():
    assert (
        check_file("tests/entrypoints/unit_tests/misc/test_remote_vllm_server.py") == []
    )
