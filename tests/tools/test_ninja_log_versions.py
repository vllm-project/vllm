# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from io import StringIO

import pytest

from tools.report_build_time_ninja import ReadTargets


@pytest.mark.parametrize("version", [5, 6, 7])
def test_read_ninja_log_versions(version):
    log = StringIO(f"# ninja log v{version}\n0\t66\t123\tresult.o\tabcd\n")
    (target,) = ReadTargets(log, False)
    assert target.targets == ["result.o"]
    assert target.Duration() == 0.066
