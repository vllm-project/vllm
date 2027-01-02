# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from benchmarks.kernels import benchmark_host_buffer_kv_copy as bench


@pytest.mark.parametrize(
    "length,count",
    [(n, g) for n in range(1, 7) for g in range(1, n + 1)]
    + [(60, 1), (60, 2), (60, 3), (60, 6), (61, 6), (10, 3)],
)
def test_group_sweep_preserves_request(length, count):
    ids = list(range(3 * length, 0, -3))
    groups = bench._split_into_groups(ids, count)
    sizes = [len(group) for group in groups]
    assert len(groups) == count
    assert min(sizes) > 0
    assert max(sizes) - min(sizes) <= 1
    assert [block for group in groups for block in group] == ids


def test_short_request_with_explicit_groups():
    args = bench._parse_args(["--blocks-per-request", "2", "--groups", "1", "2"])
    assert args.groups == [1, 2]


@pytest.mark.parametrize(
    "argv, flag",
    [
        (["--num-blocks", "0"], "--num-blocks"),
        (["--blocks-per-request", "0"], "--blocks-per-request"),
        (["--blocks-per-request", "-1"], "--blocks-per-request"),
        (["--num-blocks", "59"], "--blocks-per-request"),
        (["--groups", "0"], "--groups"),
        (["--groups", "-1"], "--groups"),
        (["--blocks-per-request", "2"], "--groups"),
        (["--blocks-per-request", "2", "--groups", "1", "3"], "--groups"),
    ],
)
def test_reject_invalid_sweep_before_allocation(argv, flag, capsys):
    with pytest.raises(SystemExit) as exc:
        bench._parse_args(argv)
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err.splitlines()[-1]
