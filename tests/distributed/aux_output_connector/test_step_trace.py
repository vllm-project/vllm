# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import numpy as np
import pytest

from vllm.distributed.aux_output_connector.step_trace import RoutedExpertsStepTrace

pytestmark = pytest.mark.cpu_test


def test_step_trace_preserves_rejected_rows_and_stops_at_limit(tmp_path):
    trace = RoutedExpertsStepTrace(str(tmp_path), dp_rank=2, max_bytes=256)
    rows = np.arange(8, dtype=np.uint16).reshape(4, 1, 2)

    for _ in range(2):
        trace.append(
            rows,
            request_ids=["a", "b"],
            token_starts=np.array([10, 20]),
            query_start_loc=np.array([0, 3, 4]),
            num_rejected=np.array([2, 0]),
        )
    trace.close()

    (directory,) = tmp_path.glob("dp2-*")
    (entry,) = (directory / "steps.jsonl").read_text().splitlines()
    metadata = json.loads(entry)
    assert metadata["request_ids"] == ["a", "b"]
    assert metadata["token_starts"] == [10, 20]
    assert metadata["query_start_loc"] == [0, 3, 4]
    assert metadata["num_rejected"] == [2, 0]
    assert metadata["row_offset"] == 0
    assert metadata["shape"] == list(rows.shape)
    assert metadata["dtype"] == rows.dtype.str
    captured = np.fromfile(directory / "experts.bin", dtype=metadata["dtype"])
    np.testing.assert_array_equal(captured.reshape(metadata["shape"]), rows)
