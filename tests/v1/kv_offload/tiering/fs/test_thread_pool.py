# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.kv_offload.tiering.fs.thread_pool import JobState


@pytest.mark.parametrize(
    ("task_times", "transfer_time", "finished_at"),
    [
        pytest.param([(3.0, 7.0)], 4.0, 7.0, id="single-task"),
        pytest.param(
            [(1.0, 10.0), (5.0, 15.0), (25.0, 30.0)], 29.0, 30.0, id="overlap-and-gap"
        ),
        pytest.param([(2.0, 4.0), (0.0, 10.0)], 10.0, 10.0, id="nested-intervals"),
        pytest.param(
            [(5.0, 10.0), (0.0, 5.0)], 10.0, 10.0, id="out-of-order-completions"
        ),
        pytest.param([(6.0, 7.0), (5.0, 6.0), (7.0, 8.0)], 3.0, 8.0, id="extending"),
    ],
)
def test_transfer_time_is_job_wall_time(
    task_times: list[tuple[float, float]], transfer_time: float, finished_at: float
) -> None:
    job = JobState(job_id=1, n_tasks=len(task_times))
    for start, end in task_times:
        job.task_done(True, start, end)

    result = job.as_finished_job()

    assert result.transfer_time == transfer_time
    assert result.finished_at == finished_at
