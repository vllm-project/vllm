# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise sequence-limited PD capacity through the offline sizing CLI."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).parents[4] / "examples/disaggregated/disaggregated_encoder"


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("prompts", "outputs", "expected_rps"),
    [
        ([100], [1], 62.5),
        # One step for the first request, two prefill and two decode for the next.
        ([512, 513], [1, 3], 25.0),
    ],
)
def test_pd_sequence_limit(tmp_path, prompts, outputs, expected_rps):
    frozen = tmp_path / "frozen.json"
    model = {
        "encoder": {
            "visual_token_range": [64, 128],
            "serial_ms": {lane: [1] for lane in "HMCXGR"},
            "saturated_ms": {"X": [1], "G": [1]},
            "parallelism": {"X": 1, "G": 1},
        },
        "pd": {
            "kv_tokens": 29120,
            "chunk_tokens": 512,
            "max_num_seqs": 1,
            "step_seconds": 0.016,
        },
    }
    frozen.write_text(json.dumps(model))
    bench = tmp_path / "bench.json"
    bench.write_text(
        json.dumps({"input_lens": prompts, "output_lens": outputs, "failed": 0})
    )
    result = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                str(EXAMPLE / "size_epd.py"),
                "--num-gpus",
                "2",
                "--frozen-model",
                str(frozen),
                "--benchmark-result",
                str(bench),
                "64",
            ]
        )
    )
    assert result["predicted_capacity_rps"] == expected_rps
    interval = result["stage_rate_estimates"]["pd_model_rps_interval"]
    assert interval == [expected_rps, expected_rps]
