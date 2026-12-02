# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eight-rank ShardQ attention against dense FP32 reference math."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


@pytest.mark.skipif(
    torch.version.hip is None or torch.cuda.device_count() != 8,
    reason="requires eight visible ROCm GPUs",
)
@pytest.mark.parametrize("valid_keys", [9, 64, 2048])
def test_shardq_attention_reference(valid_keys, tmp_path):
    env = dict(os.environ)
    env.update(
        TEST_FP8_Q="1",
        ALIGNMENT_STRIDED="1",
        VALID_KEYS=str(valid_keys),
        K31_EXPERIMENT_FP8_PV="1",
    )
    script = Path(__file__).with_name("rocm_shardq_reference.py")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=8",
            str(script),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=600,
    )
    (tmp_path / "torchrun.log").write_text(result.stdout)
    assert result.returncode == 0, result.stdout[-6000:]
    assert result.stdout.count("PEER_ATTENTION_REFERENCE") == 2
