# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.profiler.layerwise_profile import layerwise_profile


def test_layerwise_profile_without_gpu_time(capsys):
    """A run with no GPU kernels still reports the CPU time of each module."""
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU())

    with layerwise_profile(num_running_seqs=4) as prof:
        model(torch.zeros(4, 8))

    stats = prof.results.convert_stats_to_dict()
    assert stats["metadata"] == {"num_running_seqs": 4}
    [root] = stats["model_stats"]
    assert root["entry"]["name"] == "Sequential"
    children = [child["entry"] for child in root["children"]]
    assert [entry["name"].split("(")[0] for entry in children] == ["Linear", "ReLU"]
    assert all(entry["cpu_time_us"] > 0 for entry in children)
    assert all(entry["pct_cuda_time"] == 0 for entry in children)

    prof.results.print_model_table()
    table = capsys.readouterr().out
    assert "|- Linear" in table
    assert "|- ReLU" in table
