# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from itertools import permutations
from unittest.mock import Mock

import pytest
from transformers import MixtralConfig, PreTrainedConfig

from benchmarks.kernels import benchmark_moe as moe


def _groups(*specs):
    return {
        str(i): {"weights": {"type": "int", "num_bits": bits, "group_size": size}}
        for i, (bits, size) in enumerate(specs)
    }


_LEGACY_GROUPS = {
    "a": {"weights": {"type": "float", "num_bits": 4, "group_size": 16}},
    "v": {"weights": {"strategy": "channel", "group_size": 128}},
    "z": {"weights": {"group_size": 64}},
}


@pytest.mark.parametrize(
    "groups, expected",
    [
        (_groups((8, 128), (4, 32), (4, 32)), 32),
        (_groups((5, 128), (4, 64)), 64),
        (_groups((4, 64), (5, 128), (4, 128)), None),
        (_groups((4, 4), (8, 128), (4, 32), (8, 128)), None),
        (_LEGACY_GROUPS, 64),
    ],
)
def test_int4_group_order(groups, expected):
    for items in permutations(groups.items()):
        config = PreTrainedConfig(quantization_config={"config_groups": dict(items)})
        if expected is None:
            with pytest.raises(ValueError, match="--int4-group-size"):
                moe.get_quantization_group_size(config)
        else:
            assert moe.get_quantization_group_size(config) == expected


@pytest.mark.parametrize(
    "quant, expected",
    [
        ({"quant_method": "awq", "group_size": 128}, 128),
        ({"quant_method": "gptq", "bits": 4, "group_size": 64}, 64),
        ({"quant_method": "auto-round", "data_type": "int", "group_size": 32}, 32),
        ({"data_type": None, "group_size": 64}, 64),
        ({"data_type": "int_sym", "group_size": 64}, 64),
        ({"data_type": "mx_fp", "group_size": 32}, None),
        ({"moe_quant_algo": None, "quant_algo": "NVFP4", "group_size": 16}, None),
        ({"quant_algo": "INT8_PB_WO", "group_size": 32}, None),
        ({"quant_algo": "W4A8_AWQ", "group_size": 128}, None),
        ({"bits": 8, "group_size": 128, "config_groups": _groups((4, 64))}, 64),
        ({"config_groups": _groups((4, -1))}, None),
        ({"config_groups": _groups((4, 0))}, None),
        ({"config_groups": _groups((8, 128))}, None),
        ({"config_groups": []}, None),
        ({}, None),
    ],
)
def test_int4_config(quant, expected):
    config = PreTrainedConfig(quantization_config=quant)
    assert moe.get_quantization_group_size(config) == expected


@pytest.mark.parametrize(
    "sizes, options, expected",
    [
        ([64], "", (64, ".")),
        ([64], "--int4-group-size 64 --save-dir custom", (64, "custom")),
        ([64, 128], "--int4-group-size 64", (64, "int4_g64")),
        ([64, 128], "--int4-group-size 128 -enable-ep", (128, "int4_g128")),
        ([64], "--use-deep-gemm", "incompatible"),
        ([64, 128], "", "Multiple INT4 group sizes"),
        ([64, 128], "--int4-group-size 32", "not in"),
        ([128], "", "local intermediate size 192"),
        ([192], "--enable-expert-parallel", "hidden size 256"),
        ([64], "--int4-group-size 0", "positive"),
        ([64], "--int4-group-size -1", "positive"),
        ([64], "--dtype auto --int4-group-size 64", "requires --dtype"),
    ],
)
def test_int4_cli(tmp_path, monkeypatch, sizes, options, expected):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    groups = _groups(*[(4, size) for size in sizes])
    MixtralConfig(
        hidden_size=256,
        intermediate_size=384,
        num_local_experts=4,
        quantization_config={"config_groups": groups},
    ).save_pretrained("model")
    argv = ["--model", "./model", "--tp-size", "2", "--batch-size", "1", "--tune"]
    if "--dtype" not in options:
        argv.extend(["--dtype", "int4_w4a16"])
    args = moe.parse_args(argv + options.split())
    ray, worker = Mock(), Mock()
    monkeypatch.setattr(moe, "ray", ray)
    monkeypatch.setattr(moe, "BenchmarkWorker", worker)
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            moe.main(args)
        ray.init.assert_not_called()
        return

    ray.available_resources.return_value = {"GPU": 1}
    ray.get.return_value = [moe.get_configs_compute_bound(False, None)[0]]
    moe.main(args)
    size, folder = expected
    assert [0, size] in worker.remote.return_value.tune.remote.call_args.args
    (saved,) = (tmp_path / folder).glob("*.json")
    assert "1" in json.loads(saved.read_text())
