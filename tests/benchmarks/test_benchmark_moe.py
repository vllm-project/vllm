# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from itertools import permutations
from unittest.mock import Mock

import pytest
from transformers import MixtralConfig, PreTrainedConfig

from benchmarks.kernels import benchmark_moe


def _groups(*specs):
    return {
        str(i): {"weights": {"type": "int", "num_bits": bits, "group_size": size}}
        for i, (bits, size) in enumerate(specs)
    }


@pytest.mark.parametrize(
    "groups, expected",
    [
        (_groups((8, 128), (4, 32), (4, 32)), 32),
        (_groups((5, 128), (4, 64)), 64),
        (_groups((4, 64), (5, 128), (4, 128)), None),
        (_groups((4, 4), (8, 128), (4, 32), (8, 128)), None),
    ],
)
def test_int4_group_order(groups, expected):
    for order in permutations(groups):
        config = PreTrainedConfig(
            quantization_config={"config_groups": {k: groups[k] for k in order}}
        )
        if expected is None:
            with pytest.raises(ValueError, match="--int4-group-size"):
                benchmark_moe.get_quantization_group_size(config)
        else:
            assert benchmark_moe.get_quantization_group_size(config) == expected


@pytest.mark.parametrize(
    "quantization, expected",
    [
        ({"quant_method": "AWQ", "group_size": 128}, 128),
        ({"quant_method": "gptq", "bits": 4, "group_size": 64}, 64),
        (
            {
                "bits": 4,
                "data_type": "int",
                "group_size": 32,
                "quant_method": "auto-round",
            },
            32,
        ),
        ({"bits": 4, "data_type": None, "group_size": 64}, 64),
        ({"bits": 4, "data_type": "int_sym", "group_size": 64}, 64),
        ({"bits": 4, "data_type": "mx_fp", "group_size": 32}, None),
        ({"moe_quant_algo": None, "quant_algo": "NVFP4", "group_size": 16}, None),
        ({"quant_algo": "INT8_PB_WO", "group_size": 32}, None),
        ({"quant_algo": "W4A8_AWQ", "group_size": 128}, None),
        (
            {"bits": 8, "group_size": 128, "config_groups": _groups((4, 64))},
            64,
        ),
        ({"config_groups": _groups((4, -1))}, None),
        ({"config_groups": _groups((4, 0))}, None),
        ({"config_groups": _groups((8, 128))}, None),
        ({"config_groups": []}, None),
        ({}, None),
    ],
)
def test_int4_config(quantization, expected):
    config = PreTrainedConfig(quantization_config=quantization)
    assert benchmark_moe.get_quantization_group_size(config) == expected


def test_int4_legacy_group():
    groups = {
        "z": {"weights": {"group_size": 64, "strategy": None}},
        "a": {"weights": {"type": "float", "num_bits": 4, "group_size": 16}},
        "v": {"weights": {"strategy": "channel"}},
    }
    config = PreTrainedConfig(
        quantization_config={
            "config_groups": json.loads(json.dumps(groups, sort_keys=True))
        }
    )
    assert benchmark_moe.get_quantization_group_size(config) == 64
    with pytest.raises(ValueError, match="not in"):
        benchmark_moe.get_quantization_group_size(config, 16)


@pytest.mark.parametrize(
    "sizes, options, expected",
    [
        ([64], [], 64),
        ([64], ["--int4-group-size", "64", "--save-dir", "custom"], 64),
        ([64, 128], ["--int4-group-size", "64"], 64),
        ([64], ["--use-deep-gemm"], "incompatible"),
        ([64, 128], [], "Multiple INT4 group sizes"),
        ([64, 128], ["--int4-group-size", "32"], "not in"),
        ([128], [], "local intermediate size 192"),
        ([192], ["--enable-expert-parallel"], "hidden size 256"),
        (
            [64, 128],
            ["--int4-group-size", "128", "--enable-expert-parallel"],
            128,
        ),
        ([64], ["--int4-group-size", "0"], "positive"),
        ([64], ["--int4-group-size", "-1"], "positive"),
        ([64], ["--dtype", "auto", "--int4-group-size", "64"], "requires --dtype"),
    ],
)
def test_int4_cli(tmp_path, monkeypatch, capsys, sizes, options, expected):
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    MixtralConfig(
        hidden_size=256,
        intermediate_size=384,
        num_local_experts=4,
        quantization_config={"config_groups": _groups(*[(4, s) for s in sizes])},
    ).save_pretrained(tmp_path / "model")
    argv = ["--model", str(tmp_path / "model"), "--tp-size", "2"]
    if "--dtype" not in options:
        argv.extend(["--dtype", "int4_w4a16"])

    ray = Mock()
    monkeypatch.setattr(benchmark_moe, "ray", ray)
    worker = Mock()
    monkeypatch.setattr(benchmark_moe, "BenchmarkWorker", worker)
    monkeypatch.chdir(tmp_path)
    argv.extend(["--tune", "--batch-size", "1"])
    args = benchmark_moe.parse_args(argv + options)
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            benchmark_moe.main(args)
        ray.init.assert_not_called()
        return

    # Stand in for the tuning worker but exercise the real JSON writer.
    ray.available_resources.return_value = {"GPU": 1}
    ray.get.return_value = [benchmark_moe.get_configs_compute_bound(False, None)[0]]
    benchmark_moe.main(args)
    assert f"group size {expected}" in capsys.readouterr().out
    assert [0, expected] in worker.remote.return_value.tune.remote.call_args.args
    output = tmp_path
    if args.save_dir is not None:
        output /= args.save_dir
    elif "--int4-group-size" in options:
        output /= f"int4_g{expected}"
    (saved,) = output.glob("*.json")
    assert "1" in json.loads(saved.read_text())
