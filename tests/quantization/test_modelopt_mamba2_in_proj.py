# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba2 in_proj stored as one tensor per slice (z, x, B, C, dt), with one
GEMM per weight format.

Run `pytest tests/quantization/test_modelopt_mamba2_in_proj.py`.
"""

import gc
import itertools
import json
import shutil
from pathlib import Path

import pytest
import torch
from torch import nn

from tests.kernels.quantization.nvfp4_utils import break_fp4_bytes
from tests.models.utils import check_logprobs_close
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.mamba import mamba_mixer2
from vllm.model_executor.layers.mamba.mamba_mixer2 import (
    MAMBA2_IN_PROJ_SLICES,
    MambaMixer2,
    mamba2_in_proj_group_name,
    mamba2_in_proj_groups,
    mamba2_in_proj_stacked_mapping,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptFp8Config,
    ModelOptMixedPrecisionConfig,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.platforms import current_platform

HIDDEN, HEADS, HEAD_DIM, GROUPS, STATE = 64, 4, 16, 2, 8
SIZES = dict(zip(MAMBA2_IN_PROJ_SLICES, (64, 64, 16, 16, 4)))
# Slices grouped by format, in the order mamba2_in_proj_groups returns them.
THREE_FORMATS = [("z",), ("x",), ("B", "C", "dt")]
NON_ADJACENT = [("z", "C"), ("x",), ("B", "dt")]
Z_ALONE = [("z",), ("x", "B", "C", "dt")]  # x, B, C and dt need no concatenation
LAYER_IDS = itertools.count()  # each mixer registers a unique layer name

cuda_only = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")


class FormatConfig(QuantizationConfig):
    """Unquantized linears. Gives each slice of a group the same format and each
    group its own, and records each prefix the mixer asks a method for."""

    def __init__(self, groups=None):
        super().__init__()
        self.formats = {s: i for i, group in enumerate(groups or []) for s in group}
        self.prefixes = []

    def get_name(self):
        return "format"

    def get_supported_act_dtypes(self):
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 0

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        return cls()

    def get_quant_method(self, layer, prefix):
        self.prefixes.append(prefix)
        return UnquantizedLinearMethod()

    def get_linear_format(self, prefix):
        return self.formats.get(prefix.rsplit(".", 1)[-1].removesuffix("_proj"))


def project(mixer, x):
    """The mixer's in_proj output in row order (z, x, B, C, dt)."""
    gate, ssm_in = mixer._project_in(x)
    rest = mixer.tped_conv_size + mixer.tped_dt_size
    return torch.cat([gate, ssm_in[..., -rest:]], dim=-1)


def make_mixer(quant_config=None, prefix=None, model_config=None, n_groups=GROUPS):
    return MambaMixer2(
        hidden_size=HIDDEN,
        ssm_state_size=STATE,
        conv_kernel_size=4,
        intermediate_size=HEADS * HEAD_DIM,
        use_conv_bias=True,
        use_bias=False,
        n_groups=n_groups,
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        model_config=model_config,
        quant_config=quant_config,
        prefix=prefix or f"model.layers.{next(LAYER_IDS)}.mixer",
    )


def save_names(path, names):
    """A safetensors file with tensors of the given names under layers.0.mixer."""
    from safetensors.torch import save_file

    tensors = {f"backbone.layers.0.mixer.{n}.weight": torch.zeros(1) for n in names}
    save_file(tensors, path / "model.safetensors")


@pytest.fixture
def bf16_cuda(default_vllm_config, dist_init):
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        yield
    torch.set_default_dtype(dtype)


@cuda_only
@pytest.mark.parametrize("groups", [THREE_FORMATS, NON_ADJACENT], ids=str)
def test_each_format_runs_as_one_group(bf16_cuda, groups):
    config = FormatConfig(groups)
    mixer = make_mixer(config)
    assert mixer.in_proj_groups == groups
    names = [mamba2_in_proj_group_name(group) for group in groups]
    assert config.prefixes == [
        *(f"{mixer.prefix}.{name}" for name in names),
        f"{mixer.prefix}.out_proj",
    ]


@pytest.mark.parametrize(
    "names, split",
    [
        (["in_proj"], False),
        ([f"{s}_proj" for s in MAMBA2_IN_PROJ_SLICES], True),
        ([], True),
    ],
    ids=["fused", "per-slice", "unknown"],
)
def test_slices_split_unless_the_checkpoint_is_fused(tmp_path, names, split):
    """A fused checkpoint keeps one in_proj even when its exclusions name a slice
    (e.g. `*.dt_proj`). Without tensor names (e.g. streamed or dummy weights),
    the config decides."""
    if names:
        save_names(tmp_path, names)
    groups = mamba2_in_proj_groups(
        FormatConfig(THREE_FORMATS), "model.layers.0.mixer", (str(tmp_path), None)
    )
    assert groups == (THREE_FORMATS if split else [MAMBA2_IN_PROJ_SLICES])


@cuda_only
def test_fused_checkpoint_keeps_a_slice_exclusion_off_in_proj(bf16_cuda, tmp_path):
    """An exact z_proj exclusion in a fused FP8 checkpoint names no stored tensor,
    so the fused in_proj stays FP8 instead of failing as partly excluded."""
    from vllm.config import ModelConfig

    transformers = pytest.importorskip("transformers")
    transformers.NemotronHConfig(
        hidden_size=HIDDEN, num_hidden_layers=1
    ).save_pretrained(tmp_path)
    save_names(tmp_path, ["in_proj"])
    prefix = f"model.layers.{next(LAYER_IDS)}.mixer"
    config = ModelOptFp8Config("FP8", True, None, [f"{prefix}.z_proj"])
    model_config = ModelConfig(str(tmp_path), skip_tokenizer_init=True)
    mixer = make_mixer(config, prefix, model_config)
    assert mixer.in_proj_groups == [MAMBA2_IN_PROJ_SLICES]
    assert "in_proj" not in config.packed_modules_mapping
    assert not isinstance(mixer.in_proj.quant_method, UnquantizedLinearMethod)


@cuda_only
def test_formats_need_tp_to_divide_n_groups(bf16_cuda, monkeypatch):
    # With n_groups=1 and TP=2, in_proj replicates the group and has no slice layout.
    monkeypatch.setattr(mamba_mixer2, "get_tensor_model_parallel_world_size", lambda: 2)
    with pytest.raises(ValueError, match="divide n_groups"):
        make_mixer(FormatConfig(THREE_FORMATS), n_groups=1)


@cuda_only
def test_one_format_keeps_the_fused_in_proj(bf16_cuda):
    config = FormatConfig()
    mixer = make_mixer(config)
    assert mixer.in_proj_groups == [MAMBA2_IN_PROJ_SLICES]
    assert config.prefixes[0] == f"{mixer.prefix}.in_proj"
    assert config.packed_modules_mapping == {}


@cuda_only
def test_group_mapping_leaves_the_model_class_mapping_alone(bf16_cuda):
    # configure_quant_config hands the quant config the model class's own
    # packed_modules_mapping, so the mixer must not write into that dict.
    class_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    config = FormatConfig(THREE_FORMATS)
    config.packed_modules_mapping = class_mapping
    make_mixer(config)
    assert class_mapping == {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    assert config.packed_modules_mapping == {
        **class_mapping,
        "B_C_dt_proj": ["B_proj", "C_proj", "dt_proj"],
    }


@cuda_only
@pytest.mark.parametrize("tp_rank", [None, 1], ids=["tp1", "tp2-rank1"])
@pytest.mark.parametrize("groups", [THREE_FORMATS, NON_ADJACENT, Z_ALONE], ids=str)
def test_per_slice_tensors_load_into_groups(bf16_cuda, monkeypatch, groups, tp_rank):
    """Per-slice tensors give the fused in_proj output; at TP=2, each rank gets
    its rows of every slice."""
    fused = make_mixer()
    for parameter in fused.parameters():
        parameter.data.normal_(std=0.1)
    x = torch.randn(3, HIDDEN)
    expected = project(fused, x)
    if tp_rank is not None:
        for module in (linear, mamba_mixer2):
            monkeypatch.setattr(
                module, "get_tensor_model_parallel_world_size", lambda: 2
            )
            monkeypatch.setattr(
                module, "get_tensor_model_parallel_rank", lambda: tp_rank
            )
        parts = expected.split(list(SIZES.values()), dim=-1)
        expected = torch.cat([part.chunk(2, dim=-1)[tp_rank] for part in parts], -1)
    config = FormatConfig(groups)
    model = nn.Module()
    model.model = nn.Module()
    model.model.layer = nn.Module()
    model.model.layer.mixer = make_mixer(config)
    stacked = mamba2_in_proj_stacked_mapping(model.model, config)
    rows = fused.in_proj.weight.split(list(SIZES.values()))
    AutoWeightsLoader(model).load_weights(
        [
            (f"model.layer.mixer.{name}_proj.weight", weight.clone())
            for name, weight in zip(MAMBA2_IN_PROJ_SLICES, rows)
        ],
        mapper=WeightsMapper(orig_to_new_stacked=stacked),
    )
    torch.testing.assert_close(project(model.model.layer.mixer, x), expected)


@cuda_only
def test_fp8_slices_with_own_scales_load_into_one_group(bf16_cuda):
    """Per-slice FP8 tensors with their own weight scales load into the slices of
    one group, which requantizes them to its max scale. With small integers and
    power-of-two scales, x, B, C and dt run as one exact FP8 GEMM."""
    torch.manual_seed(0)
    w_scale, in_scale = 2.0**-4, 2.0**-3
    scales = dict(zip(MAMBA2_IN_PROJ_SLICES[1:], (2.0**-5, 2.0**-4, 2.0**-7, 2.0**-6)))
    rows = {
        name: torch.randint(-2, 3, (size, HIDDEN)).float()
        for name, size in SIZES.items()
    }
    config = ModelOptFp8Config("FP8", True, None, ["*.z_proj"])
    model = nn.Module()
    model.model = nn.Module()
    model.model.layer = nn.Module()
    mixer = model.model.layer.mixer = make_mixer(config)
    assert mixer.in_proj_groups == Z_ALONE
    weights = [("model.layer.mixer.z_proj.weight", (rows["z"] * w_scale).bfloat16())]
    for name, scale in scales.items():
        prefix = f"model.layer.mixer.{name}_proj"
        weights += [
            (f"{prefix}.weight", rows[name].to(torch.float8_e4m3fn)),
            (f"{prefix}.weight_scale", torch.tensor(scale, dtype=torch.float)),
            (f"{prefix}.input_scale", torch.tensor(in_scale, dtype=torch.float)),
        ]
    stacked = mamba2_in_proj_stacked_mapping(model.model, config)
    mapper = WeightsMapper(orig_to_new_stacked=stacked)
    AutoWeightsLoader(model).load_weights(weights, mapper=mapper)
    assert mixer.x_B_C_dt_proj.weight_scale.tolist() == list(scales.values())
    for module in mixer.modules():
        if isinstance(module, LinearBase):
            module.quant_method.process_weights_after_loading(module)
    x = (torch.randint(-2, 3, (3, HIDDEN)).float() * in_scale).bfloat16()
    dequantized = torch.cat(
        [rows[name] * scales.get(name, w_scale) for name in MAMBA2_IN_PROJ_SLICES]
    )
    expected = (x.float() @ dequantized.T).bfloat16()
    torch.testing.assert_close(project(mixer, x), expected, rtol=0, atol=0)


@cuda_only
def test_per_slice_mapping_needs_per_layer_formats(bf16_cuda):
    # Without per-layer formats an excluded z_proj would load into a quantized
    # in_proj, so per-slice tensors stay unmapped and fail to load.
    class OneFormat(FormatConfig):
        get_linear_format = QuantizationConfig.get_linear_format

    model = nn.Module()
    model.layer = nn.Module()
    model.layer.mixer = make_mixer(FormatConfig())
    assert mamba2_in_proj_stacked_mapping(model, FormatConfig())[
        ".layer.mixer.C_proj."
    ] == (".layer.mixer.in_proj.", 3)
    assert mamba2_in_proj_stacked_mapping(model, OneFormat()) == {}


@cuda_only
@pytest.mark.parametrize(
    "layers, groups",
    [
        (("in_proj",), [MAMBA2_IN_PROJ_SLICES]),  # every existing checkpoint
        ([f"{name}_proj" for name in MAMBA2_IN_PROJ_SLICES], [MAMBA2_IN_PROJ_SLICES]),
        (("z_proj", "B_proj", "C_proj", "dt_proj"), [("z", "B", "C", "dt"), ("x",)]),
    ],
    ids=["fused", "per-slice", "x-unquantized"],
)
def test_modelopt_mixed_precision_quantizes_each_group(bf16_cuda, layers, groups):
    prefix = f"model.layers.{next(LAYER_IDS)}.mixer"
    nvfp4 = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    config = ModelOptMixedPrecisionConfig.from_config(
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "exclude_modules": [],
                "group_size": 16,
                "quantized_layers": {f"{prefix}.{name}": nvfp4 for name in layers},
            }
        }
    )
    mixer = make_mixer(config, prefix=prefix)
    assert mixer.in_proj_groups == groups
    for group in groups:
        method = getattr(mixer, mamba2_in_proj_group_name(group)).quant_method
        assert isinstance(method, UnquantizedLinearMethod) == (group == ("x",))


# End to end: a tiny Nemotron-H whose Mamba2 in_proj has z in BF16, x in FP8 and
# B, C and dt in NVFP4, against the same model with the dequantized fused in_proj.
# The FP8 and NVFP4 weights lie on their grids, so only FP8 activations differ.
E2E_HEADS, E2E_HEAD_DIM, E2E_STATE = 64, 16, 64
E2E_SIZES = [E2E_HEADS * E2E_HEAD_DIM] * 2 + [E2E_STATE, E2E_STATE, E2E_HEADS]
FP8_SCALE, NVFP4_SCALE = 2.0**-7, 2.0**-8


def _tiny_nemotron_h(path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "NemotronHForCausalLM"):
        pytest.skip("transformers has no NemotronH")
    config = transformers.NemotronHConfig(
        vocab_size=1024,
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=4,
        hybrid_override_pattern="M*M-",
        mamba_num_heads=E2E_HEADS,
        mamba_head_dim=E2E_HEAD_DIM,
        ssm_state_size=E2E_STATE,
        n_groups=1,
        conv_kernel=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        mlp_hidden_act="relu2",
        max_position_embeddings=512,
    )
    torch.manual_seed(0)
    model = transformers.NemotronHForCausalLM(config).to(torch.bfloat16)
    model.save_pretrained(path, safe_serialization=True)


def _three_format_checkpoints(src: Path, split: Path, fused: Path) -> None:
    from safetensors.torch import load_file, save_file

    shutil.copytree(src, split)
    shutil.copytree(src, fused)
    tensors = load_file(src / "model.safetensors")
    generator = torch.Generator().manual_seed(0)
    split_tensors, fused_tensors, layers = dict(tensors), dict(tensors), {}
    for key in [k for k in tensors if k.endswith(".mixer.in_proj.weight")]:
        mixer = key.removesuffix(".in_proj.weight")
        z, x, *rest = tensors[key].split(E2E_SIZES)
        hidden = z.shape[1]
        x_q = torch.randint(-4, 5, x.shape, generator=generator).float()
        rows = sum(E2E_SIZES[2:])
        codes = torch.randint(
            0, 256, (rows, hidden // 2), dtype=torch.uint8, generator=generator
        )
        nvfp4 = break_fp4_bytes(codes, torch.float32) * NVFP4_SCALE
        fused_tensors[key] = torch.cat([z.float(), x_q * FP8_SCALE, nvfp4]).bfloat16()
        del split_tensors[key]
        split_tensors[f"{mixer}.z_proj.weight"] = z
        split_tensors[f"{mixer}.x_proj.weight"] = x_q.to(torch.float8_e4m3fn)
        split_tensors[f"{mixer}.x_proj.weight_scale"] = torch.tensor(FP8_SCALE)
        split_tensors[f"{mixer}.x_proj.input_scale"] = torch.tensor(2.0**-5)
        layers[f"{mixer}.x_proj"] = {"quant_algo": "FP8"}
        for name, part in zip(("B", "C", "dt"), codes.split(E2E_SIZES[2:])):
            split_tensors[f"{mixer}.{name}_proj.weight"] = part
            split_tensors[f"{mixer}.{name}_proj.weight_scale"] = torch.ones(
                part.shape[0], hidden // 16
            ).to(torch.float8_e4m3fn)
            split_tensors[f"{mixer}.{name}_proj.weight_scale_2"] = torch.tensor(
                NVFP4_SCALE
            )
            layers[f"{mixer}.{name}_proj"] = {
                "quant_algo": "W4A16_NVFP4",
                "group_size": 16,
            }
    for path, tensors in ((split, split_tensors), (fused, fused_tensors)):
        save_file(tensors, path / "model.safetensors")
        index = {"weight_map": dict.fromkeys(tensors, "model.safetensors")}
        (path / "model.safetensors.index.json").write_text(json.dumps(index))
    config = json.loads((split / "config.json").read_text())
    config["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": layers,
    }
    (split / "config.json").write_text(json.dumps(config))


def _greedy(model: Path, prompts: list[list[int]], **engine_kwargs):
    from vllm import LLM, SamplingParams
    from vllm.distributed import cleanup_dist_env_and_memory

    llm = LLM(
        str(model),
        max_model_len=256,
        max_num_seqs=4,
        gpu_memory_utilization=0.2,
        skip_tokenizer_init=True,
        **engine_kwargs,
    )
    try:
        outputs = llm.generate(
            [{"prompt_token_ids": prompt} for prompt in prompts],
            SamplingParams(max_tokens=8, temperature=0.0, logprobs=5),
        )
        return [(o.outputs[0].token_ids, "", o.outputs[0].logprobs) for o in outputs]
    finally:
        del llm
        gc.collect()
        cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(89),
    reason="FP8 needs CUDA SM89+",
)
def test_llm_three_slice_formats_match_fused_in_proj(tmp_path):
    src, split, fused = tmp_path / "src", tmp_path / "split", tmp_path / "fused"
    _tiny_nemotron_h(src)
    _three_format_checkpoints(src, split, fused)
    prompts = [
        [(7 * i + j) % 1000 + 1 for i in range(n)] for j, n in enumerate((60, 9))
    ]
    reference = _greedy(fused, prompts, enforce_eager=True)
    for enforce_eager in (True, False):  # eager, then compiled with CUDA graphs
        check_logprobs_close(
            outputs_0_lst=reference,
            outputs_1_lst=_greedy(split, prompts, enforce_eager=enforce_eager),
            name_0="fused bf16",
            name_1=f"per-slice, enforce_eager={enforce_eager}",
        )
