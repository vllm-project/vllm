# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba2 in_proj slices grouped by weight format: per-slice tensors loaded into the
groups, adjacent or not, give the same math as the fused in_proj."""

import itertools

import pytest
import torch
from torch import nn

from vllm.config import CacheConfig, MambaConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.mamba import mamba_mixer2
from vllm.model_executor.layers.mamba.mamba_mixer2 import (
    MAMBA2_IN_PROJ_SLICES,
    MambaMixer2,
    mamba2_in_proj_group_name,
    mamba2_in_proj_stacked_mapping,
    mamba2_per_slice_in_proj_error,
    mamba2_reject_per_slice_in_proj,
)
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    initialize_mamba_ssu_backend,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptFp8Config,
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4Config,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.mamba2_attn import (
    Mamba2AttentionMetadata,
    compute_varlen_chunk_metadata,
)
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, MambaSpec

HIDDEN, HEADS, HEAD_DIM, GROUPS, STATE = 64, 4, 16, 2, 8
SIZES = dict(zip(MAMBA2_IN_PROJ_SLICES, (64, 64, 16, 16, 4)))
LAYER_IDS = itertools.count()  # each mixer registers a unique layer name
# Slices grouped by format, in the order mamba2_in_proj_groups returns them.
GROUPINGS = [
    [(name,) for name in MAMBA2_IN_PROJ_SLICES],
    [("z",), ("x",), ("B", "C", "dt")],
    [("z", "x"), ("B", "C", "dt")],
    [("z", "B", "C", "dt"), ("x",)],
    [("z", "C"), ("x",), ("B", "dt")],
    [MAMBA2_IN_PROJ_SLICES],
]


def project(mixer, x):
    """The mixer's in_proj output in row order (z, x, B, C, dt)."""
    gate, ssm_in = mixer._project_in(x)
    rest = mixer.tped_conv_size + mixer.tped_dt_size
    return torch.cat([gate, ssm_in[..., -rest:]], dim=-1)


def wrap(mixer):
    """Holds `mixer` as `layer.mixer`, so weight names contain `.mixer.`."""
    model = nn.Module()
    model.layer = nn.Module()
    model.layer.mixer = mixer
    return model


def load_per_slice(model, weights):
    groups = model.layer.mixer.in_proj_groups
    mapper = WeightsMapper(orig_to_new_stacked=mamba2_in_proj_stacked_mapping(groups))
    AutoWeightsLoader(model).load_weights(weights, mapper=mapper)


pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")


@pytest.fixture
def bf16_cuda(default_vllm_config, dist_init):
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        yield
    torch.set_default_dtype(dtype)


class RecordingConfig(QuantizationConfig):
    """Unquantized linears; records each prefix the mixer asks a method for."""

    def __init__(self):
        super().__init__()
        self.prefixes = []

    def get_name(self):
        return "recording"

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


class FormatConfig(RecordingConfig):
    """Gives each slice of a group the same format, and each group its own; other
    layer names have no format."""

    def __init__(self, groups):
        super().__init__()
        self.formats = {name: i for i, group in enumerate(groups) for name in group}

    def get_linear_format(self, prefix):
        return self.formats.get(prefix.rsplit(".", 1)[-1].removesuffix("_proj"))


def make_mixer(quant_config=None, prefix=None, **kwargs):
    return MambaMixer2(
        hidden_size=HIDDEN,
        ssm_state_size=STATE,
        conv_kernel_size=4,
        intermediate_size=HEADS * HEAD_DIM,
        use_conv_bias=True,
        use_bias=False,
        n_groups=GROUPS,
        num_heads=HEADS,
        head_dim=HEAD_DIM,
        quant_config=quant_config,
        prefix=prefix or f"model.layers.{next(LAYER_IDS)}.mixer",
        **kwargs,
    )


def fill(mixer):
    generator = torch.Generator(device="cuda").manual_seed(0)
    for parameter in mixer.parameters():
        parameter.data.copy_(
            torch.randn(parameter.shape, generator=generator, device="cuda") * 0.1
        )


@pytest.mark.parametrize("groups", GROUPINGS, ids=str)
def test_each_group_resolves_its_own_quant_method(bf16_cuda, groups):
    config = FormatConfig(groups)
    mixer = make_mixer(config)
    assert mixer.in_proj_groups == groups
    names = [mamba2_in_proj_group_name(group) for group in groups]
    assert config.prefixes == [
        *(f"{mixer.prefix}.{name}" for name in names),
        f"{mixer.prefix}.out_proj",
    ]
    for name, group in zip(names, groups):
        rows = sum(SIZES[slice_name] for slice_name in group)
        assert getattr(mixer, name).weight.shape == (rows, HIDDEN)


@pytest.mark.parametrize("config", [None, RecordingConfig()], ids=["none", "plain"])
def test_default_layout_is_one_fused_in_proj(bf16_cuda, config):
    mixer = make_mixer(config)
    assert mixer.in_proj_groups == [MAMBA2_IN_PROJ_SLICES]
    if config is not None:
        assert config.prefixes == [
            f"{mixer.prefix}.in_proj",
            f"{mixer.prefix}.out_proj",
        ]
        assert config.packed_modules_mapping == {}
    assert mixer.in_proj.weight.shape == (sum(SIZES.values()), HIDDEN)


def test_group_mapping_leaves_the_shared_class_mapping_alone(bf16_cuda):
    # configure_quant_config hands the quant config the model class's own
    # packed_modules_mapping, so the mixer must not write into that dict.
    groups = [["z", "x"], ["B", "C", "dt"]]
    class_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    config = FormatConfig(groups)
    config.packed_modules_mapping = class_mapping
    make_mixer(config)
    assert class_mapping == {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    assert config.packed_modules_mapping == {
        **class_mapping,
        "z_x_proj": ["z_proj", "x_proj"],
        "B_C_dt_proj": ["B_proj", "C_proj", "dt_proj"],
    }


@pytest.mark.parametrize("tp_rank", [None, 0, 1], ids=["tp1", "tp2-rank0", "tp2-rank1"])
@pytest.mark.parametrize("groups", GROUPINGS, ids=str)
def test_per_slice_tensors_load_into_groups(bf16_cuda, monkeypatch, groups, tp_rank):
    """Per-slice tensors loaded into the groups give the fused in_proj output; at
    TP=2, each rank's rows of every slice."""
    fused = make_mixer()
    fill(fused)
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
    model = wrap(make_mixer(FormatConfig(groups)))
    rows = fused.in_proj.weight.split(list(SIZES.values()))
    load_per_slice(
        model,
        [
            (f"layer.mixer.{name}_proj.weight", weight.clone())
            for name, weight in zip(MAMBA2_IN_PROJ_SLICES, rows)
        ],
    )
    torch.testing.assert_close(project(model.layer.mixer, x), expected)


def test_split_z_skips_the_concatenation(bf16_cuda):
    """With z in its own group, the conv + SSM input is the x_B_C_dt GEMM output
    itself and the gate is z's, so nothing is concatenated or copied."""
    groups = [("z",), ("x", "B", "C", "dt")]
    mixer = make_mixer(FormatConfig(groups))
    outputs: dict[str, torch.Tensor] = {}
    for group in groups:
        name = mamba2_in_proj_group_name(group)
        getattr(mixer, name).register_forward_hook(
            lambda module, args, out, name=name: outputs.__setitem__(name, out[0])
        )
    gate, ssm_in = mixer._project_in(torch.randn(3, HIDDEN))
    assert gate.data_ptr() == outputs["z_proj"].data_ptr()
    assert ssm_in.data_ptr() == outputs["x_B_C_dt_proj"].data_ptr()
    assert ssm_in.shape[-1] == mixer.tped_conv_size + mixer.tped_dt_size


@pytest.mark.parametrize(
    "layers, groups",
    [
        (("in_proj",), [MAMBA2_IN_PROJ_SLICES]),  # a fused checkpoint
        ([f"{name}_proj" for name in MAMBA2_IN_PROJ_SLICES], [MAMBA2_IN_PROJ_SLICES]),
        (("z_proj", "B_proj", "C_proj", "dt_proj"), [("z", "B", "C", "dt"), ("x",)]),
    ],
    ids=["fused", "per-slice", "x-unquantized"],
)
def test_modelopt_mixed_precision_formats_per_slice(bf16_cuda, layers, groups):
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
    # Every quantized group gets the NVFP4 method, fused or per-slice.
    for group in groups:
        method = getattr(mixer, mamba2_in_proj_group_name(group)).quant_method
        assert isinstance(method, UnquantizedLinearMethod) == (group == ("x",))


@pytest.mark.parametrize(
    "exclude",
    [
        ["*.z_proj", "*.x_proj"],
        ["*.x_proj", "{prefix}.z_proj"],
        ["mixer.z_proj", "mixer.x_proj"],
    ],
    ids=["wildcards", "exact-and-wildcard", "substrings"],
)
def test_modelopt_exclusions_cover_fused_groups(bf16_cuda, exclude):
    prefix = f"model.layers.{next(LAYER_IDS)}.mixer"
    config = ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        exclude_modules=[pattern.format(prefix=prefix) for pattern in exclude],
    )
    mixer = make_mixer(config, prefix=prefix)
    assert mixer.in_proj_groups == [("z", "x"), ("B", "C", "dt")]
    assert isinstance(mixer.z_x_proj.quant_method, UnquantizedLinearMethod)
    assert not isinstance(mixer.B_C_dt_proj.quant_method, UnquantizedLinearMethod)


@pytest.mark.parametrize("groups", GROUPINGS, ids=str)
def test_fused_slice_groups_require_a_shared_nvfp4_global_scale(bf16_cuda, groups):
    mixer = make_mixer(FormatConfig(groups))
    for group in groups:
        layer = getattr(mixer, mamba2_in_proj_group_name(group))
        assert getattr(layer, "requires_shared_weight_global_scale", False) == (
            len(group) > 1
        )


def test_per_slice_in_proj_needs_tp_to_divide_n_groups():
    assert mamba2_per_slice_in_proj_error(None, n_groups=2, tp_size=2) is None
    reason = mamba2_per_slice_in_proj_error(None, n_groups=1, tp_size=2)
    fused = [("backbone.layers.0.mixer.in_proj.weight", torch.empty(0))]
    assert list(mamba2_reject_per_slice_in_proj(fused, reason)) == fused
    per_slice = [*fused, ("backbone.layers.0.mixer.x_proj.weight", torch.empty(0))]
    with pytest.raises(ValueError, match=r"x_proj.*n_groups=1 and tp_size=2"):
        list(mamba2_reject_per_slice_in_proj(per_slice, reason))


# Small integers and power-of-two scales keep the projections exact: with ints()
# as weights and ints() * IN_SCALE as activations, products and sums are exact in
# FP8, BF16 and FP32, so the FP8 and BF16 paths agree bit for bit.
W_SCALE, IN_SCALE, CHUNK, SLOTS = 2.0**-4, 2.0**-3, 16, [1, 2]


def ints(*shape):
    return torch.randint(-2, 3, shape).float()


def fp8_config(exclude_modules):
    return ModelOptFp8Config("FP8", True, None, exclude_modules)


def fp8_tensors(name, rows, scale=W_SCALE):
    """A ModelOpt FP8 checkpoint's tensors for `layer.mixer.<name>`."""
    return [
        (f"layer.mixer.{name}.weight", rows.to(torch.float8_e4m3fn)),
        (f"layer.mixer.{name}.weight_scale", torch.tensor(scale, dtype=torch.float)),
        (f"layer.mixer.{name}.input_scale", torch.tensor(IN_SCALE, dtype=torch.float)),
    ]


def process_weights(mixer):
    for module in mixer.modules():
        if isinstance(module, LinearBase):
            module.quant_method.process_weights_after_loading(module)


def prefill_metadata(lens):
    """Fresh prefills of `lens` tokens into SLOTS."""
    with torch.device("cpu"):
        query_start_loc = torch.tensor([0, *lens]).cumsum(0).int()
        conv_metadata = compute_causal_conv1d_metadata(
            query_start_loc, device=torch.device("cuda")
        )
    query_start_loc = query_start_loc.cuda()
    cu_chunks, last_chunks, chunk_seqs = compute_varlen_chunk_metadata(
        query_start_loc, CHUNK
    )
    return Mamba2AttentionMetadata(
        num_prefills=len(lens),
        num_prefill_tokens=sum(lens),
        num_decodes=0,
        num_decode_tokens=0,
        num_reqs=len(lens),
        has_initial_states_p=torch.zeros(len(lens), dtype=torch.bool),
        query_start_loc_p=query_start_loc,
        state_indices_tensor_p=torch.tensor(SLOTS, dtype=torch.int32),
        state_indices_tensor_d=None,
        query_start_loc_d=None,
        num_accepted_tokens=None,
        seq_lens=torch.tensor(lens, dtype=torch.int32),
        cu_chunk_seqlen_p=cu_chunks,
        last_chunk_indices_p=last_chunks,
        nums_dict=conv_metadata[0],
        batch_ptr=conv_metadata[1],
        token_chunk_offset_ptr=conv_metadata[2],
        chunk_size=CHUNK,
        seq_idx_p=chunk_seqs,
    )


def decode_metadata():
    """One decode token for each of SLOTS."""
    return Mamba2AttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=len(SLOTS),
        num_decode_tokens=len(SLOTS),
        num_reqs=len(SLOTS),
        has_initial_states_p=None,
        query_start_loc_p=None,
        state_indices_tensor_p=None,
        state_indices_tensor_d=torch.tensor(SLOTS, dtype=torch.int32).view(-1, 1),
        query_start_loc_d=None,
        num_accepted_tokens=None,
        seq_lens=torch.ones(len(SLOTS), dtype=torch.int32),
    )


@pytest.fixture
def mamba2_ssu_backend():
    """Decode runs the SSU dispatch, which the engine sets up for Mamba2 models."""
    spec = MambaSpec(block_size=1, shapes=((1, 1),), dtypes=(torch.bfloat16,))
    group = KVCacheGroup.from_layers({"mixer": MambaManager.layer_config(spec)})
    initialize_mamba_ssu_backend(
        MambaConfig(),
        KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[group]),
    )


@pytest.mark.parametrize("mup", [False, True], ids=["no-mup", "mup"])
@pytest.mark.parametrize("cuda_graph", [False, True], ids=["eager", "cuda-graph"])
def test_fp8_per_slice_forward_with_bf16_z_matches_fused(
    bf16_cuda, default_vllm_config, mamba2_ssu_backend, cuda_graph, mup
):
    """A per-slice FP8 checkpoint with an excluded (BF16) z_proj runs z alone and
    x, B, C and dt as one FP8 GEMM. Through prefill and decode, eager or replayed
    from a CUDA graph, it matches a fused FP8 in_proj whose z rows hold the same
    values, exactly."""
    set_random_seed(0)
    cache_config = CacheConfig()
    fused = wrap(make_mixer(fp8_config([]), cache_config=cache_config))
    split = wrap(make_mixer(fp8_config(["*.z_proj"]), cache_config=cache_config))
    assert split.layer.mixer.in_proj_groups == [("z",), ("x", "B", "C", "dt")]
    rows = ints(sum(SIZES.values()), HIDDEN)
    AutoWeightsLoader(fused).load_weights(fp8_tensors("in_proj", rows))
    z, *rest = rows.split(list(SIZES.values()))
    weights = [("layer.mixer.z_proj.weight", (z * W_SCALE).bfloat16())]
    for name, part in zip(MAMBA2_IN_PROJ_SLICES[1:], rest):
        weights += fp8_tensors(f"{name}_proj", part)
    load_per_slice(split, weights)

    # Conv, SSM, norm and the FP8 out_proj are the same in both mixers.
    shared = dict(fused.layer.mixer.named_parameters())
    with torch.no_grad():
        for name in ("conv1d.weight", "conv1d.bias", "D", "dt_bias", "norm.weight"):
            shared[name].normal_(std=0.5)
        shared["A"].uniform_(-1.5, -0.5)
        shared["out_proj.weight"].copy_(ints(*shared["out_proj.weight"].shape))
        shared["out_proj.weight_scale"].fill_(W_SCALE)
        shared["out_proj.input_scale"].fill_(W_SCALE)
        for name, param in split.layer.mixer.named_parameters():
            if name in shared:
                param.copy_(shared[name])

    lens = [20, 7]
    inputs = [(ints(n, HIDDEN) * IN_SCALE).bfloat16() for n in (sum(lens), 2, 2, 2)]
    mup_vector = torch.rand(1, sum(SIZES.values())) + 0.5 if mup else None
    prefill, decode = prefill_metadata(lens), decode_metadata()
    outputs = []
    for model in (fused, split):
        mixer = model.layer.mixer
        process_weights(mixer)
        mixer.kv_cache = tuple(
            torch.zeros(len(SLOTS) + 1, *shape, dtype=dtype)
            for shape, dtype in zip(
                mixer.get_state_shape(), (torch.bfloat16, torch.float32)
            )
        )

        def run(x, metadata, mixer=mixer):
            with set_forward_context({mixer.prefix: metadata}, default_vllm_config):
                return mixer(x, mup_vector)

        # The first decode step also compiles the kernels a graph records.
        steps = [run(inputs[0], prefill), run(inputs[1], decode)]
        if cuda_graph:
            graph, static_input = torch.cuda.CUDAGraph(), inputs[2].clone()
            with torch.cuda.graph(graph):
                static_output = run(static_input, decode)
            for x in inputs[2:]:
                static_input.copy_(x)
                graph.replay()
                steps.append(static_output.clone())
        else:
            steps += [run(x, decode) for x in inputs[2:]]
        outputs.append(steps)
    for fused_output, split_output in zip(*outputs):
        assert fused_output.abs().amax() > 0
        torch.testing.assert_close(split_output, fused_output, rtol=0, atol=0)


def test_fp8_per_slice_scales_load_into_their_slices(bf16_cuda):
    """Per-slice FP8 tensors with their own weight scales load through the stacked
    mapping into the slices of one group, which rescales them to its max scale."""
    set_random_seed(0)
    model = wrap(make_mixer(fp8_config(["*.z_proj"])))
    scales = dict(zip(MAMBA2_IN_PROJ_SLICES[1:], (2.0**-5, 2.0**-4, 2.0**-7, 2.0**-6)))
    rows = {name: ints(size, HIDDEN) for name, size in SIZES.items()}
    weights = [("layer.mixer.z_proj.weight", (rows["z"] * W_SCALE).bfloat16())]
    for name, scale in scales.items():
        weights += fp8_tensors(f"{name}_proj", rows[name], scale)
    load_per_slice(model, weights)
    mixer = model.layer.mixer
    assert mixer.x_B_C_dt_proj.weight_scale.tolist() == list(scales.values())
    process_weights(mixer)
    x = (ints(3, HIDDEN) * IN_SCALE).bfloat16()
    dequantized = torch.cat(
        [rows[name] * scales.get(name, W_SCALE) for name in MAMBA2_IN_PROJ_SLICES]
    )
    expected = (x.float() @ dequantized.T).bfloat16()
    torch.testing.assert_close(project(mixer, x), expected, rtol=0, atol=0)
