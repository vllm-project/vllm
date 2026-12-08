# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SoloSpec adapter maps onto the linear layers of a Nemotron-H target, and
an adapted layer computes what the layer with merged weights computes."""

import json
import math

import pytest
import safetensors.torch
import torch
from transformers import NemotronHConfig

from tests.models.utils import check_logprobs_close
from vllm import SamplingParams
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8Config
from vllm.model_executor.layers.quantization.online.nvfp4 import _quantize_nvfp4
from vllm.models.nemotron_h.common.model import NemotronHForCausalLM
from vllm.models.nemotron_h.common.solospec_draft import (
    NemotronHDraftModel,
    adapter_targets,
    kept_layers,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.metrics.reader import Counter
from vllm.v1.worker.gpu.spec_decode.solospec.config import SETTINGS_FILE
from vllm.v1.worker.gpu.spec_decode.solospec.lora import (
    LoRAFactors,
    LoRALinear,
    SoloSpecLoRA,
)

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")

# NVIDIA-Nemotron-3.5-Lightning-30B-A3B, with a Mamba, an attention and a MoE
# layer, and its adapter's rank and alpha.
LIGHTNING = dict(
    hidden_size=2688,
    mamba_num_heads=64,
    mamba_head_dim=64,
    n_groups=8,
    ssm_state_size=128,
    conv_kernel=4,
    num_attention_heads=32,
    num_key_value_heads=2,
    head_dim=128,
    n_routed_experts=128,
    num_experts_per_tok=6,
    moe_intermediate_size=1856,
    moe_shared_expert_intermediate_size=3712,
    routed_scaling_factor=2.5,
    hybrid_override_pattern="M*E",
)
RANK, ALPHA = 512, 1024


@pytest.fixture
def vllm_config(dist_init, tmp_path_factory):
    """The current config of a BF16 Nemotron-H target with LIGHTNING's sizes."""
    path = tmp_path_factory.mktemp("target")
    NemotronHConfig(
        architectures=["NemotronHForCausalLM"], **LIGHTNING
    ).save_pretrained(path)
    config = VllmConfig(
        model_config=ModelConfig(model=str(path), dtype="bfloat16", max_model_len=1024)
    )
    with set_current_vllm_config(config):
        yield config


@pytest.fixture
def target(vllm_config):
    """The target's language model on the GPU, without weights."""
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        return NemotronHForCausalLM(vllm_config=vllm_config)


def _hf_sizes(
    config: NemotronHConfig, prefix: str = "model"
) -> dict[str, tuple[int, int]]:
    """(input size, output size) of the modules that an adapter can update, as
    the Hugging Face model names and sizes them, in layers 0 (Mamba) and 1
    (attention). Its in_proj computes the gate, x, B, C and dt, in that order.
    Older checkpoints name the decoder `backbone` instead of `model`."""
    hidden = config.hidden_size
    inner = config.mamba_num_heads * config.mamba_head_dim
    conv_dim = inner + 2 * config.n_groups * config.ssm_state_size
    q = config.num_attention_heads * config.head_dim
    kv = config.num_key_value_heads * config.head_dim
    return {
        f"{prefix}.layers.0.mixer.in_proj": (
            hidden,
            inner + conv_dim + config.mamba_num_heads,
        ),
        f"{prefix}.layers.0.mixer.out_proj": (inner, hidden),
        f"{prefix}.layers.1.mixer.q_proj": (hidden, q),
        f"{prefix}.layers.1.mixer.k_proj": (hidden, kv),
        f"{prefix}.layers.1.mixer.v_proj": (hidden, kv),
        f"{prefix}.layers.1.mixer.o_proj": (q, hidden),
    }


def _write_adapter(
    path, sizes: dict[str, tuple[int, int]], **config
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """A PEFT adapter folder with random factors (A, B) for these modules, and
    these extra settings."""
    factors = {
        name: (0.02 * torch.randn(RANK, n_in), 0.02 * torch.randn(n_out, RANK))
        for name, (n_in, n_out) in sizes.items()
    }
    config.update(r=RANK, lora_alpha=ALPHA, target_modules=".*")
    (path / "adapter_config.json").write_text(json.dumps(config))
    safetensors.torch.save_file(
        {
            f"base_model.model.{name}.lora_{part}.weight": tensor
            for name, pair in factors.items()
            for part, tensor in zip("AB", pair)
        },
        path / "adapter_model.safetensors",
    )
    return factors


def _load(path, target) -> SoloSpecLoRA:
    """The adapter in `path` for `target`, in BF16."""
    targets = adapter_targets(target.config.hybrid_override_pattern)
    return SoloSpecLoRA(str(path), target, targets, torch.bfloat16)


@torch.inference_mode()
def test_adapter_maps_onto_the_target_layers(target, tmp_path):
    """q, k and v update their slices of qkv_proj, the other modules their own
    layer, with B scaled by alpha / r, also with an alpha of its own (the
    pattern names the module as the adapter does). The draft model keeps the
    factors of its layers as buffers outside its state dict. An adapted layer
    is a copy of the target's layer with the target's other modules; the
    target stays unchanged, and a MoE layer runs as it is."""
    in_proj = "backbone.layers.0.mixer.in_proj"
    factors = _write_adapter(
        tmp_path, _hf_sizes(target.config, "backbone"), alpha_pattern={in_proj: 64}
    )
    lora = _load(tmp_path, target)

    q = target.config.num_attention_heads * target.config.head_dim
    kv = target.config.num_key_value_heads * target.config.head_dim
    expected = {
        "model.layers.0.mixer.in_proj": [(in_proj, 0)],
        "model.layers.0.mixer.out_proj": [("backbone.layers.0.mixer.out_proj", 0)],
        "model.layers.1.mixer.qkv_proj": [
            ("backbone.layers.1.mixer.q_proj", 0),
            ("backbone.layers.1.mixer.k_proj", q),
            ("backbone.layers.1.mixer.v_proj", q + kv),
        ],
        "model.layers.1.mixer.o_proj": [("backbone.layers.1.mixer.o_proj", 0)],
    }
    assert lora.factors.keys() == expected.keys()
    for layer_name, modules in expected.items():
        for factor, (name, offset) in zip(
            lora.factors[layer_name], modules, strict=True
        ):
            lora_a, lora_b = factors[name]
            scale = (64 if name == in_proj else ALPHA) / RANK
            assert factor.offset == offset
            assert torch.equal(factor.lora_a, lora_a.bfloat16())
            assert torch.equal(factor.lora_b, (scale * lora_b).bfloat16())

    assert kept_layers(3, ["model.layers.1"]) == [0, 2]
    with pytest.raises(ValueError, match="every decoder layer"):
        kept_layers(1, ["model.layers.0"])
    draft = NemotronHDraftModel(target, lora, kept_layers(3, []))
    layers = target.model.layers
    assert draft.layers[2] is layers[2]
    assert draft.layers[0] is not layers[0]
    assert draft.layers[0].norm is layers[0].norm
    assert draft.layers[0].mixer.out_proj.linear is layers[0].mixer.out_proj
    assert draft.layers[0].mixer.in_proj.linear is layers[0].mixer.in_proj
    assert draft.layers[1].mixer.attn is layers[1].mixer.attn
    assert not any(isinstance(m, LoRALinear) for m in target.modules())
    lora_buffers = {
        name: buffer for name, buffer in draft.named_buffers() if "lora" in name
    }
    assert lora_buffers.keys() == {
        "layers.0.mixer.in_proj.lora_a",
        "layers.0.mixer.in_proj.lora_b_0",
        "layers.0.mixer.out_proj.lora_a",
        "layers.0.mixer.out_proj.lora_b_0",
        "layers.1.mixer.qkv_proj.lora_a",
        "layers.1.mixer.qkv_proj.lora_b_0",
        "layers.1.mixer.qkv_proj.lora_b_1",
        "layers.1.mixer.qkv_proj.lora_b_2",
        "layers.1.mixer.o_proj.lora_a",
        "layers.1.mixer.o_proj.lora_b_0",
    }
    assert all(buffer.is_cuda for buffer in lora_buffers.values())
    assert not any("lora" in name for name in draft.state_dict())


@torch.inference_mode()
@pytest.mark.parametrize(
    "refused, error",
    [
        # A module of another layer type.
        (["model.layers.0.mixer.q_proj"], "cannot apply the adapter"),
        # Modules of MoE layers, which vLLM's LoRA loader refuses by name.
        (
            [
                "model.layers.2.mixer.gate",
                "model.layers.2.mixer.shared_experts.up_proj",
                "model.layers.2.mixer.experts.0.up_proj",
            ],
            "expected target modules",
        ),
    ],
)
def test_adapter_for_other_modules_is_refused(target, tmp_path, refused, error):
    """One error names every module that SoloSpec cannot update."""
    config = target.config
    hidden = config.hidden_size
    sizes = _hf_sizes(config)
    other_sizes = {
        "model.layers.0.mixer.q_proj": sizes["model.layers.1.mixer.q_proj"],
        "model.layers.2.mixer.gate": (hidden, config.n_routed_experts),
        "model.layers.2.mixer.shared_experts.up_proj": (
            hidden,
            config.moe_shared_expert_intermediate_size,
        ),
        "model.layers.2.mixer.experts.0.up_proj": (
            hidden,
            config.moe_intermediate_size,
        ),
    }
    supported = "model.layers.0.mixer.out_proj"
    _write_adapter(
        tmp_path,
        {supported: sizes[supported], **{name: other_sizes[name] for name in refused}},
    )
    with pytest.raises(ValueError, match=error) as excinfo:
        _load(tmp_path, target)
    assert all(name in str(excinfo.value) for name in refused)
    assert supported not in str(excinfo.value)


@torch.inference_mode()
def test_adapter_with_saved_embeddings_is_refused(target, tmp_path):
    """SoloSpec refuses saved embedding weights, which vLLM's LoRA loader
    skips, rather than apply only the factors."""
    supported = "model.layers.0.mixer.out_proj"
    _write_adapter(tmp_path, {supported: _hf_sizes(target.config)[supported]})
    path = tmp_path / "adapter_model.safetensors"
    tensors = safetensors.torch.load_file(path)
    name = "base_model.model.model.embed_tokens.base_layer.weight"
    tensors[name] = torch.zeros(4, target.config.hidden_size)
    safetensors.torch.save_file(tensors, path)
    with pytest.raises(ValueError, match="LoRA factors") as excinfo:
        _load(tmp_path, target)
    assert name in str(excinfo.value)


@torch.inference_mode()
@pytest.mark.parametrize(
    "layer_name",
    [
        "model.layers.0.mixer.in_proj",
        "model.layers.0.mixer.out_proj",
        "model.layers.1.mixer.qkv_proj",
        "model.layers.1.mixer.o_proj",
    ],
)
def test_adapted_layer_equals_merged_weights(target, tmp_path, layer_name):
    """An adapted layer computes what the layer computes with the merged
    weights W + (alpha / r) B A in the Hugging Face layout, loaded by the
    layer's own weight loader. For in_proj this shows that its output columns
    are in the order that the adapter was trained on."""
    torch.manual_seed(0)
    sizes = _hf_sizes(target.config)
    factors = _write_adapter(tmp_path, sizes)
    lora = _load(tmp_path, target)
    layer = target.get_submodule(layer_name)
    parent, leaf = layer_name.rsplit(".", 1)
    # The checkpoint's q, k and v load into the shards "q", "k" and "v".
    shards: dict[str, tuple[str, ...]] = {
        "q_proj": ("q",),
        "k_proj": ("k",),
        "v_proj": ("v",),
    }
    if leaf != "qkv_proj":
        shards = {leaf: ()}
    weights = {
        f"{parent}.{name}": 0.02 * torch.randn(sizes[f"{parent}.{name}"][::-1])
        for name in shards
    }

    def load(merged: bool) -> None:
        for name, weight in weights.items():
            lora_a, lora_b = (f.cuda() for f in factors[name])
            weight = weight.cuda()
            if merged:
                weight += ALPHA / RANK * lora_b @ lora_a
            shard = shards[name.rsplit(".", 1)[1]]
            layer.weight.weight_loader(layer.weight, weight.bfloat16(), *shard)

    x = torch.randn(48, layer.input_size_per_partition, device="cuda").bfloat16()
    load(merged=False)
    adapted, _ = LoRALinear(layer, lora.factors[layer_name])(x)
    load(merged=True)
    merged = x.float() @ layer.weight.float().T
    # BF16 rounds the layer's product, the adapter's two products and their
    # sum, in a reduction order of the GEMM's choice: a few units in the last
    # place of the largest output (2^-8 of it per unit). A wrong column order
    # moves outputs by the size of the update, far more.
    atol = 2**-5 * merged.abs().max().item()
    torch.testing.assert_close(adapted.float(), merged, rtol=0, atol=atol)


@pytest.mark.skipif(
    not current_platform.has_device_capability(89),
    reason="FP8 linear layers need compute capability 8.9.",
)
@torch.inference_mode()
def test_adapted_fp8_layer_keeps_its_own_product(vllm_config):
    """An adapted FP8 layer keeps its FP8 weight and kernel: the update adds
    (alpha / r) (x Aᵀ) Bᵀ of the plain BF16 input to the layer's own output."""
    torch.manual_seed(0)
    config = vllm_config.model_config.hf_config
    inner = config.mamba_num_heads * config.mamba_head_dim
    hidden = config.hidden_size
    quant_config = ModelOptFp8Config(
        quant_method="FP8",
        is_checkpoint_fp8_serialized=True,
        kv_cache_quant_method=None,
        exclude_modules=[],
    )
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        layer = RowParallelLinear(inner, hidden, bias=False, quant_config=quant_config)
        layer.weight.data.copy_(torch.randn(layer.weight.shape).clamp(-4, 4))
        layer.weight_scale.data.fill_(0.01)
        layer.input_scale.data.fill_(0.02)
    layer.quant_method.process_weights_after_loading(layer)
    lora_a = 0.02 * torch.randn(RANK, inner, device="cuda")
    lora_b = 0.02 * torch.randn(hidden, RANK, device="cuda")
    factors = LoRAFactors(lora_a.bfloat16(), (ALPHA / RANK * lora_b).bfloat16(), 0)

    x = torch.randn(48, inner, device="cuda").bfloat16()
    own = layer(x)[0]
    adapted, _ = LoRALinear(layer, [factors])(x)
    assert layer.weight.dtype == torch.float8_e4m3fn
    update = x.float() @ factors.lora_a.float().T @ factors.lora_b.float().T
    torch.testing.assert_close(
        adapted.float() - own.float(), update, rtol=1.6e-2, atol=3e-2
    )


# The magnitudes of the E2M1 (FP4) codes 0 to 7.
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _nvfp4_values(weight: torch.Tensor) -> torch.Tensor:
    """The values that NVFP4 stores for `weight` (outputs x inputs): each is
    the nearest code times its stored group scale."""
    codes, scales, global_scale = _quantize_nvfp4(weight, weight.abs().amax())
    n = codes.shape[0]
    pairs = torch.stack([codes & 15, codes >> 4], dim=-1).view(n, -1).long()
    grid = torch.tensor(_E2M1, device=codes.device)
    values = grid[pairs & 7] * (1 - 2 * (pairs >> 3)).float()
    group_scales = (scales.float() * global_scale)[..., None]
    groups = weight.float().view(n, -1, 16)
    # Nearest code: no other value of the group's grid is closer.
    nearest = (groups[..., None].abs() - grid * group_scales[..., None]).abs()
    error = (values.view(n, -1, 16) * group_scales - groups).abs()
    assert (error <= nearest.amin(-1) * (1 + 1e-6) + 1e-30).all()
    return (values.view(n, -1, 16) * group_scales).view(n, -1)


@torch.inference_mode()
def test_nvfp4_factors_add_the_update_of_their_codes(vllm_config):
    """With `nvfp4`, the factors take about a quarter of their BF16 bytes and
    the update is the sum of (x Âᵀ) B̂ᵀ over the modules, with Â and B̂ the
    NVFP4 values of each module's A and B, A scaled up by a power of 2 towards
    the largest A so that the stacked A shares one global scale, and B scaled
    down by the same power: the codes' layout is the one Marlin reads, and a
    module with small A values keeps its update."""
    torch.manual_seed(0)
    config = vllm_config.model_config.hf_config
    inner, hidden = config.mamba_num_heads * config.mamba_head_dim, config.hidden_size
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        layer = RowParallelLinear(inner, hidden, bias=False)
        layer.weight.data.copy_(0.02 * torch.randn(layer.weight.shape))
    half = hidden // 2
    # Two modules on the two halves of the output; the second has an A 2^-20
    # times smaller and a B 2^20 times larger.
    factors = [
        LoRAFactors(
            (0.02 * torch.randn(RANK, inner, device="cuda") * a_scale).bfloat16(),
            (0.04 * torch.randn(half, RANK, device="cuda") / a_scale).bfloat16(),
            i * half,
        )
        for i, a_scale in enumerate((1.0, 2.0**-20))
    ]

    adapted_layer = LoRALinear(layer, factors, nvfp4=True)
    adapter_bytes = sum(
        t.nbytes
        for name, t in [
            *adapted_layer.named_parameters(),
            *adapted_layer.named_buffers(),
        ]
        if not name.startswith("linear.")
    )
    bf16_bytes = sum(f.lora_a.nbytes + f.lora_b.nbytes for f in factors)
    assert adapter_bytes < 0.3 * bf16_bytes

    x = torch.randn(12, inner, device="cuda").bfloat16()
    expected = layer(x)[0].float()
    peaks = [f.lora_a.abs().amax().item() for f in factors]
    ups = [2.0 ** math.floor(math.log2(max(peaks) / p)) for p in peaks]
    assert ups[0] == 1 and ups[1] >= 2.0**19
    stacked_a = torch.cat([f.lora_a * up for f, up in zip(factors, ups)])
    for f, up, a in zip(factors, ups, _nvfp4_values(stacked_a).split(RANK)):
        b = _nvfp4_values(f.lora_b) / up
        update = (x.float() @ a.T).bfloat16().float() @ b.T
        expected[:, f.offset : f.offset + half] += update
    # BF16 rounds the layer's output and the two products; wrong code, scale
    # or column layouts move outputs by the size of the update, which is as
    # large as the layer's own output here.
    atol = 2**-6 * expected.abs().max().item()
    adapted, _ = adapted_layer(x)
    torch.testing.assert_close(adapted.float(), expected, rtol=0, atol=atol)


@pytest.mark.skipif(
    not (
        current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability_family(120)
    ),
    reason="SoloSpec's draft block needs a FULL CUDA graph of non-causal "
    "attention, which FlashInfer has on compute capability 10.x and 12.x.",
)
def test_greedy_output_is_the_same_with_and_without_solospec(vllm_runner, tmp_path):
    """End to end, on a target with LIGHTNING's sizes and dummy weights: the
    engine builds the SoloSpec speculator from a random adapter and drafts in
    the decode steps, and greedy decoding gives the tokens that the target
    gives alone, up to near-ties between a decode and a verification batch."""
    torch.manual_seed(0)
    model, adapter = tmp_path / "target", tmp_path / "adapter"
    adapter.mkdir()
    config = NemotronHConfig(architectures=["NemotronHForCausalLM"], **LIGHTNING)
    config.save_pretrained(model)
    _write_adapter(adapter, _hf_sizes(config))
    (adapter / SETTINGS_FILE).write_text(json.dumps({"mask_token_id": 3}))
    solospec = {
        "method": "solospec",
        "num_speculative_tokens": 3,
        "speculator_options": {"adapter_path": str(adapter)},
    }
    # Two prompts of 24 and 40 tokens, each with 24 new tokens.
    prompts = [list(range(100, 124)), list(range(5000, 5040))]
    params = SamplingParams(temperature=0.0, max_tokens=24, ignore_eos=True, logprobs=5)
    outputs, num_drafts = [], 0
    for speculative_config in (None, solospec):
        with vllm_runner(
            str(model),
            load_format="dummy",
            skip_tokenizer_init=True,
            dtype="bfloat16",
            max_model_len=128,
            max_num_seqs=2,
            max_num_batched_tokens=128,
            enable_prefix_caching=False,
            speculative_config=speculative_config,
            compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8]},
            disable_log_stats=False,
        ) as runner:
            outputs.append(runner.generate_w_logprobs(prompts, params))
            num_drafts = sum(
                metric.value
                for metric in runner.llm.get_metrics()
                if isinstance(metric, Counter)
                and metric.name == "vllm:spec_decode_num_drafts"
            )
    assert num_drafts > 0
    for run in outputs:
        assert [len(ids) for ids, _, _ in run] == [24, 24]
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="target",
        name_1="solospec",
    )
