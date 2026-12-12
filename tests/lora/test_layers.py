# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from compressed_tensors.quantization import QuantizationArgs

from vllm.config.lora import LoRAConfig
from vllm.lora.layers import (
    BaseLayerWithLoRA,
    ColumnParallelLinearWithLoRA,
    ColumnParallelLinearWithShardedLoRA,
    LogitsProcessorWithLoRA,
    LoRAMapping,
    MergedColumnParallelLinearVariableSliceWithLoRA,
    MergedColumnParallelLinearWithLoRA,
    MergedColumnParallelLinearWithShardedLoRA,
    MergedQKVParallelLinearWithLoRA,
    MergedQKVParallelLinearWithShardedLoRA,
    MLAKVBProjWithLoRA,
    MLAKVBProjWithShardedLoRA,
    QKVParallelLinearWithLoRA,
    QKVParallelLinearWithShardedLoRA,
    ReplicatedLinearWithLoRA,
    RowParallelLinearWithLoRA,
    RowParallelLinearWithShardedLoRA,
    VocabParallelEmbeddingWithLoRA,
)
from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA
from vllm.lora.layers.fused_moe import FusedMoEWithLoRA
from vllm.lora.lora_weights import LoRALayerWeights, PackedLoRALayerWeights
from vllm.lora.punica_wrapper import get_punica_wrapper
from vllm.lora.utils import from_layer
from vllm.model_executor.layers.fused_moe.fused_moe_modular_method import (
    FusedMoEModularMethod,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    get_input_quant_key,
)
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_embedding import (  # noqa: E501
    CompressedTensorsEmbeddingWNA16Int,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_masked_input_and_mask,
)
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.models.deepseek_v2 import DeepSeekV2FusedQkvAProjLinear
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

from .utils import DummyLoRAManager

TOLERANCES = {
    torch.float16: (5e-3, 5e-3),
    torch.float32: (5e-3, 5e-3),
    torch.bfloat16: (3e-2, 2e-2),
}


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA LoRA projection")
@pytest.mark.parametrize("is_query", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 7])
@pytest.mark.parametrize("fully_sharded", [False, True])
def test_mla_absorbed_projection_applies_updated_adapters(
    default_vllm_config, dist_init, is_query, num_tokens, fully_sharded
):
    """Cached MLA projections must track adapters, including a decode prefix."""
    torch.manual_seed(53)
    heads, latent, key_dim, value_dim, rank = 2, 32, 16, 16, 8
    config = LoRAConfig(
        max_loras=2,
        max_lora_rank=rank,
        lora_dtype=torch.bfloat16,
        fully_sharded_loras=fully_sharded,
    )
    with torch.device("cuda"), torch.inference_mode():
        base = ColumnParallelLinear(
            latent,
            heads * (key_dim + value_dim),
            bias=False,
            params_dtype=torch.bfloat16,
        )
        base.weight.copy_(torch.randn_like(base.weight) / latent**0.5)
        base.is_mla_kv_b_proj = True  # as MLAAttention marks it
        layer = from_layer(base, 2, config, [])
        assert type(layer) is (
            MLAKVBProjWithShardedLoRA if fully_sharded else MLAKVBProjWithLoRA
        )
        punica = get_punica_wrapper(7, 7, base.weight.device, lora_config=config)
        layer.set_mapping(punica)
        ids = [2, 0, 1, 2, 1, 0, 2]
        punica.update_metadata(LoRAMapping(ids, [1], is_prefill=True), [1, 2], 3, 128)
        w = base.weight.view(heads, key_dim + value_dim, latent)
        x = torch.randn(
            heads, num_tokens, key_dim if is_query else latent, dtype=torch.bfloat16
        )
        baseline = torch.bmm(
            x, w[:, :key_dim] if is_query else w[:, key_dim:].transpose(1, 2)
        )
        active_ids = torch.tensor(ids[:num_tokens])

        def project():
            actual = baseline.transpose(0, 1).clone()
            layer.apply_mla_absorbed_kv_b_lora(
                x, actual, qk_nope_head_dim=key_dim, is_query=is_query
            )
            return actual

        project()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = project()
        for _ in range(2):
            expected = baseline.transpose(0, 1).clone()
            for slot in range(2):
                a = torch.randn(rank, latent, dtype=torch.bfloat16) / 8
                b = (
                    torch.randn(
                        heads * (key_dim + value_dim), rank, dtype=torch.bfloat16
                    )
                    / 8
                )
                layer.set_lora(slot, a, b)
                delta_w = (b.float() @ a.float()).view(
                    heads, key_dim + value_dim, latent
                )
                delta = torch.bmm(
                    x.float(),
                    delta_w[:, :key_dim]
                    if is_query
                    else delta_w[:, key_dim:].transpose(1, 2),
                ).transpose(0, 1)
                mask = active_ids == slot + 1
                expected[mask] += delta[mask].to(expected.dtype)
            graph.replay()
            torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
            inactive = active_ids == 0
            torch.testing.assert_close(
                actual[inactive], baseline.transpose(0, 1)[inactive], rtol=0, atol=0
            )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA LoRA projection")
def test_indexer_gate_applies_lora_with_fp32_base(default_vllm_config, dist_init):
    """Indexer `k` and gate adapters must apply without rounding the gate's
    base to BF16."""
    from vllm.lora.layers import Glm5NextIndexerWkWeightsWithLoRA
    from vllm.models.glm5next.common.attention import Glm5NextIndexerWkWeightsLinear

    torch.manual_seed(53)
    tokens, columns, heads, dim, rank = 7, 32, 32, 128, 8
    config = LoRAConfig(max_loras=2, max_lora_rank=rank, lora_dtype=torch.bfloat16)
    with torch.device("cuda"), torch.inference_mode():
        base = Glm5NextIndexerWkWeightsLinear(
            columns,
            [dim, heads],
            bias=False,
            disable_tp=True,
            params_dtype=torch.bfloat16,
        )
        base.weight.copy_(torch.randn_like(base.weight) / columns**0.5)
        base.process_weights_after_loading()
        assert base._gate_weight_fp32 is not None
        gate_ptr = base._gate_weight_fp32.data_ptr()
        x = torch.randn(tokens, columns, dtype=torch.bfloat16)

        layer = from_layer(base, 2, config, ["wk", "weights_proj"])
        assert isinstance(layer, Glm5NextIndexerWkWeightsWithLoRA)
        punica = get_punica_wrapper(
            tokens, tokens, base.weight.device, lora_config=config
        )
        layer.set_mapping(punica)
        ids = [2, 0, 1, 2, 1, 0, 2]
        punica.update_metadata(LoRAMapping(ids, [1], is_prefill=True), [1, 2], 3, 128)
        inactive = torch.tensor(ids) == 0
        for _ in range(2):
            weight = torch.randn_like(base.weight) / columns**0.5
            base.weight.weight_loader(base.weight, weight)
            layer.process_weights_after_loading()
            assert base._gate_weight_fp32.data_ptr() == gate_ptr
            base_k, base_gate = base(x)
            assert base_gate.dtype == torch.float32
            torch.testing.assert_close(
                base_gate,
                F.linear(x.float(), weight[dim:].float()),
                rtol=0,
                atol=0,
            )
            expected_k, expected_gate = base_k.clone(), base_gate.clone()
            for slot in range(2):
                a = [
                    torch.randn(rank, columns, dtype=torch.bfloat16) / 8
                    for _ in range(2)
                ]
                b = [
                    torch.randn(size, rank, dtype=torch.bfloat16) / 8
                    for size in (dim, heads)
                ]
                layer.set_lora(slot, a, b)
                mask = torch.tensor(ids) == slot + 1
                expected_k[mask] += F.linear(F.linear(x, a[0]), b[0])[mask]
                expected_gate[mask] += F.linear(F.linear(x, a[1]), b[1]).float()[mask]
            k, gate = layer(x)
            assert gate.dtype == torch.float32
            torch.testing.assert_close(k, expected_k, rtol=0.02, atol=0.02)
            torch.testing.assert_close(gate, expected_gate, rtol=0.02, atol=0.002)
            torch.testing.assert_close(k[inactive], base_k[inactive], rtol=0, atol=0)
            torch.testing.assert_close(
                gate[inactive], base_gate[inactive], rtol=0, atol=0
            )


def test_lora_linear_requires_unquantized_input() -> None:
    layer = RowParallelLinearWithLoRA.__new__(RowParallelLinearWithLoRA)
    layer._input_quant_key = object()
    assert get_input_quant_key(layer) is None


pytestmark = [
    pytest.mark.skipif(
        not (
            current_platform.is_cuda_alike()
            or current_platform.is_cpu()
            or current_platform.is_xpu()
        ),
        reason="Backend not supported",
    ),
    # Tests here either take dist_init, which tears the distributed environment
    # down itself, or never build one, so the global cleanup only repeats it.
    pytest.mark.skip_global_cleanup,
]

DEVICE_TYPE = current_platform.device_type
DEVICES = (
    [
        f"{DEVICE_TYPE}:{i}"
        for i in range(1 if torch.accelerator.device_count() == 1 else 2)
    ]
    if (current_platform.is_cuda_alike() or current_platform.is_xpu())
    else ["cpu"]
)

# prefill stage(True) or decode stage(False)
STAGES = [True, False]

NUM_RANDOM_SEEDS = 2

VOCAB_PARALLEL_EMBEDDING_TEST_NUM_RANDOM_SEEDS = 2


def test_base_layer_with_lora_delegates_load_weights():
    class BaseLayer(torch.nn.Module):
        def load_weights(self, weights):
            self.loaded_weights = list(weights)
            return {"weight"}

    base_layer = BaseLayer()
    layer = BaseLayerWithLoRA()
    layer.base_layer = base_layer
    weights = [("weight", torch.ones(1))]

    assert layer.load_weights(weights) == {"weight"}
    assert base_layer.loaded_weights == weights


def test_moe_lora_reload_processes_routed_experts_once(default_vllm_config):
    """The wrapper forwards the experts' `quant_method`, so a post-load pass
    over a LoRA model reaches it twice; only the experts must be processed."""
    processed: list[torch.nn.Module] = []
    old_method = SimpleNamespace(
        moe_quant_config=None,
        moe_kernel=None,
        process_weights_after_loading=processed.append,
    )
    method = FusedMoEModularMethod(old_method, SimpleNamespace(moe_config=None))
    routed_experts = torch.nn.Module()
    routed_experts.quant_method = method
    runner = torch.nn.Module()
    runner.routed_experts = routed_experts
    runner._quant_method = method
    layer = FusedMoEWithLoRA.__new__(FusedMoEWithLoRA)
    torch.nn.Module.__init__(layer)
    layer.base_layer = runner
    model_config = SimpleNamespace(
        word_embeddings_untied_by_checkpoint=False, quantization=None
    )

    process_weights_after_loading(layer, model_config, torch.device("cpu"))

    assert processed == [routed_experts]


@pytest.fixture(autouse=True)
def clean_cache_reset_device(reset_default_device):
    # Release any memory we might be holding on to. CI runs OOMs otherwise.
    from vllm.lora.ops.triton_ops.utils import _LORA_A_PTR_DICT, _LORA_B_PTR_DICT

    _LORA_B_PTR_DICT.clear()
    _LORA_A_PTR_DICT.clear()

    yield


@pytest.fixture(autouse=True)
def skip_cuda_with_stage_false(request):
    """On cuda-like platforms, we use the same kernels for prefill and decode
    stage, and 'stage' is generally ignored, so we only need to test once.
    """
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        try:
            if hasattr(request.node, "callspec") and hasattr(
                request.node.callspec, "params"
            ):
                params = request.node.callspec.params
                if "stage" in params and params["stage"] is False:
                    pytest.skip("Skip test when stage=False")
        except Exception:
            pass
    yield


def get_random_id_to_index(
    num_loras: int, num_slots: int, log: bool = True
) -> list[int | None]:
    """Creates a random lora_id_to_index mapping.

    Args:
        num_loras: The number of active loras in the mapping.
        num_slots: The number of slots in the mapping. Must be larger
            than num_loras.
        log: Whether to log the output.

    """
    if num_loras > num_slots:
        raise ValueError(
            f"num_loras is higher than num_slots: {num_loras} > {num_slots}. "
            "num_loras must be less than or equal to num_slots."
        )

    slots: list[int | None] = [None] * num_slots
    random_slot_selections = (torch.randperm(num_slots)[:num_loras]).tolist()
    for lora_id, slot_idx in enumerate(random_slot_selections, start=1):
        slots[slot_idx] = lora_id

    if log:
        print(f"Created lora_id_to_index mapping: {slots}.")

    return slots


def populate_loras(
    id_to_index: list[int | None],
    layer: BaseLayerWithLoRA,
    layer_weights: torch.Tensor,
    repeats: int = 1,
) -> tuple[dict[int, LoRALayerWeights], dict[int, list[LoRALayerWeights]]]:
    """This method populates the lora layers with lora weights.

    Args:
        id_to_index: a list of lora ids. The index of the lora id
            represents which memory slot the lora matrices are
            stored in. A None value indicates a free slot.
        layer: the LoRAlayer to populate.
        layer_weights: the PyTorch tensor containing the layer's
            weights.
        repeats: must only be set for column parallel packed
            layers. Indicates the number of loras to compose
            together to create a single lora layer.

    """
    # Dictionary that maps the lora ID to the
    # corresponding lora weights.
    lora_dict: dict[int, LoRALayerWeights] = dict()

    # Dictionary that maps the lora ID to the
    # corresponding subloras.
    sublora_dict: dict[int, list[LoRALayerWeights]] = dict()

    for slot_idx, lora_id in enumerate(id_to_index):
        if lora_id is not None:
            subloras: list[LoRALayerWeights] = []
            sublora_len = layer_weights.shape[0] // repeats
            for i in range(repeats):
                sublora = DummyLoRAManager(layer_weights.device).init_random_lora(
                    module_name=f"fake_{i}",
                    weight=layer_weights,
                )
                sublora.lora_b = sublora.lora_b[
                    (sublora_len * i) : (sublora_len * (i + 1)), :
                ]
                sublora.optimize()
                subloras.append(sublora)

            lora = PackedLoRALayerWeights.pack(subloras) if repeats > 1 else subloras[0]

            layer.set_lora(
                slot_idx,
                lora_a=lora.lora_a,
                lora_b=lora.lora_b,
            )

            lora_dict[lora_id] = lora
            sublora_dict[lora_id] = subloras

    return lora_dict, sublora_dict


def create_random_inputs(
    active_lora_ids: list[int],
    num_inputs: int,
    input_size: tuple[int, ...],
    input_range: tuple[float, float],
    input_type: torch.dtype = torch.int,
    device: torch.device = DEVICE_TYPE,
) -> tuple[list[torch.Tensor], list[int], list[int]]:
    """Creates random inputs.

    Args:
        active_lora_ids: lora IDs of active lora weights.
        num_inputs: the number of inputs to create.
        input_size: the size of each individual input.
        input_range: the range of values to include in the input.
            input_range[0] <= possible input values < input_range[1]
        input_type: the type of values in the input.

    """
    low, high = input_range

    inputs: list[torch.Tensor] = []
    index_mapping: list[int] = []
    prompt_mapping: list[int] = []

    for _ in range(num_inputs):
        if input_type == torch.int:
            inputs.append(
                torch.randint(
                    low=int(low), high=int(high), size=input_size, device=device
                )
            )
        else:
            inputs.append(
                torch.rand(size=input_size, dtype=input_type, device=device) * high
                + low
            )

        lora_id = random.choice(active_lora_ids)
        index_mapping += [lora_id] * input_size[0]
        prompt_mapping += [lora_id]

    return inputs, index_mapping, prompt_mapping


def check_punica_wrapper(punica_wrapper) -> bool:
    if current_platform.is_cuda_alike():
        from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU

        return type(punica_wrapper) is PunicaWrapperGPU
    elif current_platform.is_cpu():
        from vllm.lora.punica_wrapper.punica_cpu import PunicaWrapperCPU

        return type(punica_wrapper) is PunicaWrapperCPU
    elif current_platform.is_xpu():
        from vllm.lora.punica_wrapper.punica_xpu import PunicaWrapperXPU

        return type(punica_wrapper) is PunicaWrapperXPU
    else:
        return False


class _ScaledVocabParallelEmbedding(VocabParallelEmbedding):
    """Scales its lookup, like a Transformers `*ScaledWordEmbedding`."""

    def __init__(self, *args, embed_scale: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.embed_scale = embed_scale

    def forward(self, input_):
        return super().forward(input_) * self.embed_scale


@torch.inference_mode()
@pytest.mark.parametrize("num_loras", [1, 2, 4])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize(
    "vocab_size, embed_scale, packed",
    [
        (vocab_size, embed_scale, False)
        for vocab_size in (2, 512, 32000, 64000, 128000)
        for embed_scale in (None, 16.0)
    ]
    + (
        [pytest.param(512, None, True, id="packed_int4")]
        if current_platform.is_cuda_alike() or current_platform.is_xpu()
        else []
    ),
)
def test_embeddings(
    default_vllm_config,
    dist_init,
    num_loras,
    device,
    vocab_size,
    stage,
    embed_scale,
    packed,
) -> None:
    # For multi-GPU testing of Triton kernel, we must explicitly set the CUDA
    # device, see: https://github.com/triton-lang/triton/issues/2925
    # Same below.
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    torch.set_default_device(device)
    max_loras = 8
    lora_config = LoRAConfig(
        max_loras=max_loras, max_lora_rank=8, lora_dtype=torch.float16
    )
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)
    assert check_punica_wrapper(punica_wrapper)

    def create_random_embedding_layer():
        if packed:
            quant_method = CompressedTensorsEmbeddingWNA16Int(
                QuantizationArgs(
                    num_bits=4, type="int", symmetric=True, strategy="channel"
                )
            )
            embedding = VocabParallelEmbedding(
                vocab_size, 256, quant_method=quant_method
            )
            codes = torch.randint(-8, 8, (vocab_size, 256), dtype=torch.int8)
            scales = torch.rand_like(embedding.weight_scale)
            for name, value in (
                ("weight_packed", pack_to_int32(codes, 4)),
                ("weight_scale", scales),
                ("weight_shape", torch.tensor(codes.shape)),
            ):
                embedding.weight_loader(getattr(embedding, name), value)
            reference = torch.nn.Embedding.from_pretrained(
                (codes.float() * scales.float()).to(scales.dtype)
            )
        elif embed_scale is None:
            embedding = VocabParallelEmbedding(vocab_size, 256)
        else:
            embedding = _ScaledVocabParallelEmbedding(
                vocab_size, 256, embed_scale=embed_scale
            )
        if not packed:
            embedding.weight.data = torch.rand_like(embedding.weight.data)
            embedding.weight.data[vocab_size:, :] = 0
            reference = embedding
        lora_embedding = VocabParallelEmbeddingWithLoRA(embedding)
        lora_embedding.create_lora_weights(max_loras, lora_config)

        return reference, lora_embedding

    for i in range(NUM_RANDOM_SEEDS):
        set_random_seed(i)

        id_to_index = get_random_id_to_index(num_loras, max_loras)
        embedding, lora_embedding = create_random_embedding_layer()
        lora_embedding.set_mapping(punica_wrapper)
        lora_dict, _ = populate_loras(
            id_to_index,
            layer=lora_embedding,
            layer_weights=embedding.weight[:vocab_size].T,
        )

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=list(lora_dict.keys()),
            num_inputs=num_loras * 3,
            input_size=(200,),
            input_range=(1, vocab_size),
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        # Embeddings may be smaller than the model's vocab (e.g. token types)
        punica_wrapper.update_metadata(lora_mapping, id_to_index, max_loras, 128000)

        input_ids = torch.cat(inputs)

        expected_results: list[torch.Tensor] = []
        for input_, lora_id in zip(inputs, prompt_mapping):
            lora = lora_dict[lora_id]
            result = embedding(input_)
            after_a = F.embedding(
                input_,
                lora.lora_a.T,
            )
            # PEFT scales the delta of a scaled embedding as well
            result += after_a @ lora.lora_b.T * (embed_scale or 1.0)
            expected_results.append(result)
        expected_result = torch.cat(expected_results)

        for input_, expected in (
            (input_ids, expected_result),
            (input_ids.unsqueeze(0), expected_result.unsqueeze(0)),
        ):
            lora_result = lora_embedding(input_)
            rtol, atol = TOLERANCES[lora_result.dtype]
            torch.testing.assert_close(lora_result, expected, rtol=rtol, atol=atol)

        # Check that resetting the lora weights succeeds

        for slot_idx in range(max_loras):
            lora_embedding.reset_lora(slot_idx)

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=[0],
            num_inputs=num_loras * 3,
            input_size=(200,),
            input_range=(1, vocab_size),
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(lora_mapping, id_to_index, max_loras, 128000)

        input_ids = torch.cat(inputs)
        expected_result = embedding(input_ids)

        for input_, expected in (
            (input_ids, expected_result),
            (input_ids.unsqueeze(0), expected_result.unsqueeze(0)),
        ):
            lora_result = lora_embedding(input_)
            rtol, atol = TOLERANCES[lora_result.dtype]
            torch.testing.assert_close(lora_result, expected, rtol=rtol, atol=atol)


@torch.inference_mode()
@pytest.mark.parametrize("num_loras", [1, 2, 4])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("vocab_size", [64000, 256512, 258048])
@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("head_dtype", [None, torch.float32])
def test_lm_head_logits_processor(
    default_vllm_config, dist_init, num_loras, device, vocab_size, stage, head_dtype
) -> None:
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    torch.set_default_device(device)
    max_loras = 8
    lora_config = LoRAConfig(
        max_loras=max_loras, max_lora_rank=8, lora_dtype=torch.float16
    )
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)
    assert check_punica_wrapper(punica_wrapper)

    def _pretest():
        linear = ParallelLMHead(
            num_embeddings=vocab_size,
            embedding_dim=1024,
            params_dtype=torch.float16,
        )
        linear.weight.data = torch.rand_like(linear.weight.data)
        linear.weight.data[:, vocab_size:] = 0
        logits_processor = LogitsProcessor(vocab_size)
        # Exercise an fp32 lm_head (head_dtype) on the LoRA path.
        logits_processor.head_dtype = head_dtype
        lora_logits_processor = LogitsProcessorWithLoRA(
            logits_processor, 1024, linear.weight.dtype, linear.weight.device, None
        )
        lora_logits_processor.create_lora_weights(max_loras, lora_config)

        return linear, logits_processor, lora_logits_processor

    for i in range(NUM_RANDOM_SEEDS):
        set_random_seed(i)

        id_to_index = get_random_id_to_index(num_loras, max_loras)
        linear, logits_processor, lora_logits_processor = _pretest()
        lora_logits_processor.set_mapping(punica_wrapper)

        lora_dict, _ = populate_loras(
            id_to_index,
            layer=lora_logits_processor,
            layer_weights=linear.weight,
        )

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=list(lora_dict.keys()),
            num_inputs=8 * num_loras,  # * 3,
            input_size=(1, 1024),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            vocab_size,
        )
        input_ = torch.rand(20, 1024)

        lora_result = lora_logits_processor._get_logits(
            hidden_states=torch.cat(inputs), lm_head=linear, embedding_bias=None
        )

        original_lm_head = deepcopy(linear)

        expected_results: list[torch.Tensor] = []
        for input_, lora_id in zip(inputs, prompt_mapping):
            lora = lora_dict[lora_id]
            result = logits_processor._get_logits(
                hidden_states=input_, lm_head=linear, embedding_bias=None
            )

            result += input_ @ lora.lora_a.T @ lora.lora_b.T * lora.scaling
            expected_results.append(result)
        expected_result = torch.cat(expected_results)

        # Check that resetting the lora weights succeeds

        for slot_idx in range(max_loras):
            lora_logits_processor.reset_lora(slot_idx)

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=[0],
            num_inputs=8 * num_loras * 3,
            input_size=(1, 1024),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            vocab_size,
        )

        lora_result = lora_logits_processor._get_logits(
            hidden_states=torch.cat(inputs),
            lm_head=original_lm_head,
            embedding_bias=None,
        )[:, :vocab_size]
        expected_result = logits_processor._get_logits(
            hidden_states=torch.cat(inputs),
            lm_head=original_lm_head,
            embedding_bias=None,
        )

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)


@torch.inference_mode()
@pytest.mark.parametrize("vocab_size", [258049, 300000])
@pytest.mark.parametrize("device", DEVICES)
def test_lm_head_logits_processor_invalid_vocab_size(
    default_vllm_config, dist_init, vocab_size, device
) -> None:
    """Test that LogitsProcessorWithLoRA raises ValueError for invalid vocab sizes."""
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    torch.set_default_device(device)
    max_loras = 8
    lora_config = LoRAConfig(
        max_loras=max_loras, max_lora_rank=8, lora_dtype=torch.float16
    )

    logits_processor = LogitsProcessor(vocab_size)
    lora_logits_processor = LogitsProcessorWithLoRA(
        logits_processor, 1024, torch.float16, device, None
    )

    with pytest.raises(ValueError, match="vocab size must be <= 258048"):
        lora_logits_processor.create_lora_weights(max_loras, lora_config)


@torch.inference_mode()
@pytest.mark.parametrize("num_loras", [1, 2, 4])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", STAGES)
def test_linear_replicated(
    default_vllm_config,
    dist_init,
    num_loras,
    device,
    stage,
) -> None:
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    max_loras = 8
    torch.set_default_device(device)
    lora_config = LoRAConfig(
        max_loras=max_loras,
        max_lora_rank=8,
        lora_dtype=torch.float16,
    )
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)
    assert check_punica_wrapper(punica_wrapper)

    def create_random_linear_replicated_layer(idx: int = 0):
        linear = ReplicatedLinear(
            4096, 4096, bias=False, params_dtype=torch.float16, prefix=f"layer_{idx}"
        )
        linear.weight.data = torch.rand_like(linear.weight.data)
        lora_linear = ReplicatedLinearWithLoRA(linear)

        lora_linear.create_lora_weights(max_loras, lora_config)
        assert (
            lora_linear.n_slices
            == len(lora_linear.lora_a_stacked)
            == len(lora_linear.lora_b_stacked)
            == 1
        )
        return linear, lora_linear

    for i in range(NUM_RANDOM_SEEDS):
        set_random_seed(i)

        id_to_index = get_random_id_to_index(num_loras, max_loras)
        linear, lora_linear = create_random_linear_replicated_layer(i)
        assert torch.equal(linear.weight, lora_linear.weight)
        lora_linear.set_mapping(punica_wrapper)
        lora_dict, _ = populate_loras(
            id_to_index,
            layer=lora_linear,
            layer_weights=linear.weight,
        )

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=list(lora_dict.keys()),
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            512,
        )

        lora_result = lora_linear(torch.cat(inputs))[0]

        expected_results: list[torch.Tensor] = []
        for input_, lora_id in zip(inputs, prompt_mapping):
            lora = lora_dict[lora_id]
            result = linear(input_)[0]
            result += input_ @ lora.lora_a.T @ lora.lora_b.T * lora.scaling
            expected_results.append(result)
        expected_result = torch.cat(expected_results)

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)

        # Check that resetting the lora weights succeeds

        for slot_idx in range(max_loras):
            lora_linear.reset_lora(slot_idx)

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=[0],
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)

        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            512,
        )

        lora_result = lora_linear(torch.cat(inputs))[0]
        expected_result = linear(torch.cat(inputs))[0]

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)


@torch.inference_mode()
@pytest.mark.parametrize("num_loras", [1, 2, 4])
@pytest.mark.parametrize("orientation", ["row", "column"])
@pytest.mark.parametrize("fully_shard", [True, False])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", STAGES)
def test_linear_parallel(
    default_vllm_config, dist_init, num_loras, orientation, fully_shard, device, stage
) -> None:
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    max_loras = 8
    torch.set_default_device(device)
    lora_config = LoRAConfig(
        max_loras=max_loras,
        max_lora_rank=8,
        fully_sharded_loras=fully_shard,
        lora_dtype=torch.float16,
    )
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)
    assert check_punica_wrapper(punica_wrapper)

    def create_random_linear_parallel_layer(idx: int = 0):
        if orientation == "row":
            linear = RowParallelLinear(
                4096,
                4096,
                bias=False,
                params_dtype=torch.float16,
                prefix=f"layer_{idx}",
            )
            linear.weight.data = torch.rand_like(linear.weight.data)
            lora_linear = (
                RowParallelLinearWithLoRA(linear)
                if not fully_shard
                else RowParallelLinearWithShardedLoRA(linear)
            )
        else:
            linear = ColumnParallelLinear(
                4096,
                4096,
                bias=False,
                params_dtype=torch.float16,
                prefix=f"layer_{idx}",
            )
            linear.weight.data = torch.rand_like(linear.weight.data)
            lora_linear = (
                ColumnParallelLinearWithLoRA(linear)
                if not fully_shard
                else ColumnParallelLinearWithShardedLoRA(linear)
            )
        lora_linear.create_lora_weights(max_loras, lora_config)
        assert (
            lora_linear.n_slices
            == len(lora_linear.lora_a_stacked)
            == len(lora_linear.lora_b_stacked)
            == 1
        )

        return linear, lora_linear

    for i in range(NUM_RANDOM_SEEDS):
        set_random_seed(i)

        id_to_index = get_random_id_to_index(num_loras, max_loras)
        linear, lora_linear = create_random_linear_parallel_layer(i)
        assert torch.equal(linear.weight, lora_linear.weight)
        lora_linear.set_mapping(punica_wrapper)
        lora_dict, _ = populate_loras(
            id_to_index,
            layer=lora_linear,
            layer_weights=linear.weight,
        )

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=list(lora_dict.keys()),
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            512,
        )

        lora_result = lora_linear(torch.cat(inputs))[0]

        expected_results: list[torch.Tensor] = []
        for input_, lora_id in zip(inputs, prompt_mapping):
            lora = lora_dict[lora_id]
            result = linear(input_)[0]
            result += input_ @ lora.lora_a.T @ lora.lora_b.T * lora.scaling
            expected_results.append(result)
        expected_result = torch.cat(expected_results)

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)

        # Check that resetting the lora weights succeeds

        for slot_idx in range(max_loras):
            lora_linear.reset_lora(slot_idx)

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=[0],
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)

        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            512,
        )

        lora_result = lora_linear(torch.cat(inputs))[0]
        expected_result = linear(torch.cat(inputs))[0]

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)


@torch.inference_mode()
@pytest.mark.parametrize("num_loras", [1, 2, 4])
@pytest.mark.parametrize("repeats", [1, 2, 3])
@pytest.mark.parametrize("fully_shard", [True, False])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", STAGES)
def test_column_parallel_packed(
    default_vllm_config, dist_init, num_loras, repeats, fully_shard, device, stage
) -> None:
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    max_loras = 8
    torch.set_default_device(device)
    lora_config = LoRAConfig(
        max_loras=max_loras,
        max_lora_rank=8,
        fully_sharded_loras=fully_shard,
        lora_dtype=torch.float16,
    )
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)
    assert check_punica_wrapper(punica_wrapper)

    def create_column_parallel_packed_layer(idx: int = 0):
        if repeats == 2:
            linear = MergedColumnParallelLinear(
                4096,
                [4096] * repeats,
                bias=False,
                params_dtype=torch.float16,
                prefix=f"layer_{idx}",
            )
            linear.weight.data = torch.rand_like(linear.weight.data)
            lora_linear = (
                MergedColumnParallelLinearWithLoRA(linear)
                if not fully_shard
                else MergedColumnParallelLinearWithShardedLoRA(linear)
            )
        elif repeats == 3:
            linear = QKVParallelLinear(
                4096,
                64,
                32,
                bias=False,
                params_dtype=torch.float16,
                prefix=f"layer_{idx}",
            )
            linear.weight.data = torch.rand_like(linear.weight.data)
            lora_linear = (
                MergedQKVParallelLinearWithLoRA(linear)
                if not fully_shard
                else MergedQKVParallelLinearWithShardedLoRA(linear)
            )
        else:
            linear = QKVParallelLinear(
                4096,
                64,
                32,
                bias=False,
                params_dtype=torch.float16,
                prefix=f"layer_{idx}",
            )
            linear.weight.data = torch.rand_like(linear.weight.data)
            lora_linear = (
                QKVParallelLinearWithLoRA(linear)
                if not fully_shard
                else QKVParallelLinearWithShardedLoRA(linear)
            )

        @dataclass(slots=True)
        class FakeConfig:
            hidden_size = 4096
            num_key_value_heads = 32
            num_attention_heads = 32

        n_slices = repeats
        lora_linear.create_lora_weights(
            max_loras, lora_config, model_config=FakeConfig()
        )
        assert (
            lora_linear.n_slices
            == len(lora_linear.lora_a_stacked)
            == len(lora_linear.lora_b_stacked)
            == n_slices
        )

        return linear, lora_linear

    for i in range(NUM_RANDOM_SEEDS):
        set_random_seed(i)

        id_to_index = get_random_id_to_index(num_loras, max_loras)

        linear, lora_linear = create_column_parallel_packed_layer(i)
        assert torch.equal(linear.weight, lora_linear.weight)
        lora_linear.set_mapping(punica_wrapper)
        lora_dict, sublora_dict = populate_loras(
            id_to_index,
            layer=lora_linear,
            layer_weights=linear.weight,
            repeats=repeats,
        )

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=list(lora_dict.keys()),
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)

        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            512,
        )

        lora_result = lora_linear(torch.cat(inputs))[0]

        expected_results: list[torch.Tensor] = []
        for input_, lora_id in zip(inputs, prompt_mapping):
            result = linear(input_)[0]
            subloras = sublora_dict[lora_id]
            for i, sublora in enumerate(subloras):
                result[
                    :, sublora.lora_b.shape[0] * i : sublora.lora_b.shape[0] * (i + 1)
                ] += input_ @ sublora.lora_a.T @ sublora.lora_b.T * sublora.scaling
            expected_results.append(result)
        expected_result = torch.cat(expected_results)

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)

        for slot_idx in range(max_loras):
            lora_linear.reset_lora(slot_idx)

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=[0],
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)

        punica_wrapper.update_metadata(
            lora_mapping,
            id_to_index,
            max_loras,
            512,
        )

        lora_result = lora_linear(torch.cat(inputs))[0]
        expected_result = linear(torch.cat(inputs))[0]

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    ("layer_cls", "n_slices"),
    [(BaseLinearLayerWithLoRA, 1), (MergedColumnParallelLinearWithLoRA, 2)],
)
def test_lora_weights_without_rank_buffers(layer_cls, n_slices) -> None:
    layer = layer_cls.__new__(layer_cls)
    layer.n_slices = n_slices
    layer.tp_size = 1
    with torch.device("cpu"):
        layer.lora_a_stacked = tuple(torch.zeros(1, 1, 2, 3) for _ in range(n_slices))
        layer.lora_b_stacked = tuple(torch.zeros(1, 1, 4, 2) for _ in range(n_slices))
        lora_a = [torch.full((1, 3), float(i + 1)) for i in range(n_slices)]
        lora_b = [torch.full((4, 1), float(i + 2)) for i in range(n_slices)]

    if n_slices == 1:
        layer.set_lora(0, lora_a[0], lora_b[0])
    else:
        layer.set_lora(0, lora_a, lora_b)
    layer.clear_lora_ranks(0)

    for i in range(n_slices):
        assert torch.equal(
            layer.lora_a_stacked[i][0, 0], F.pad(lora_a[i], (0, 0, 0, 1))
        )
        assert torch.equal(layer.lora_b_stacked[i][0, 0], F.pad(lora_b[i], (0, 1)))

    layer.reset_lora(0)
    for weights in (*layer.lora_a_stacked, *layer.lora_b_stacked):
        assert torch.count_nonzero(weights) == 0


@pytest.mark.parametrize(
    "present_groups", [(True, True), (True, False), (False, True), (False, False)]
)
def test_expand_packed_lora_with_missing_group(present_groups) -> None:
    layer = MergedColumnParallelLinearWithLoRA.__new__(
        MergedColumnParallelLinearWithLoRA
    )
    layer.output_sizes = [2, 3, 4, 5]
    layer.output_slices = tuple(layer.output_sizes)
    layer.n_slices = len(layer.output_sizes)
    layer.tp_size = 1

    rank = 2
    input_size = 3
    layer.lora_a_stacked = tuple(
        torch.zeros(1, 1, rank, input_size) for _ in layer.output_sizes
    )
    layer.lora_b_stacked = tuple(
        torch.zeros(1, 1, output_size, rank) for output_size in layer.output_sizes
    )

    qkv_a = torch.full((rank, input_size), 2.0)
    qkv_b = torch.cat(
        [torch.full((size, rank), float(i + 2)) for i, size in enumerate([2, 3, 4])]
    )
    z_a = torch.full((rank, input_size), 7.0)
    z_b = torch.full((5, rank), 8.0)
    lora_a = [qkv_a if present_groups[0] else None, z_a if present_groups[1] else None]
    lora_b = [qkv_b if present_groups[0] else None, z_b if present_groups[1] else None]

    layer.set_lora(0, lora_a, lora_b)

    expected_a = [qkv_a] * 3 + [z_a]
    expected_b = list(qkv_b.split([2, 3, 4])) + [z_b]
    for i, present in enumerate([present_groups[0]] * 3 + [present_groups[1]]):
        actual_a = layer.lora_a_stacked[i][0, 0]
        actual_b = layer.lora_b_stacked[i][0, 0]
        if present:
            torch.testing.assert_close(actual_a, expected_a[i])
            torch.testing.assert_close(actual_b, expected_b[i])
        else:
            assert torch.count_nonzero(actual_a) == 0
            assert torch.count_nonzero(actual_b) == 0


@torch.inference_mode()
@pytest.mark.parametrize("num_loras", [1, 2, 4])
@pytest.mark.parametrize("num_slices", [3, 5])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", STAGES)
def test_merged_column_parallel_variable_slice(
    default_vllm_config, dist_init, num_loras, num_slices, device, stage
) -> None:
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    max_loras = 8
    torch.set_default_device(device)
    lora_config = LoRAConfig(
        max_loras=max_loras, max_lora_rank=8, lora_dtype=torch.float16
    )
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)

    # Set number of output slices
    output_sizes = [1024 + i * 256 for i in range(num_slices)]
    total_output = sum(output_sizes)

    def create_layer(idx: int = 0):
        # Create linear layer
        linear = MergedColumnParallelLinear(
            4096,
            output_sizes,
            bias=False,
            params_dtype=torch.float16,
            prefix=f"layer_{idx}",
        )
        linear.weight.data = torch.rand_like(linear.weight.data)

        # Create linear layer with LoRA adapter
        lora_linear = MergedColumnParallelLinearVariableSliceWithLoRA(linear)
        lora_linear.create_lora_weights(max_loras, lora_config)
        return linear, lora_linear

    for i in range(NUM_RANDOM_SEEDS):
        set_random_seed(i)
        id_to_index = get_random_id_to_index(num_loras, max_loras)
        linear, lora_linear = create_layer(i)
        lora_linear.set_mapping(punica_wrapper)

        # Populate LoRA weights
        lora_dict, sublora_dict = {}, {}
        for slot_idx, lora_id in enumerate(id_to_index):
            if lora_id is not None:
                # Create random LoRA weights
                lora_a = torch.rand(8, 4096, dtype=torch.float16, device=device)
                lora_b = torch.rand(total_output, 8, dtype=torch.float16, device=device)
                with patch.object(
                    lora_linear, "reset_lora", wraps=lora_linear.reset_lora
                ) as reset:
                    lora_linear.set_lora(slot_idx, lora_a, lora_b)
                reset.assert_called_once_with(slot_idx)
                lora_dict[lora_id] = (lora_a, lora_b)

                # Split lora_b for expected computation
                sublora_dict[lora_id] = torch.split(lora_b, output_sizes, dim=0)

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=list(lora_dict.keys()),
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(lora_mapping, id_to_index, max_loras, 512)

        # Compute LoRA result
        lora_result = lora_linear(torch.cat(inputs))[0]

        # Compute expected result
        expected_results = []
        for input_, lora_id in zip(inputs, prompt_mapping):
            result = linear(input_)[0]
            lora_a, _ = lora_dict[lora_id]
            offset = 0
            # Compute expected result for each sublora
            for lora_b_slice in sublora_dict[lora_id]:
                sz = lora_b_slice.shape[0]
                result[:, offset : offset + sz] += input_ @ lora_a.T @ lora_b_slice.T
                offset += sz
            expected_results.append(result)

        # Check that the LoRA result is close to the expected result
        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(
            lora_result, torch.cat(expected_results), rtol=rtol, atol=atol
        )

        # Reset LoRA weights and check results with zero LoRA weights
        for slot_idx in range(max_loras):
            lora_linear.reset_lora(slot_idx)

        inputs, index_mapping, prompt_mapping = create_random_inputs(
            active_lora_ids=[0],
            num_inputs=32 * num_loras,
            input_size=(1, 4096),
            input_range=(0, 1),
            input_type=torch.float16,
            device=device,
        )
        lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
        punica_wrapper.update_metadata(lora_mapping, id_to_index, max_loras, 512)

        # After resetting LoRA weights,
        # lora_linear should behave like the base linear layer
        lora_result = lora_linear(torch.cat(inputs))[0]
        expected_result = linear(torch.cat(inputs))[0]

        rtol, atol = TOLERANCES[lora_result.dtype]
        torch.testing.assert_close(lora_result, expected_result, rtol=rtol, atol=atol)


@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("replicated", [False, True])
@pytest.mark.parametrize("partial_adapter", [False, True])
def test_merged_lora_b_replicated_shards(
    default_vllm_config, dist_init, tp_size, replicated, partial_adapter
):
    """Replicated projections retain all B rows on every rank during loading."""

    class ReplicatedMergedColumnParallelLinear(MergedColumnParallelLinear):
        replicated_shard_ids = (4, 5)

        def __init__(
            self, input_size: int, output_sizes: list[int], tp_size: int, **kwargs
        ) -> None:
            sizes = [
                size * tp_size if i in self.replicated_shard_ids else size
                for i, size in enumerate(output_sizes)
            ]
            super().__init__(input_size, sizes, **kwargs)

    sizes = [32, 32, 32, 8, 8, 8]
    names = ["q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj"]
    config = LoRAConfig(max_loras=1, max_lora_rank=8, lora_dtype=torch.float32)
    lora_a: list[torch.Tensor | None] = [torch.ones(8, 16) for _ in sizes]
    lora_b: list[torch.Tensor | None] = [
        torch.arange(size * 8).reshape(size, 8).float() + 1 for size in sizes
    ]
    if partial_adapter:
        lora_a[4] = lora_b[4] = None

    for tp_rank in range(tp_size):
        with (
            patch(
                "vllm.model_executor.layers.linear.get_tensor_model_parallel_rank",
                return_value=tp_rank,
            ),
            patch(
                "vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size",
                return_value=tp_size,
            ),
            torch.device("cpu"),
        ):
            if replicated:
                base = ReplicatedMergedColumnParallelLinear(
                    16, sizes, tp_size=tp_size, bias=False
                )
            else:
                base = MergedColumnParallelLinear(16, sizes, bias=False)
            layer = from_layer(base, 1, config, names)
            layer.set_lora(0, lora_a, lora_b)

        for i, b in enumerate(lora_b):
            stored = layer.lora_b_stacked[i][0, 0]
            if b is None:
                assert torch.count_nonzero(stored) == 0
            else:
                expected = (
                    b if replicated and i in (4, 5) else b.chunk(tp_size)[tp_rank]
                )
                torch.testing.assert_close(stored, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "seed", list(range(VOCAB_PARALLEL_EMBEDDING_TEST_NUM_RANDOM_SEEDS))
)
def test_vocab_parallel_embedding_indices(tp_size, seed, default_vllm_config):
    random.seed(seed)
    vocab_size = random.randint(4000, 64000)
    added_vocab_size = random.randint(0, 1024)
    org_vocab_size = vocab_size - added_vocab_size
    last_org_vocab_end_index = 0
    last_added_vocab_end_index = org_vocab_size
    computed_vocab_size = 0
    computed_org_vocab_size = 0
    computed_added_vocab_size = 0
    vocab_size_padded = -1

    all_org_tokens: list[int] = []
    all_added_tokens: list[int] = []
    token_ids: list[int] = []

    for tp_rank in range(tp_size):
        with (
            patch(
                "vllm.model_executor.layers.vocab_parallel_embedding.get_tensor_model_parallel_rank",
                return_value=tp_rank,
            ),
            patch(
                "vllm.model_executor.layers.vocab_parallel_embedding.get_tensor_model_parallel_world_size",
                return_value=tp_size,
            ),
        ):
            vocab_embedding = VocabParallelEmbedding(
                vocab_size, 1, org_num_embeddings=org_vocab_size
            )
        vocab_size_padded = vocab_embedding.num_embeddings_padded
        shard_indices = vocab_embedding.shard_indices
        # Assert that the ranges are contiguous
        assert shard_indices.org_vocab_start_index == last_org_vocab_end_index
        assert shard_indices.added_vocab_start_index == last_added_vocab_end_index

        # Ensure that we are not exceeding the vocab size
        computed_vocab_size += shard_indices.num_elements_padded
        computed_org_vocab_size += shard_indices.num_org_elements
        computed_added_vocab_size += shard_indices.num_added_elements

        # Ensure that the ranges are not overlapping
        all_org_tokens.extend(
            range(
                shard_indices.org_vocab_start_index, shard_indices.org_vocab_end_index
            )
        )
        all_added_tokens.extend(
            range(
                shard_indices.added_vocab_start_index,
                shard_indices.added_vocab_end_index,
            )
        )

        token_ids.extend(
            range(
                shard_indices.org_vocab_start_index, shard_indices.org_vocab_end_index
            )
        )
        token_ids.extend(
            [-1]
            * (shard_indices.num_org_elements_padded - shard_indices.num_org_elements)
        )
        token_ids.extend(
            range(
                shard_indices.added_vocab_start_index,
                shard_indices.added_vocab_end_index,
            )
        )
        token_ids.extend(
            [-1]
            * (
                shard_indices.num_added_elements_padded
                - shard_indices.num_added_elements
            )
        )

        last_org_vocab_end_index = shard_indices.org_vocab_end_index
        last_added_vocab_end_index = shard_indices.added_vocab_end_index

    assert computed_vocab_size == vocab_size_padded
    assert computed_org_vocab_size == org_vocab_size
    assert computed_added_vocab_size == added_vocab_size

    # Ensure that the ranges are not overlapping
    assert len(all_org_tokens) == len(set(all_org_tokens))
    assert len(all_added_tokens) == len(set(all_added_tokens))
    assert not set(all_org_tokens).intersection(set(all_added_tokens))

    token_ids_tensor = torch.tensor(token_ids, dtype=torch.long)
    reindex_mapping = vocab_embedding.get_sharded_to_full_mapping()
    assert reindex_mapping is not None or tp_size == 1
    if reindex_mapping is not None:
        reindexed_token_ids = token_ids_tensor[reindex_mapping]
        expected = torch.tensor(list(range(0, vocab_size)))
        assert reindexed_token_ids[:vocab_size].equal(expected)
        assert torch.all(reindexed_token_ids[vocab_size:] == -1)


def test_get_masked_input_and_mask():
    x = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])

    # base tp 1 case, no padding
    modified_x, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=0,
        org_vocab_end_index=8,
        added_vocab_start_index=8,
        added_vocab_end_index=12,
        num_org_vocab_padding=0,
    )
    assert torch.equal(x, modified_x)

    # tp 2 case, no padding
    modified_x_rank_0, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=0,
        org_vocab_end_index=4,
        added_vocab_start_index=8,
        added_vocab_end_index=10,
        num_org_vocab_padding=0,
    )
    modified_x_rank_1, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=4,
        org_vocab_end_index=8,
        added_vocab_start_index=10,
        added_vocab_end_index=12,
        num_org_vocab_padding=0,
    )
    assert torch.equal(
        modified_x_rank_0, torch.tensor([0, 1, 2, 3, 0, 0, 0, 0, 4, 5, 0, 0])
    )
    assert torch.equal(
        modified_x_rank_1, torch.tensor([0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 4, 5])
    )

    # tp 4 case, no padding
    modified_x_rank_0, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=0,
        org_vocab_end_index=2,
        added_vocab_start_index=8,
        added_vocab_end_index=9,
        num_org_vocab_padding=0,
    )
    modified_x_rank_1, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=2,
        org_vocab_end_index=4,
        added_vocab_start_index=9,
        added_vocab_end_index=10,
        num_org_vocab_padding=0,
    )
    modified_x_rank_2, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=4,
        org_vocab_end_index=6,
        added_vocab_start_index=10,
        added_vocab_end_index=11,
        num_org_vocab_padding=0,
    )
    modified_x_rank_3, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=6,
        org_vocab_end_index=8,
        added_vocab_start_index=11,
        added_vocab_end_index=12,
        num_org_vocab_padding=0,
    )
    assert torch.equal(
        modified_x_rank_0, torch.tensor([0, 1, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0])
    )
    assert torch.equal(
        modified_x_rank_1, torch.tensor([0, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0])
    )
    assert torch.equal(
        modified_x_rank_2, torch.tensor([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0])
    )
    assert torch.equal(
        modified_x_rank_3, torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2])
    )

    # base tp 1 case, with padding
    modified_x, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=0,
        org_vocab_end_index=8,
        added_vocab_start_index=8,
        added_vocab_end_index=12,
        num_org_vocab_padding=2,
    )
    assert torch.equal(
        modified_x, torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13])
    )

    # tp 2 case, with padding
    modified_x_rank_0, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=0,
        org_vocab_end_index=4,
        added_vocab_start_index=8,
        added_vocab_end_index=10,
        num_org_vocab_padding=2,
    )
    modified_x_rank_1, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=4,
        org_vocab_end_index=8,
        added_vocab_start_index=10,
        added_vocab_end_index=12,
        num_org_vocab_padding=2,
    )
    assert torch.equal(
        modified_x_rank_0, torch.tensor([0, 1, 2, 3, 0, 0, 0, 0, 6, 7, 0, 0])
    )
    assert torch.equal(
        modified_x_rank_1, torch.tensor([0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 6, 7])
    )

    # tp 4 case, with padding
    modified_x_rank_0, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=0,
        org_vocab_end_index=2,
        added_vocab_start_index=8,
        added_vocab_end_index=9,
        num_org_vocab_padding=2,
    )
    modified_x_rank_1, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=2,
        org_vocab_end_index=4,
        added_vocab_start_index=9,
        added_vocab_end_index=10,
        num_org_vocab_padding=2,
    )
    modified_x_rank_2, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=4,
        org_vocab_end_index=6,
        added_vocab_start_index=10,
        added_vocab_end_index=11,
        num_org_vocab_padding=2,
    )
    modified_x_rank_3, _ = get_masked_input_and_mask(
        x,
        org_vocab_start_index=6,
        org_vocab_end_index=8,
        added_vocab_start_index=11,
        added_vocab_end_index=12,
        num_org_vocab_padding=2,
    )
    assert torch.equal(
        modified_x_rank_0, torch.tensor([0, 1, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0])
    )
    assert torch.equal(
        modified_x_rank_1, torch.tensor([0, 0, 0, 1, 0, 0, 0, 0, 0, 4, 0, 0])
    )
    assert torch.equal(
        modified_x_rank_2, torch.tensor([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 4, 0])
    )
    assert torch.equal(
        modified_x_rank_3, torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 4])
    )


def test_variable_slice_lora_class_selection(default_vllm_config, dist_init):
    """Test that MergedColumnParallelLinearVariableSliceWithLoRA is selected
    only for nemotron-h style models (checkpoint has single weight but layer
    has 3+ output slices).

    This verifies that from_layer selects
    MergedColumnParallelLinearVariableSliceWithLoRA
    before ColumnParallelLinearWithLoRA for layers with 3+ output sizes, since
    ColumnParallelLinearWithLoRA's slice_lora_b assumes exactly 2 slices.
    """
    from vllm.lora.utils import from_layer

    lora_config = LoRAConfig(max_loras=8, max_lora_rank=8, lora_dtype=torch.float16)

    # Case 1: MergedColumnParallelLinear with 3+ output sizes and
    # packed_modules_list with 1 item (nemotron-h style)
    # -> MergedColumnParallelLinearVariableSliceWithLoRA should be selected
    layer_3_slices = MergedColumnParallelLinear(
        4096, [1024, 1280, 1536], bias=False, params_dtype=torch.float16
    )
    packed_modules_single = ["mlp"]

    assert MergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer_3_slices,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    ), "MergedColumnParallelLinearVariableSliceWithLoRA should handle 3+ slices"

    # ColumnParallelLinearWithLoRA should NOT match 3+ slices
    # (its slice_lora_b assumes exactly 2 slices)
    assert not ColumnParallelLinearWithLoRA.can_replace_layer(
        source_layer=layer_3_slices,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    ), (
        "ColumnParallelLinearWithLoRA should NOT handle 3+ slices "
        "(slice_lora_b assumes 2 slices)"
    )

    # Verify from_layer selects the correct class (Variable, not base)
    selected_layer = from_layer(
        layer_3_slices,
        max_loras=8,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    )
    assert isinstance(
        selected_layer, MergedColumnParallelLinearVariableSliceWithLoRA
    ), (
        f"from_layer should select MergedColumnParallelLinearVariableSliceWithLoRA "
        f"for 3+ slices, got {type(selected_layer).__name__}"
    )

    # Case 2: MergedColumnParallelLinear with 2 output sizes and
    # packed_modules_list with 1 item (standard gate_up style)
    # -> ColumnParallelLinearWithLoRA should be selected
    # -> MergedColumnParallelLinearVariableSliceWithLoRA should NOT match
    layer_2_slices = MergedColumnParallelLinear(
        4096, [2048, 2048], bias=False, params_dtype=torch.float16
    )

    assert ColumnParallelLinearWithLoRA.can_replace_layer(
        source_layer=layer_2_slices,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    ), "ColumnParallelLinearWithLoRA should handle 2 slices"

    assert not MergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer_2_slices,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    ), "MergedColumnParallelLinearVariableSliceWithLoRA should NOT handle 2 slices"

    # Verify from_layer selects ColumnParallelLinearWithLoRA for 2 slices
    selected_layer_2 = from_layer(
        layer_2_slices,
        max_loras=8,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    )
    assert isinstance(selected_layer_2, ColumnParallelLinearWithLoRA), (
        f"from_layer should select ColumnParallelLinearWithLoRA "
        f"for 2 slices, got {type(selected_layer_2).__name__}"
    )
    # But NOT the Variable subclass
    assert not isinstance(
        selected_layer_2, MergedColumnParallelLinearVariableSliceWithLoRA
    ), (
        "from_layer should NOT select "
        "MergedColumnParallelLinearVariableSliceWithLoRA for 2 slices"
    )

    # Case 3: MergedColumnParallelLinear with 3+ items in packed_modules_list
    # -> MergedColumnParallelLinearVariableSliceWithLoRA should be selected
    packed_modules_three = ["gate_proj", "up_proj", "down_proj"]

    assert MergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer_3_slices,
        lora_config=lora_config,
        packed_modules_list=packed_modules_three,
    ), "MergedColumnParallelLinearVariableSliceWithLoRA should handle 3+ packed modules"

    # Case 4: MergedColumnParallelLinear with 2 items in packed_modules_list
    # -> MergedColumnParallelLinearWithLoRA should handle this (not Variable)
    packed_modules_two = ["gate_proj", "up_proj"]

    assert not MergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer_2_slices,
        lora_config=lora_config,
        packed_modules_list=packed_modules_two,
    ), (
        "MergedColumnParallelLinearVariableSliceWithLoRA"
        " should NOT handle 2 packed modules"
    )

    assert MergedColumnParallelLinearWithLoRA.can_replace_layer(
        source_layer=layer_2_slices,
        lora_config=lora_config,
        packed_modules_list=packed_modules_two,
    ), "MergedColumnParallelLinearWithLoRA should handle 2 packed modules"

    # Verify from_layer selects MergedColumnParallelLinearWithLoRA for 2 packed modules
    selected_layer_merged = from_layer(
        layer_2_slices,
        max_loras=8,
        lora_config=lora_config,
        packed_modules_list=packed_modules_two,
    )
    assert isinstance(selected_layer_merged, MergedColumnParallelLinearWithLoRA), (
        f"from_layer should select MergedColumnParallelLinearWithLoRA "
        f"for 2 packed modules, got {type(selected_layer_merged).__name__}"
    )

    fully_sharded_tp_lora_config = LoRAConfig(
        max_loras=8,
        max_lora_rank=16,
        lora_dtype=torch.float16,
        fully_sharded_loras=True,
    )
    fully_sharded_tp_layer = MergedColumnParallelLinear(
        4096, [2048, 2048], bias=False, params_dtype=torch.float16
    )
    fully_sharded_tp_layer.tp_size = 2

    assert not MergedColumnParallelLinearWithLoRA.can_replace_layer(
        source_layer=fully_sharded_tp_layer,
        lora_config=fully_sharded_tp_lora_config,
        packed_modules_list=packed_modules_two,
    ), "Generic merged wrapper should reject fully sharded TP layers"

    assert MergedColumnParallelLinearWithShardedLoRA.can_replace_layer(
        source_layer=fully_sharded_tp_layer,
        lora_config=fully_sharded_tp_lora_config,
        packed_modules_list=packed_modules_two,
    ), "Sharded merged wrapper should remain eligible for fully sharded TP layers"

    selected_fully_sharded_tp_layer = from_layer(
        fully_sharded_tp_layer,
        max_loras=8,
        lora_config=fully_sharded_tp_lora_config,
        packed_modules_list=packed_modules_two,
    )
    assert isinstance(
        selected_fully_sharded_tp_layer,
        MergedColumnParallelLinearWithShardedLoRA,
    ), (
        "from_layer should select MergedColumnParallelLinearWithShardedLoRA "
        "for fully sharded TP merged layers, got "
        f"{type(selected_fully_sharded_tp_layer).__name__}"
    )

    # Case 5: DeepSeek's fused_qkv_a_proj should reuse the generic merged
    # wrapper while preserving its custom base forward path.
    deepseek_fused_layer = DeepSeekV2FusedQkvAProjLinear(
        4096, [2048, 2048], prefix="model.layers.0.self_attn.fused_qkv_a_proj"
    )
    selected_deepseek_layer = from_layer(
        deepseek_fused_layer,
        max_loras=8,
        lora_config=lora_config,
        packed_modules_list=packed_modules_two,
    )
    assert isinstance(selected_deepseek_layer, MergedColumnParallelLinearWithLoRA), (
        "from_layer should select MergedColumnParallelLinearWithLoRA "
        f"for DeepSeek fused_qkv_a_proj, got {type(selected_deepseek_layer).__name__}"
    )

    fully_sharded_lora_config = LoRAConfig(
        max_loras=8,
        max_lora_rank=16,
        lora_dtype=torch.float16,
        fully_sharded_loras=True,
    )
    selected_fully_sharded_deepseek_layer = from_layer(
        deepseek_fused_layer,
        max_loras=8,
        lora_config=fully_sharded_lora_config,
        packed_modules_list=packed_modules_two,
    )
    assert isinstance(
        selected_fully_sharded_deepseek_layer,
        MergedColumnParallelLinearWithLoRA,
    ), (
        "from_layer should keep using MergedColumnParallelLinearWithLoRA "
        "for fused_qkv_a_proj when the base layer is effectively unsharded, got "
        f"{type(selected_fully_sharded_deepseek_layer).__name__}"
    )

    # Case 6: Generic subclass of MergedColumnParallelLinear with 2 packed
    # modules should still use the generic merged wrapper.
    class CustomMergedColumnParallelLinear(MergedColumnParallelLinear):
        pass

    custom_merged_layer = CustomMergedColumnParallelLinear(
        4096, [2048, 2048], bias=False, params_dtype=torch.float16
    )
    assert MergedColumnParallelLinearWithLoRA.can_replace_layer(
        source_layer=custom_merged_layer,
        lora_config=lora_config,
        packed_modules_list=packed_modules_two,
    ), "MergedColumnParallelLinearWithLoRA should handle subclasses"

    selected_custom_layer = from_layer(
        custom_merged_layer,
        max_loras=8,
        lora_config=lora_config,
        packed_modules_list=packed_modules_two,
    )
    assert isinstance(selected_custom_layer, MergedColumnParallelLinearWithLoRA), (
        f"from_layer should select MergedColumnParallelLinearWithLoRA "
        f"for subclassed merged layers, got {type(selected_custom_layer).__name__}"
    )

    # Case 7: Plain ColumnParallelLinear (not merged) - common in many models
    # -> ColumnParallelLinearWithLoRA should be selected
    plain_column_parallel = ColumnParallelLinear(
        4096, 4096, bias=False, params_dtype=torch.float16
    )

    assert ColumnParallelLinearWithLoRA.can_replace_layer(
        source_layer=plain_column_parallel,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    ), "ColumnParallelLinearWithLoRA should handle plain ColumnParallelLinear"

    assert not MergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=plain_column_parallel,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    ), (
        "MergedColumnParallelLinearVariableSliceWithLoRA "
        "should NOT handle plain ColumnParallelLinear"
    )

    # Verify from_layer selects ColumnParallelLinearWithLoRA for plain layer
    selected_plain = from_layer(
        plain_column_parallel,
        max_loras=8,
        lora_config=lora_config,
        packed_modules_list=packed_modules_single,
    )
    assert isinstance(selected_plain, ColumnParallelLinearWithLoRA), (
        f"from_layer should select ColumnParallelLinearWithLoRA "
        f"for plain ColumnParallelLinear, got {type(selected_plain).__name__}"
    )

    # Case 8: MergedColumnParallelLinear with exactly 2 output sizes
    # and empty packed_modules_list
    # -> ColumnParallelLinearWithLoRA should NOT match (packed_modules_list != 1)
    # -> MergedColumnParallelLinearVariableSliceWithLoRA should NOT match (< 3 slices)
    assert not ColumnParallelLinearWithLoRA.can_replace_layer(
        source_layer=layer_2_slices,
        lora_config=lora_config,
        packed_modules_list=[],
    ), "ColumnParallelLinearWithLoRA should NOT handle empty packed_modules_list"

    assert not MergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=layer_2_slices,
        lora_config=lora_config,
        packed_modules_list=[],
    ), (
        "MergedColumnParallelLinearVariableSliceWithLoRA "
        "should NOT handle 2 slices even with empty packed_modules_list"
    )


@pytest.mark.parametrize(
    "wrapper_cls",
    [ColumnParallelLinearWithLoRA, ColumnParallelLinearWithShardedLoRA],
)
def test_get_and_maybe_dequant_weights_accepts_lora_wrappers(dist_init, wrapper_cls):
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        get_and_maybe_dequant_weights,
    )

    linear = ColumnParallelLinear(4096, 4096, bias=False, params_dtype=torch.float16)
    lora_linear = wrapper_cls(linear)

    # Should work with LoRA wrappers and return [out, in] weights.
    dequant_weight = get_and_maybe_dequant_weights(lora_linear, out_dtype=torch.float16)
    assert dequant_weight.shape == linear.weight.shape


@torch.inference_mode()
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("fully_sharded", [False, True])
def test_deepseek_fused_qkv_a_proj_lora_preserves_base_forward(
    default_vllm_config, dist_init, device, stage, fully_sharded
):
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    torch.set_default_device(device)
    dtype = (
        torch.float16
        if (current_platform.is_cuda_alike() or current_platform.is_xpu())
        else torch.float32
    )
    max_loras = 8
    lora_config = LoRAConfig(
        max_loras=max_loras,
        max_lora_rank=8,
        lora_dtype=dtype,
        fully_sharded_loras=fully_sharded,
    )
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)
    assert check_punica_wrapper(punica_wrapper)

    class OffsetDeepSeekFusedQkvAProjLinear(DeepSeekV2FusedQkvAProjLinear):
        def forward(self, input_):
            output, output_bias = super().forward(input_)
            return output + 1, output_bias

    layer = OffsetDeepSeekFusedQkvAProjLinear(
        32, [16, 16], prefix="model.layers.0.self_attn.fused_qkv_a_proj"
    )
    layer.weight.data = torch.rand_like(layer.weight.data, dtype=dtype)

    lora_layer = MergedColumnParallelLinearWithLoRA(layer)
    lora_layer.create_lora_weights(max_loras, lora_config)
    lora_layer.set_mapping(punica_wrapper)

    id_to_index = get_random_id_to_index(1, max_loras, log=False)
    active_slot = next(i for i, lora_id in enumerate(id_to_index) if lora_id == 1)
    lora_a = [
        torch.rand(8, 32, dtype=dtype, device=device),
        torch.rand(8, 32, dtype=dtype, device=device),
    ]
    lora_b = [
        torch.rand(16, 8, dtype=dtype, device=device),
        torch.rand(16, 8, dtype=dtype, device=device),
    ]
    lora_layer.set_lora(active_slot, lora_a=lora_a, lora_b=lora_b)

    inputs, index_mapping, prompt_mapping = create_random_inputs(
        active_lora_ids=[1],
        num_inputs=4,
        input_size=(1, 32),
        input_range=(0, 1),
        input_type=dtype,
        device=device,
    )
    lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
    punica_wrapper.update_metadata(lora_mapping, id_to_index, max_loras, 512)

    lora_result = lora_layer(torch.cat(inputs))[0]

    expected_results = []
    for input_ in inputs:
        result = layer(input_)[0]
        result[:, :16] += input_ @ lora_a[0].T @ lora_b[0].T
        result[:, 16:] += input_ @ lora_a[1].T @ lora_b[1].T
        expected_results.append(result)

    rtol, atol = TOLERANCES[lora_result.dtype]
    torch.testing.assert_close(
        lora_result, torch.cat(expected_results), rtol=rtol, atol=atol
    )

    merged_layer = OffsetDeepSeekFusedQkvAProjLinear(
        32, [16, 16], prefix="model.layers.0.self_attn.fused_qkv_a_proj"
    )
    merged_layer.weight.data = layer.weight.data.clone()
    merged_layer.weight.data[:16].add_(lora_b[0] @ lora_a[0])
    merged_layer.weight.data[16:].add_(lora_b[1] @ lora_a[1])
    merged_result = merged_layer(torch.cat(inputs))[0]

    torch.testing.assert_close(lora_result, merged_result, rtol=rtol, atol=atol)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA grouped projection")
@pytest.mark.parametrize("groups", [1, 2, 8])
@pytest.mark.parametrize("fp8", [False, True])
def test_grouped_o_projection_applies_each_tokens_adapter(
    default_vllm_config, dist_init, groups, fp8
):
    """The fused base path must include the matching group's nonzero LoRA-B."""
    from vllm.lora.ops.triton_ops.utils import _LORA_A_PTR_DICT, _LORA_B_PTR_DICT
    from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA
    from vllm.models.deepseek_v4.nvidia.ops.o_proj import deep_gemm_fp8_o_proj
    from vllm.models.deepseek_v41.common.ops import fused_inv_rope_fp8_quant

    torch.manual_seed(0)
    tokens, columns, outputs, rank = 17, 256, 128, 8
    config = LoRAConfig(max_loras=2, max_lora_rank=rank, lora_dtype=torch.bfloat16)
    with torch.device("cuda"), torch.inference_mode():
        base = DeepseekV4GroupedWoA(
            columns,
            groups * outputs,
            n_groups=groups,
            bias=False,
            params_dtype=torch.bfloat16,
            return_bias=False,
        )
        base.weight.copy_(torch.randn_like(base.weight) / columns**0.5)
        if fp8:
            base.weight = torch.nn.Parameter(
                base.weight.view(groups, outputs, columns).to(torch.float8_e4m3fn),
                requires_grad=False,
            )
            base.weight_scale = torch.nn.Parameter(
                torch.ones(groups, 1, 2), requires_grad=False
            )
        layer = from_layer(base, 2, config, [])
        punica = get_punica_wrapper(
            tokens, tokens, base.weight.device, lora_config=config
        )
        layer.set_mapping(punica)
        ids = [i % 3 for i in range(tokens)]
        punica.update_metadata(LoRAMapping(ids, [1], is_prefill=True), [1, 2], 3, 128)
        o = torch.randn(tokens, groups * 2, 128, dtype=torch.bfloat16)
        positions = torch.arange(tokens)
        angles = torch.randn(tokens, 32)
        cache = torch.cat((angles.cos(), angles.sin()), dim=1)
        kwargs = dict(
            n_groups=groups,
            heads_per_group=2,
            nope_dim=64,
            rope_dim=64,
            o_lora_rank=outputs,
            einsum_recipe=(1, 128, 128),
            tma_aligned_scales=False,
        )
        baseline = deep_gemm_fp8_o_proj(
            o, positions, cache, base, torch.nn.Identity(), **kwargs
        ).view(tokens, groups, outputs)
        # Without adapters the layer must match the shared projection it reuses.
        torch.testing.assert_close(
            base.grouped_forward(o, positions, cache, **kwargs),
            baseline,
            rtol=0,
            atol=0,
        )
        expected = baseline.clone()
        x, _ = fused_inv_rope_fp8_quant(
            o, positions, cache, groups, 2, nope_dim=64, rope_dim=64, quantize=False
        )
        for slot in range(2):
            a = torch.randn(rank, columns, dtype=torch.bfloat16) / columns**0.5
            b = torch.randn(groups * outputs, rank, dtype=torch.bfloat16) / 8
            layer.set_lora(slot, a, b)
            delta = torch.bmm(
                F.linear(x, a).transpose(0, 1),
                b.view(groups, outputs, rank).transpose(1, 2),
            ).transpose(0, 1)
            active = torch.tensor([value == slot + 1 for value in ids])
            expected[active] += delta[active]
        actual = layer.grouped_forward(o, positions, cache, **kwargs)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
        inactive = torch.tensor([value == 0 for value in ids])
        torch.testing.assert_close(actual[inactive], baseline[inactive], rtol=0, atol=0)

        cached = len(_LORA_A_PTR_DICT), len(_LORA_B_PTR_DICT)
        layer.reset_lora(1)
        after_reset = layer.grouped_forward(o, positions, cache, **kwargs)
        # Adapter buffers keep their addresses, so the pointer cache doesn't grow.
        assert (len(_LORA_A_PTR_DICT), len(_LORA_B_PTR_DICT)) == cached
        evicted = torch.tensor([value == 2 for value in ids])
        torch.testing.assert_close(
            after_reset[evicted], baseline[evicted], rtol=0, atol=0
        )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA grouped projection")
@pytest.mark.parametrize("tp_rank", [0, 1])
def test_grouped_o_projection_fully_sharded_applies_full_lora_a(
    default_vllm_config, dist_init, tp_rank
):
    """Each TP rank's head groups see different inputs, so fully sharded LoRA
    must apply the full LoRA-A to the rank's own groups."""
    from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA
    from vllm.models.deepseek_v41.common.ops import fused_inv_rope_fp8_quant

    torch.manual_seed(0)
    tp_size, groups, tokens, columns, outputs, rank = 2, 4, 17, 256, 128, 8
    local_groups = groups // tp_size
    config = LoRAConfig(
        max_loras=2,
        max_lora_rank=rank,
        lora_dtype=torch.bfloat16,
        fully_sharded_loras=True,
    )
    with (
        patch(
            "vllm.model_executor.layers.linear.get_tensor_model_parallel_rank",
            return_value=tp_rank,
        ),
        patch(
            "vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size",
            return_value=tp_size,
        ),
        torch.device("cuda"),
        torch.inference_mode(),
    ):
        base = DeepseekV4GroupedWoA(
            columns,
            groups * outputs,
            n_groups=groups,
            bias=False,
            params_dtype=torch.bfloat16,
            return_bias=False,
        )
        base.weight.copy_(torch.randn_like(base.weight) / columns**0.5)
        layer = from_layer(base, 2, config, [])
        punica = get_punica_wrapper(
            tokens, tokens, base.weight.device, lora_config=config
        )
        layer.set_mapping(punica)
        ids = [i % 3 for i in range(tokens)]
        punica.update_metadata(LoRAMapping(ids, [1], is_prefill=True), [1, 2], 3, 128)
        o = torch.randn(tokens, local_groups * 2, 128, dtype=torch.bfloat16)
        positions = torch.arange(tokens)
        angles = torch.randn(tokens, 32)
        cache = torch.cat((angles.cos(), angles.sin()), dim=1)
        kwargs = dict(
            n_groups=local_groups,
            heads_per_group=2,
            nope_dim=64,
            rope_dim=64,
            o_lora_rank=outputs,
            einsum_recipe=(1, 128, 128),
            tma_aligned_scales=False,
        )
        expected = base.grouped_forward(o, positions, cache, **kwargs)
        x, _ = fused_inv_rope_fp8_quant(
            o,
            positions,
            cache,
            local_groups,
            2,
            nope_dim=64,
            rope_dim=64,
            quantize=False,
        )
        local_outputs = local_groups * outputs
        rows = slice(tp_rank * local_outputs, (tp_rank + 1) * local_outputs)
        for slot in range(2):
            a = torch.randn(rank, columns, dtype=torch.bfloat16) / columns**0.5
            b = torch.randn(groups * outputs, rank, dtype=torch.bfloat16) / 8
            layer.set_lora(slot, a, b)
            delta = torch.bmm(
                F.linear(x, a).transpose(0, 1),
                b[rows].view(local_groups, outputs, rank).transpose(1, 2),
            ).transpose(0, 1)
            active = torch.tensor([value == slot + 1 for value in ids])
            expected[active] += delta[active]
        actual = layer.grouped_forward(o, positions, cache, **kwargs)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA compressor projection")
@pytest.mark.parametrize("has_gate", [False, True])
@pytest.mark.parametrize("aux_stream", [False, True])
def test_compressor_projection_applies_lora_with_fp32_output(
    default_vllm_config, dist_init, has_gate, aux_stream
):
    """The FP32 compressor projection must keep adapters for compressed KV and gate."""
    from vllm.models.deepseek_v4.compressor import DeepseekV4CompressorKVScoreLinear
    from vllm.models.deepseek_v41.attention import DeepseekV4Attention

    torch.manual_seed(1)
    tokens, columns, outputs, rank = 17, 256, 128, 8
    config = LoRAConfig(max_loras=2, max_lora_rank=rank, lora_dtype=torch.bfloat16)
    with torch.device("cuda"), torch.inference_mode():
        sizes = [outputs] * (2 if has_gate else 1)
        base = DeepseekV4CompressorKVScoreLinear(
            columns,
            sizes,
            bias=False,
            return_bias=False,
            disable_tp=True,
            params_dtype=torch.bfloat16,
        )
        base.weight.copy_(torch.randn_like(base.weight) / columns**0.5)
        layer = from_layer(base, 2, config, ["wkv", "wgate"])
        punica = get_punica_wrapper(
            tokens, tokens, base.weight.device, lora_config=config
        )
        layer.set_mapping(punica)
        ids = [i % 3 for i in range(tokens)]
        punica.update_metadata(LoRAMapping(ids, [1], is_prefill=True), [1, 2], 3, 128)
        x = torch.randn(tokens, columns, dtype=torch.bfloat16)
        baseline = torch.mm(x, base.weight.T, out_dtype=torch.float32)
        expected = baseline.clone()
        for slot in range(2):
            a = [
                torch.randn(rank, columns, dtype=torch.bfloat16) / columns**0.5
                for _ in sizes
            ]
            b = [torch.randn(outputs, rank, dtype=torch.bfloat16) / 8 for _ in sizes]
            layer.set_lora(
                slot, a + ([] if has_gate else [None]), b + ([] if has_gate else [None])
            )
            active = torch.tensor([value == slot + 1 for value in ids])
            for i in range(len(sizes)):
                delta = F.linear(F.linear(x, a[i]), b[i]).float()
                expected[active, i * outputs : (i + 1) * outputs] += delta[active]
        attention = SimpleNamespace(
            aux_stream_list=[torch.cuda.Stream(), torch.cuda.Stream()]
            if aux_stream
            else None,
            ln_events=[torch.cuda.Event() for _ in range(3)],
            compressor=SimpleNamespace(fused_wkv_wgate=layer),
            indexer=None,
            _fused_wqa_wkv_gemm=lambda values: values,
        )
        _, actual, _ = DeepseekV4Attention._run_parallel_input_projections(attention, x)
        assert actual is not None
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
        inactive = torch.tensor([value == 0 for value in ids])
        torch.testing.assert_close(actual[inactive], baseline[inactive], rtol=0, atol=0)


def test_dsv41_gemm_rs_is_not_set_up_with_lora(monkeypatch):
    """The fused wo_b GEMM-RS reads the base weight and would drop adapters."""
    from vllm.config import VllmConfig
    from vllm.models.deepseek_v41.nvidia.model import maybe_init_gemm_rs

    monkeypatch.setenv("VLLM_ENABLE_GEMM_RS", "1")
    vllm_config = object.__new__(VllmConfig)
    vllm_config.lora_config = LoRAConfig(max_lora_rank=8)
    assert not maybe_init_gemm_rs(vllm_config, use_sequence_parallel=True)


@torch.inference_mode()
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stage", STAGES)
def test_replicated_lora_preserves_base_forward_for_subclasses(
    default_vllm_config, dist_init, device, stage
):
    if current_platform.is_cuda_alike() or current_platform.is_xpu():
        torch.accelerator.set_device_index(device)

    torch.set_default_device(device)
    dtype = (
        torch.float16
        if current_platform.is_cuda_alike() or current_platform.is_xpu()
        else torch.float32
    )
    max_loras = 8
    lora_config = LoRAConfig(max_loras=max_loras, max_lora_rank=8, lora_dtype=dtype)
    punica_wrapper = get_punica_wrapper(8192, 256, device, lora_config=lora_config)
    assert check_punica_wrapper(punica_wrapper)

    class OffsetReplicatedLinear(ReplicatedLinear):
        def forward(self, input_):
            output, output_bias = super().forward(input_)
            return output + 1, output_bias

    layer = OffsetReplicatedLinear(32, 16, bias=False, params_dtype=dtype)
    layer.weight.data = torch.rand_like(layer.weight.data, dtype=dtype)

    lora_layer = ReplicatedLinearWithLoRA(layer)
    lora_layer.create_lora_weights(max_loras, lora_config)
    lora_layer.set_mapping(punica_wrapper)

    id_to_index = get_random_id_to_index(1, max_loras, log=False)
    active_slot = next(i for i, lora_id in enumerate(id_to_index) if lora_id == 1)
    lora_a = torch.rand(8, 32, dtype=dtype, device=device)
    lora_b = torch.rand(16, 8, dtype=dtype, device=device)
    lora_layer.set_lora(active_slot, lora_a=lora_a, lora_b=lora_b)

    inputs, index_mapping, prompt_mapping = create_random_inputs(
        active_lora_ids=[1],
        num_inputs=4,
        input_size=(1, 32),
        input_range=(0, 1),
        input_type=dtype,
        device=device,
    )
    lora_mapping = LoRAMapping(index_mapping, prompt_mapping, is_prefill=stage)
    punica_wrapper.update_metadata(lora_mapping, id_to_index, max_loras, 512)

    lora_result = lora_layer(torch.cat(inputs))[0]

    expected_results = []
    for input_ in inputs:
        result = layer(input_)[0]
        result += input_ @ lora_a.T @ lora_b.T
        expected_results.append(result)

    rtol, atol = TOLERANCES[lora_result.dtype]
    torch.testing.assert_close(
        lora_result, torch.cat(expected_results), rtol=rtol, atol=atol
    )

    merged_layer = OffsetReplicatedLinear(32, 16, bias=False, params_dtype=dtype)
    merged_layer.weight.data = layer.weight.data.clone()
    merged_layer.weight.data.add_(lora_b @ lora_a)
    merged_result = merged_layer(torch.cat(inputs))[0]

    torch.testing.assert_close(lora_result, merged_result, rtol=rtol, atol=atol)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA compressor projection")
def test_dsv4_compressor_projections_apply_lora_with_fp32_output(
    default_vllm_config, dist_init
):
    """V4's main and indexer compressor closures must call `fused_wkv_wgate`,
    so its adapter reaches the FP32 kv_score."""
    from vllm.models.deepseek_v4.attention import DeepseekV4Attention
    from vllm.models.deepseek_v4.compressor import DeepseekV4CompressorKVScoreLinear

    torch.manual_seed(0)
    tokens, columns, rank = 17, 256, 8
    config = LoRAConfig(max_loras=2, max_lora_rank=rank, lora_dtype=torch.bfloat16)
    with torch.device("cuda"), torch.inference_mode():
        x = torch.randn(tokens, columns, dtype=torch.bfloat16)

        def kv_scores(main, indexer):
            attention = SimpleNamespace(
                aux_stream_list=None,
                ln_events=[torch.cuda.Event() for _ in range(4)],
                compressor=SimpleNamespace(fused_wkv_wgate=main),
                indexer=SimpleNamespace(
                    weights_proj=lambda values: (values[:, :1], None),
                    compressor=SimpleNamespace(fused_wkv_wgate=indexer),
                ),
                _fused_wqa_wkv_gemm=lambda values: values,
            )
            _, kv_score, indexer_kv_score, _ = (
                DeepseekV4Attention._run_parallel_input_projections(attention, x)
            )
            return kv_score, indexer_kv_score

        # Per-slice output size of the main and the indexer compressor.
        sizes = (256, 128)
        bases = []
        for size in sizes:
            base = DeepseekV4CompressorKVScoreLinear(
                columns,
                [size, size],
                bias=False,
                return_bias=False,
                disable_tp=True,
                params_dtype=torch.bfloat16,
            )
            base.weight.copy_(torch.randn_like(base.weight) / columns**0.5)
            bases.append(base)
        baselines = kv_scores(*bases)
        for base, baseline in zip(bases, baselines):
            reference = torch.mm(x, base.weight.T, out_dtype=torch.float32)
            torch.testing.assert_close(baseline, reference, rtol=0, atol=0)

        punica = get_punica_wrapper(tokens, tokens, x.device, lora_config=config)
        layers = []
        for base, size in zip(bases, sizes):
            layer = from_layer(base, 2, config, ["wkv", "wgate"])
            layer.set_mapping(punica)
            a = [torch.randn(rank, columns, dtype=torch.bfloat16) / columns**0.5] * 2
            b = [torch.randn(size, rank, dtype=torch.bfloat16)] * 2
            layer.set_lora(0, a, b)
            layers.append(layer)
        ids = [i % 3 for i in range(tokens)]
        punica.update_metadata(LoRAMapping(ids, [1], is_prefill=True), [1, 2], 3, 128)

        for actual, layer, baseline in zip(kv_scores(*layers), layers, baselines):
            expected = layer(x)
            assert not torch.allclose(expected, baseline, rtol=0.02, atol=0.02)
            torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA grouped projection")
def test_dsv4_grouped_o_projection_applies_each_tokens_adapter(
    default_vllm_config, dist_init
):
    """Every DeepSeek-V4 CUDA o_proj must run `wo_a.grouped_forward`, so the
    adapter on `wo_a` is applied."""
    from vllm.models.deepseek_v4.common.grouped_wo_a import DeepseekV4GroupedWoA
    from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import (
        DeepseekV4FlashInferMLAAttention,
        DeepseekV4FlashInferSM120Attention,
    )
    from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention
    from vllm.models.deepseek_v4.nvidia.ops.o_proj import deep_gemm_fp8_o_proj

    torch.manual_seed(0)
    groups, tokens, columns, outputs, rank = 4, 17, 256, 128, 8
    config = LoRAConfig(max_loras=2, max_lora_rank=rank, lora_dtype=torch.bfloat16)
    backends = (
        DeepseekV4FlashMLAAttention,
        DeepseekV4FlashInferMLAAttention,
        DeepseekV4FlashInferSM120Attention,
    )
    with torch.device("cuda"), torch.inference_mode():
        base = DeepseekV4GroupedWoA(
            columns,
            groups * outputs,
            n_groups=groups,
            bias=False,
            params_dtype=torch.bfloat16,
            return_bias=False,
        )
        base.weight.copy_(torch.randn_like(base.weight) / columns**0.5)
        o = torch.randn(tokens, groups * 2, 128, dtype=torch.bfloat16)
        positions = torch.arange(tokens)
        angles = torch.randn(tokens, 32)
        cache = torch.cat((angles.cos(), angles.sin()), dim=1)
        kwargs = dict(
            n_groups=groups,
            heads_per_group=2,
            nope_dim=64,
            rope_dim=64,
            o_lora_rank=outputs,
            einsum_recipe=(1, 128, 128),
            tma_aligned_scales=False,
        )

        def o_proj(backend, wo_a):
            attention = SimpleNamespace(
                wo_a=wo_a,
                wo_b=torch.nn.Identity(),
                rotary_emb=SimpleNamespace(cos_sin_cache=cache),
                n_local_groups=groups,
                n_local_heads=groups * 2,
                nope_head_dim=64,
                rope_head_dim=64,
                o_lora_rank=outputs,
                _einsum_recipe=(1, 128, 128),
                _tma_aligned_scales=False,
            )
            return backend._o_proj(attention, o, positions)

        baseline = deep_gemm_fp8_o_proj(
            o, positions, cache, base, torch.nn.Identity(), **kwargs
        )
        for backend in backends:
            torch.testing.assert_close(o_proj(backend, base), baseline, rtol=0, atol=0)

        layer = from_layer(base, 2, config, [])
        punica = get_punica_wrapper(
            tokens, tokens, base.weight.device, lora_config=config
        )
        layer.set_mapping(punica)
        layer.set_lora(
            0,
            torch.randn(rank, columns, dtype=torch.bfloat16) / columns**0.5,
            torch.randn(groups * outputs, rank, dtype=torch.bfloat16),
        )
        ids = [i % 3 for i in range(tokens)]
        punica.update_metadata(LoRAMapping(ids, [1], is_prefill=True), [1, 2], 3, 128)
        expected = layer.grouped_forward(o, positions, cache, **kwargs).flatten(1)
        assert not torch.allclose(expected, baseline, rtol=0.02, atol=0.02)
        for backend in backends:
            torch.testing.assert_close(
                o_proj(backend, layer), expected, rtol=0.02, atol=0.02
            )


def test_dsv4_rope_quant_is_off_with_lora():
    """RopeQuant writes only FP8 attention output, which wo_a's adapter can't use."""
    from vllm.config import VllmConfig
    from vllm.models.deepseek_v4.nvidia.ops.o_proj import rope_quant_unsupported_reason

    vllm_config = object.__new__(VllmConfig)
    vllm_config.lora_config = LoRAConfig(max_lora_rank=8)
    reason = rope_quant_unsupported_reason(torch.nn.Module(), vllm_config)
    assert reason is not None and "LoRA" in reason


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA LoRA projection")
def test_layer_submax_rank_tracking_and_torch_compile(default_vllm_config, dist_init):
    """Per-layer sub-max tracking keeps uniform full-rank unmasked (even with
    unused slots) and switches dynamically with torch.compile without retrace."""
    torch.manual_seed(0)
    max_loras, max_rank, hidden_size, out_size, num_tokens = 4, 64, 128, 128, 16
    config = LoRAConfig(
        max_loras=max_loras, max_lora_rank=max_rank, lora_dtype=torch.bfloat16
    )

    with torch.device("cuda"), torch.inference_mode():
        base_merged = MergedColumnParallelLinear(
            hidden_size,
            [out_size, out_size],
            bias=False,
            disable_tp=True,
            params_dtype=torch.bfloat16,
        )
        base_merged.weight.normal_(0, 0.02)
        layer = from_layer(base_merged, max_loras, config, ["gate_proj", "up_proj"])
        assert isinstance(layer, MergedColumnParallelLinearWithLoRA)
        punica = get_punica_wrapper(
            num_tokens, num_tokens, base_merged.weight.device, lora_config=config
        )
        layer.set_mapping(punica)

        assert layer._has_submax_a_ranks_cpu is not None
        assert layer._has_submax_b_ranks_cpu is not None
        assert not layer._has_submax_a_ranks_cpu.item()
        assert not layer._has_submax_b_ranks_cpu.item()

        # 1) Single full-rank adapter (3 unused slots) -> stays False.
        a_full = [
            torch.randn(max_rank, hidden_size, dtype=torch.bfloat16) * 0.05
            for _ in range(2)
        ]
        b_full = [
            torch.randn(out_size, max_rank, dtype=torch.bfloat16) * 0.05
            for _ in range(2)
        ]
        layer.set_lora(0, a_full, b_full)
        assert not layer._has_submax_a_ranks_cpu.item()
        assert not layer._has_submax_b_ranks_cpu.item()

        # 2) Compile once while uniform full-rank, then verify dynamic sub-max
        #    transitions skip NaN-poisoned tails without recompiling.
        compiled_apply = torch.compile(layer.apply, fullgraph=True)
        punica.update_metadata(
            LoRAMapping((1,) * num_tokens, (1,)),
            [1, None, None, None],
            max_loras + 1,
            128,
        )
        x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16)
        base_out = layer.base_layer.quant_method.apply(layer.base_layer, x, None)
        ref_full = base_out + torch.cat(
            [
                (x @ a_full[0].T) @ b_full[0].T,
                (x @ a_full[1].T) @ b_full[1].T,
            ],
            dim=-1,
        )
        out_full = compiled_apply(x)
        torch.testing.assert_close(out_full, ref_full, rtol=3e-2, atol=2e-2)

        # Load sub-max + None-slice adapter into slot 1 -> flips to True.
        a_sub = torch.randn(8, hidden_size, dtype=torch.bfloat16) * 0.05
        b_sub = torch.randn(out_size, 8, dtype=torch.bfloat16) * 0.05
        layer.set_lora(1, [a_sub, None], [b_sub, None])
        assert layer._has_submax_a_ranks_cpu.item()
        assert layer._has_submax_b_ranks_cpu.item()
        # Poison padded rank tail of slot 1 directly in GPU buffer.
        layer.lora_a_stacked[0][1, 0, 8:, :].fill_(float("nan"))
        layer.lora_b_stacked[0][1, 0, :, 8:].fill_(float("nan"))
        layer.lora_a_stacked[1][1].fill_(float("nan"))
        layer.lora_b_stacked[1][1].fill_(float("nan"))

        punica.update_metadata(
            LoRAMapping((1,) * (num_tokens // 2) + (2,) * (num_tokens // 2), (1, 2)),
            [1, 2, None, None],
            max_loras + 1,
            128,
        )
        out_mixed = compiled_apply(x)
        assert not torch.isnan(out_mixed).any()
        half = num_tokens // 2
        ref_mixed_tail = base_out[half:] + torch.cat(
            [
                (x[half:] @ a_sub.T) @ b_sub.T,
                torch.zeros((half, out_size), dtype=torch.bfloat16),
            ],
            dim=-1,
        )
        torch.testing.assert_close(
            out_mixed[:half], ref_full[:half], rtol=3e-2, atol=2e-2
        )
        torch.testing.assert_close(
            out_mixed[half:], ref_mixed_tail, rtol=3e-2, atol=2e-2
        )

        # Overwrite slot 1 back to full rank -> flips cleanly back to False.
        layer.set_lora(1, a_full, b_full)
        assert not layer._has_submax_a_ranks_cpu.item()
        assert not layer._has_submax_b_ranks_cpu.item()
        out_restored = compiled_apply(x)
        torch.testing.assert_close(out_restored, ref_full, rtol=3e-2, atol=2e-2)

        # Deactivating a sub-max slot via clear_lora_ranks also clears tracking.
        layer.set_lora(1, [a_sub, a_sub], [b_sub, b_sub])
        assert layer._has_submax_a_ranks_cpu.item()
        assert layer._has_submax_b_ranks_cpu.item()
        layer.clear_lora_ranks(1)
        assert not layer._has_submax_a_ranks_cpu.item()
        assert not layer._has_submax_b_ranks_cpu.item()

        # Also check VocabParallelEmbeddingWithLoRA tracks B rank cleanly.
        emb_base = VocabParallelEmbedding(64, hidden_size, params_dtype=torch.bfloat16)
        emb_base.weight.normal_(0, 0.02)
        emb_lora = from_layer(emb_base, max_loras, config, [])
        assert isinstance(emb_lora, VocabParallelEmbeddingWithLoRA)
        emb_lora.set_lora(
            0,
            torch.randn(max_rank, 64, dtype=torch.bfloat16),
            torch.randn(hidden_size, max_rank, dtype=torch.bfloat16),
        )
        assert emb_lora._has_submax_b_ranks_cpu is not None
        assert not emb_lora._has_submax_b_ranks_cpu.item()
        emb_lora.set_lora(
            1,
            torch.randn(8, 64, dtype=torch.bfloat16),
            torch.randn(hidden_size, 8, dtype=torch.bfloat16),
        )
        assert emb_lora._has_submax_b_ranks_cpu.item()
        emb_lora.reset_lora(1)
        assert not emb_lora._has_submax_b_ranks_cpu.item()
