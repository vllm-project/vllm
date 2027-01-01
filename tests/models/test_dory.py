# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""CPU checks of Dory math and loading, with a reference attention backend."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from huggingface_hub.errors import StrictDataclassClassValidationError
from torch import nn

from vllm.config import (
    CompilationConfig,
    DeviceConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import parallel_state
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.models import dory
from vllm.model_executor.models.utils import extract_layer_index
from vllm.transformers_utils.configs.dory import DoryConfig


class ReferenceAttention(nn.Module):
    """Single-request causal GQA, including sliding-window and decode caching."""

    def __init__(self, num_heads, head_size, scale, num_kv_heads, **kwargs):
        super().__init__()
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads
        self.head_size, self.scale = head_size, scale
        self.prefix = kwargs["prefix"]
        self.window = kwargs["per_layer_sliding_window"]
        self.keys = self.values = None

    def forward(self, q, k, v):
        q = q.view(-1, self.num_heads, self.head_size).transpose(0, 1)
        k = k.view(-1, self.num_kv_heads, self.head_size).transpose(0, 1)
        v = v.view(-1, self.num_kv_heads, self.head_size).transpose(0, 1)
        offset = self.start_pos
        self.keys = (
            k if self.keys is None else torch.cat((self.keys[:, :offset], k), dim=1)
        )
        self.values = (
            v if self.values is None else torch.cat((self.values[:, :offset], v), dim=1)
        )
        key_pos = torch.arange(self.keys.shape[1])
        query_pos = torch.arange(offset, offset + q.shape[1])[:, None]
        mask = key_pos <= query_pos
        if self.window is not None:
            mask &= key_pos > query_pos - self.window
        out = torch.nn.functional.scaled_dot_product_attention(
            q, self.keys, self.values, attn_mask=mask, scale=self.scale, enable_gqa=True
        )
        return out.transpose(0, 1).reshape(-1, self.num_heads * self.head_size)


@pytest.fixture
def model_factory(monkeypatch):
    # Keep the actual vLLM linear/embedding modules and their weight loaders.
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)
    )
    monkeypatch.setattr(dory, "Attention", ReferenceAttention)
    vc = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(mode=0, custom_ops=["none"]),
    )

    def build(*, hf_overrides=None, quant_config=None, **overrides):
        kwargs = dict(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            num_hidden_layers=8,
            n_input_layers=2,
            n_recurrent_layers=4,
            n_output_layers=2,
            n_recurrent_loops=3,
            max_position_embeddings=32,
            layer_types=["sliding_attention", "mlp"] * 3 + ["full_attention", "mlp"],
            sliding_window=3,
            rope_parameters={
                kind: {
                    "rope_type": "default",
                    "rope_theta": theta,
                    "partial_rotary_factor": 1.0,
                }
                for kind, theta in (
                    ("sliding_attention", 100),
                    ("full_attention", 10000),
                )
            },
        )
        kwargs.update(overrides)
        cfg = DoryConfig(**kwargs)
        cfg.update(hf_overrides or {})
        vc.model_config = SimpleNamespace(
            hf_config=cfg, head_dtype=None, dtype=torch.float32
        )
        vc.quant_config = quant_config
        with set_current_vllm_config(vc):
            model = dory.DoryForCausalLM(vllm_config=vc)

        def set_cache_positions(module, args):
            # Emulate the runner's slot mapping for contiguous request tokens.
            for cache in module.modules():
                if isinstance(cache, ReferenceAttention):
                    cache.start_pos = int(args[1][0])

        model.register_forward_pre_hook(set_cache_positions)
        return model

    with set_current_vllm_config(vc):
        yield build


def _prepare_for_inference(model):
    # CPU kernels may pack or replace weights, so run after all weight updates.
    for module in model.modules():
        quant_method = getattr(module, "quant_method", None)
        if isinstance(quant_method, QuantizeMethodBase):
            quant_method.process_weights_after_loading(module)


def test_invalid_loop_override_is_rejected_before_model_creation(model_factory):
    with pytest.raises(StrictDataclassClassValidationError, match="n_recurrent_loops"):
        model_factory(hf_overrides={"n_recurrent_loops": 0})


@pytest.mark.parametrize("num_loops", [3, 27])
@torch.inference_mode()
def test_chunked_prefill_and_decode_keep_loop_caches_separate(model_factory, num_loops):
    model = model_factory(n_recurrent_loops=num_loops)
    torch.manual_seed(0)
    for param in model.parameters():
        param.normal_(std=0.02)
    _prepare_for_inference(model)
    tokens, positions = torch.arange(7), torch.arange(7)
    expected = model(tokens, positions)
    caches = [m for m in model.modules() if isinstance(m, ReferenceAttention)]
    # Two outer attention layers + two shared recurrent layers per loop.
    assert (
        len(caches)
        == len({extract_layer_index(m.prefix) for m in caches})
        == (2 + 2 * num_loops)
    )
    for cache in caches:
        assert cache.keys is not None
        assert cache.keys.shape[1] == len(tokens)
        cache.keys = cache.values = None
    actual = torch.cat(
        [model(tokens[:3], positions[:3])]
        + [model(tokens[i : i + 1], positions[i : i + 1]) for i in range(3, 7)]
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("cache_mode", ["per_loop", "last_loop"])
def test_loop_count_does_not_duplicate_projection_parameters(model_factory, cache_mode):
    single_loop = model_factory(n_recurrent_loops=1)
    many_loops = model_factory(n_recurrent_loops=27, recurrent_kv_cache_mode=cache_mode)
    assert {name: p.shape for name, p in single_loop.named_parameters()} == {
        name: p.shape for name, p in many_loops.named_parameters()
    }


@pytest.mark.parametrize("num_loops", [1, 3])
@torch.inference_mode()
def test_last_loop_kv_matches_final_loop_history(model_factory, num_loops):
    """Reuse final-loop history while preserving current-loop KV within a chunk."""
    shared = model_factory(
        n_recurrent_loops=num_loops, recurrent_kv_cache_mode="last_loop"
    )
    reference = model_factory(n_recurrent_loops=num_loops)
    torch.manual_seed(0)
    for param in shared.parameters():
        param.normal_(std=0.02)
    reference.load_state_dict(shared.state_dict())
    _prepare_for_inference(shared)
    _prepare_for_inference(reference)
    assert sum(isinstance(m, ReferenceAttention) for m in shared.modules()) == 4
    tokens = positions = torch.arange(7)
    # Include prefill chunks, decode, and history beyond the sliding window.
    for start, end in ((0, 3), (3, 4), (4, 7)):
        expected = reference(tokens[start:end], positions[start:end])
        actual = shared(tokens[start:end], positions[start:end])
        torch.testing.assert_close(actual, expected)
        for layer, ref_layer in zip(shared.backbone.layers, reference.backbone.layers):
            if not layer.is_attention:
                continue
            cache, final = layer.mixer.attn[0], ref_layer.mixer.attn[-1]
            assert cache.keys.shape[1] == end
            torch.testing.assert_close(cache.keys, final.keys)
            torch.testing.assert_close(cache.values, final.values)
            # Next step, every reference loop starts from final-loop history.
            for ref_cache in ref_layer.mixer.attn:
                ref_cache.keys = final.keys.clone()
                ref_cache.values = final.values.clone()


@pytest.mark.parametrize("reverse", [False, True])
@torch.inference_mode()
def test_split_scales_load_independently_in_either_order(model_factory, reverse):
    model = model_factory()
    prefix = "backbone.layers.1.mixer"
    gate, up = torch.arange(24.0), torch.arange(24.0) + 100
    head = torch.arange(32 * 16.0).reshape(32, 16) / 512
    scale = torch.linspace(0.01, 0.03, 32)
    weights = [
        (f"{prefix}.suv_gate", gate),
        ("lm_head.weight", head),
        (f"{prefix}.suv_up", up),
        ("lm_head.logit_scale", scale),
    ]
    if reverse:
        weights.reverse()
    loaded = set()
    for name, tensor in weights:
        loaded_now = model.load_weights([(name, tensor)])
        assert loaded_now == {name}
        loaded |= loaded_now
    assert loaded == {name for name, _ in weights}
    torch.testing.assert_close(model.backbone.layers[1].mixer.suv_gate, gate)
    torch.testing.assert_close(model.backbone.layers[1].mixer.suv_up, up)
    torch.testing.assert_close(model.lm_head.weight[:32], head)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_logits_apply_vocab_scale_after_projection(model_factory, monkeypatch, dtype):
    model = model_factory().to(dtype)
    monkeypatch.setattr(model.logits_processor, "_gather_logits", lambda logits: logits)
    torch.manual_seed(0)
    head = torch.randn(32, 16, dtype=dtype)
    scale = torch.linspace(0.01, 0.03, 32).to(dtype)
    hidden = torch.randn(3, 16, dtype=dtype)
    model.load_weights([("lm_head.weight", head), ("lm_head.logit_scale", scale)])
    _prepare_for_inference(model)
    expected = torch.nn.functional.linear(hidden, head).float() * (
        scale.float() / model.config.initializer_range
    )
    torch.testing.assert_close(model.compute_logits(hidden), expected)


@torch.inference_mode()
def test_exported_qkv_and_mlp_weights_load_in_correct_order(model_factory):
    model = model_factory()
    attn = "backbone.layers.0.mixer"
    mlp = "backbone.layers.1.mixer"
    pieces = [
        (f"{attn}.q_proj.weight", torch.full((16, 16), 1.0)),
        (f"{attn}.k_proj.weight", torch.full((8, 16), 2.0)),
        (f"{attn}.v_proj.weight", torch.full((8, 16), 3.0)),
        (f"{mlp}.gate_proj.weight", torch.full((24, 16), 4.0)),
        (f"{mlp}.up_proj.weight", torch.full((24, 16), 5.0)),
    ]
    loaded = model.load_weights(reversed(pieces))
    assert loaded == {f"{attn}.qkv_proj.weight", f"{mlp}.gate_up_proj.weight"}
    torch.testing.assert_close(
        model.backbone.layers[0].mixer.qkv_proj.weight,
        torch.cat([w for _, w in pieces[:3]]),
    )
    torch.testing.assert_close(
        model.backbone.layers[1].mixer.gate_up_proj.weight,
        torch.cat([w for _, w in pieces[3:]]),
    )


@pytest.mark.parametrize(
    "name,shape",
    [
        ("backbone.layers.0.mixer.q_proj.weight", (32, 16)),
        ("backbone.layers.1.mixer.gate_proj.weight", (32, 16)),
        ("backbone.layers.1.mixer.down_proj.weight", (16, 32)),
        ("backbone.layers.1.mixer.suv_gate", (32,)),
    ],
)
def test_weight_loader_rejects_silent_truncation(model_factory, name, shape):
    model = model_factory()
    with pytest.raises(ValueError, match="expected shape"):
        model.load_weights([(name, torch.zeros(shape))])


@pytest.fixture(params=["mxfp8", "nvfp4"])
def quantized_model(request, monkeypatch, model_factory):
    from vllm.model_executor.layers.quantization import modelopt
    from vllm.model_executor.layers.quantization.compressed_tensors import (
        compressed_tensors,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        compressed_tensors_w8a8_mxfp8,
    )

    # Exercise real parameter allocation and loaders without requiring GPU kernels.
    kernel = SimpleNamespace(input_quant_key=lambda: None)
    monkeypatch.setattr(modelopt, "select_linear_kernel", lambda *a, **kw: kernel)
    monkeypatch.setattr(
        compressed_tensors_w8a8_mxfp8,
        "init_mxfp8_linear_kernel",
        lambda **kw: kernel,
    )
    CompressedTensorsConfig = compressed_tensors.CompressedTensorsConfig
    monkeypatch.setattr(
        CompressedTensorsConfig, "_check_scheme_supported", lambda *a: None
    )
    if request.param == "nvfp4":
        quant = modelopt.ModelOptNvFp4Config(
            quant_method="W4A16_NVFP4", is_checkpoint_nvfp4_serialized=True
        )
    else:
        quant = CompressedTensorsConfig.from_config(
            {
                "format": "mxfp8-quantized",
                "config_groups": {
                    "weights": {
                        "targets": ["Linear"],
                        "weights": {
                            "num_bits": 8,
                            "type": "float",
                            "strategy": "group",
                            "group_size": 32,
                            "symmetric": True,
                            "dynamic": False,
                            "scale_dtype": "torch.uint8",
                        },
                    }
                },
            }
        )
    quant.packed_modules_mapping = dory.DoryForCausalLM.packed_modules_mapping
    return model_factory(
        quant_config=quant, hidden_size=64, intermediate_size=96, head_dim=32
    )


@torch.inference_mode()
def test_quantized_projection_weights_and_scales_load(quantized_model):
    """Packed columns, block scales and scalar scales retain every shard's values."""
    model = quantized_model
    cases = [
        (0, "qkv_proj", ["q_proj", "k_proj", "v_proj"], [64, 32, 32]),
        (1, "gate_up_proj", ["gate_proj", "up_proj"], [96, 96]),
        (0, "g_proj", ["g_proj"], [64]),
        (0, "o_proj", ["o_proj"], [64]),
        (1, "down_proj", ["down_proj"], [64]),
    ]
    for index, target, sources, rows in cases:
        prefix = f"backbone.layers.{index}.mixer"
        layer = model.get_submodule(f"{prefix}.{target}")
        for suffix in ("weight", "weight_scale", "weight_scale_2"):
            param = getattr(layer, suffix, None)
            if param is None:
                continue
            scalar = suffix == "weight_scale_2"
            pieces = [
                torch.full(
                    () if scalar else (n, param.shape[1]), i + 1, dtype=param.dtype
                )
                for i, n in enumerate(rows)
            ]
            loaded = model.load_weights(
                reversed(
                    list(
                        zip(
                            [f"{prefix}.{source}.{suffix}" for source in sources],
                            pieces,
                        )
                    )
                )
            )
            assert loaded == {f"{prefix}.{target}.{suffix}"}
            expected = torch.stack(pieces) if scalar else torch.cat(pieces)
            torch.testing.assert_close(param.float(), expected.float())


@pytest.mark.parametrize("suffix", ["weight", "weight_scale"])
def test_quantized_loader_rejects_oversized_shards(quantized_model, suffix):
    param = getattr(quantized_model.backbone.layers[0].mixer.qkv_proj, suffix)
    oversized = torch.zeros((65, param.shape[1]), dtype=param.dtype)
    with pytest.raises(ValueError, match="expected shape"):
        quantized_model.load_weights(
            [(f"backbone.layers.0.mixer.q_proj.{suffix}", oversized)]
        )


class _ThreadLocalTPGroup:
    """In-process multi-rank TP group for deterministic CPU parity checks."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._local = threading.local()
        self._barrier = threading.Barrier(world_size)
        self._buf: list[torch.Tensor | None] = [None] * world_size

    def set_rank(self, rank: int) -> None:
        self._local.rank = rank

    @property
    def rank_in_group(self) -> int:
        return self._local.rank

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        rank = self._local.rank
        self._buf[rank] = tensor.clone()
        self._barrier.wait()
        out = torch.stack(self._buf).sum(dim=0)  # type: ignore[arg-type]
        self._barrier.wait()
        return out

    def all_gather(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        rank = self._local.rank
        self._buf[rank] = tensor.clone()
        self._barrier.wait()
        out = torch.cat(self._buf, dim=dim)  # type: ignore[arg-type]
        self._barrier.wait()
        return out

    def gather(
        self, tensor: torch.Tensor, dst: int = 0, dim: int = -1
    ) -> torch.Tensor | None:
        rank = self._local.rank
        self._buf[rank] = tensor.clone()
        self._barrier.wait()
        out = torch.cat(self._buf, dim=dim) if rank == dst else None  # type: ignore[arg-type]
        self._barrier.wait()
        return out


def _export_hf_weights(model: dory.DoryForCausalLM) -> list[tuple[str, torch.Tensor]]:
    """Unpack fused TP=1 weights back into checkpoint-format weight tuples."""
    cfg = model.config
    q_size = cfg.num_attention_heads * cfg.head_dim
    kv_size = cfg.num_key_value_heads * cfg.head_dim
    exported: list[tuple[str, torch.Tensor]] = []
    for name, param in model.named_parameters():
        w = param.detach().clone()
        if name in ("backbone.embeddings.weight", "lm_head.weight"):
            exported.append((name, w[: cfg.vocab_size]))
        elif ".qkv_proj.weight" in name:
            q, k, v = w.split([q_size, kv_size, kv_size], dim=0)
            exported.append((name.replace(".qkv_proj.", ".q_proj."), q))
            exported.append((name.replace(".qkv_proj.", ".k_proj."), k))
            exported.append((name.replace(".qkv_proj.", ".v_proj."), v))
        elif ".gate_up_proj.weight" in name:
            gate, up = w.chunk(2, dim=0)
            exported.append((name.replace(".gate_up_proj.", ".gate_proj."), gate))
            exported.append((name.replace(".gate_up_proj.", ".up_proj."), up))
        else:
            exported.append((name, w))
    return exported


@pytest.mark.parametrize(
    "tp_size,num_heads,num_kv_heads",
    [(2, 4, 2), (4, 4, 2)],
)
@torch.inference_mode()
def test_tensor_parallel_matches_single_rank(
    model_factory, monkeypatch, tp_size, num_heads, num_kv_heads
):
    """End-to-end TP>1 forward and logits match TP=1 (including KV replication)."""
    ref = model_factory(
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        hidden_size=32,
        intermediate_size=48,
        head_dim=8,
        n_recurrent_loops=3,
    )
    torch.manual_seed(42)
    for param in ref.parameters():
        param.normal_(std=0.02)
    weights = _export_hf_weights(ref)
    _prepare_for_inference(ref)
    monkeypatch.setattr(ref.logits_processor, "_gather_logits", lambda logits: logits)

    tokens = torch.arange(6)
    positions = torch.arange(6)
    ref_hidden = ref(tokens, positions)
    ref_logits = ref.compute_logits(ref_hidden)

    tp_group = _ThreadLocalTPGroup(tp_size)
    monkeypatch.setattr(parallel_state, "_TP", tp_group)

    rank_models = []
    for rank in range(tp_size):
        tp_group.set_rank(rank)
        m = model_factory(
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            hidden_size=32,
            intermediate_size=48,
            head_dim=8,
            n_recurrent_loops=3,
        )
        loaded = m.load_weights(weights)
        assert loaded == {name for name, _ in m.named_parameters()}
        m.backbone.embeddings.use_fused_embedding = False
        _prepare_for_inference(m)
        rank_models.append(m)

    def _run_rank(rank: int):
        tp_group.set_rank(rank)
        m = rank_models[rank]
        with torch.inference_mode():
            hidden = m(tokens, positions)
            logits = m.compute_logits(hidden)
        return hidden, logits

    with ThreadPoolExecutor(max_workers=tp_size) as pool:
        results = list(pool.map(_run_rank, range(tp_size)))

    for hidden, logits in results:
        torch.testing.assert_close(hidden, ref_hidden, atol=2e-5, rtol=2e-4)
        torch.testing.assert_close(logits, ref_logits, atol=2e-5, rtol=2e-4)


def test_tensor_parallel_rejects_indivisible_dimensions(model_factory, monkeypatch):
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=4, rank_in_group=0)
    )
    with pytest.raises(ValueError, match="num_attention_heads"):
        model_factory(num_attention_heads=6, num_key_value_heads=2)
    with pytest.raises(ValueError, match="num_key_value_heads"):
        model_factory(num_attention_heads=12, num_key_value_heads=6)
    with pytest.raises(ValueError, match="intermediate_size"):
        model_factory(
            num_attention_heads=4, num_key_value_heads=2, intermediate_size=26
        )


@torch.inference_mode()
def test_quantized_tp2_weight_loading(monkeypatch, model_factory):
    """TP=2 weight shape checks and sharding work for MXFP8 quantized Dory."""
    from vllm.model_executor.layers.quantization.compressed_tensors import (
        compressed_tensors,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        compressed_tensors_w8a8_mxfp8,
    )

    kernel = SimpleNamespace(input_quant_key=lambda: None)
    monkeypatch.setattr(
        compressed_tensors_w8a8_mxfp8,
        "init_mxfp8_linear_kernel",
        lambda **kw: kernel,
    )
    CompressedTensorsConfig = compressed_tensors.CompressedTensorsConfig
    monkeypatch.setattr(
        CompressedTensorsConfig, "_check_scheme_supported", lambda *a, **kw: True
    )
    quant = CompressedTensorsConfig.from_config(
        {
            "format": "mxfp8-quantized",
            "config_groups": {
                "weights": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "group",
                        "group_size": 32,
                        "symmetric": True,
                        "dynamic": False,
                        "scale_dtype": "torch.uint8",
                    },
                }
            },
        }
    )
    quant.packed_modules_mapping = dory.DoryForCausalLM.packed_modules_mapping
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=2, rank_in_group=1)
    )
    model = model_factory(
        quant_config=quant,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
    )
    attn = "backbone.layers.0.mixer"
    mlp = "backbone.layers.1.mixer"
    g_dtype = model.backbone.layers[0].mixer.g_proj.weight.dtype
    o_dtype = model.backbone.layers[0].mixer.o_proj.weight.dtype
    d_dtype = model.backbone.layers[1].mixer.down_proj.weight.dtype
    full_g = (torch.arange(128 * 64) % 7).reshape(128, 64).to(g_dtype)
    full_g_scale = (torch.arange(128 * 2) % 251).reshape(128, 2).to(torch.uint8)
    full_o = (torch.arange(64 * 128) % 7).reshape(64, 128).to(o_dtype)
    full_o_scale = (torch.arange(64 * 4) % 251).reshape(64, 4).to(torch.uint8)
    full_down = (torch.arange(64 * 128) % 7).reshape(64, 128).to(d_dtype)
    full_down_scale = (torch.arange(64 * 4) % 251).reshape(64, 4).to(torch.uint8)
    full_sqk = torch.arange(128.0)

    loaded = model.load_weights(
        [
            (f"{attn}.g_proj.weight", full_g),
            (f"{attn}.g_proj.weight_scale", full_g_scale),
            (f"{attn}.o_proj.weight", full_o),
            (f"{attn}.o_proj.weight_scale", full_o_scale),
            (f"{attn}.sqk", full_sqk),
            (f"{mlp}.down_proj.weight", full_down),
            (f"{mlp}.down_proj.weight_scale", full_down_scale),
        ]
    )
    assert loaded == {
        f"{attn}.g_proj.weight",
        f"{attn}.g_proj.weight_scale",
        f"{attn}.o_proj.weight",
        f"{attn}.o_proj.weight_scale",
        f"{attn}.sqk",
        f"{mlp}.down_proj.weight",
        f"{mlp}.down_proj.weight_scale",
    }
    torch.testing.assert_close(model.backbone.layers[0].mixer.sqk, full_sqk[64:])
    torch.testing.assert_close(
        model.backbone.layers[0].mixer.g_proj.weight.float(), full_g[64:].float()
    )
    torch.testing.assert_close(
        model.backbone.layers[0].mixer.g_proj.weight_scale, full_g_scale[64:]
    )
    torch.testing.assert_close(
        model.backbone.layers[0].mixer.o_proj.weight.float(), full_o[:, 64:].float()
    )
    torch.testing.assert_close(
        model.backbone.layers[0].mixer.o_proj.weight_scale, full_o_scale[:, 2:]
    )
    torch.testing.assert_close(
        model.backbone.layers[1].mixer.down_proj.weight.float(),
        full_down[:, 64:].float(),
    )
    torch.testing.assert_close(
        model.backbone.layers[1].mixer.down_proj.weight_scale, full_down_scale[:, 2:]
    )


@torch.inference_mode()
def test_per_channel_fp8_tp2_weight_loading(monkeypatch, model_factory):
    """Per-channel FP8 weight_scale on row-parallel layers stays unsharded at TP>1."""
    from vllm.model_executor.layers.quantization.compressed_tensors import (
        compressed_tensors,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        compressed_tensors_w8a8_fp8,
    )

    kernel = SimpleNamespace(input_quant_key=lambda: None)
    monkeypatch.setattr(
        compressed_tensors_w8a8_fp8,
        "init_fp8_linear_kernel",
        lambda **kw: kernel,
    )
    CompressedTensorsConfig = compressed_tensors.CompressedTensorsConfig
    monkeypatch.setattr(
        CompressedTensorsConfig, "_check_scheme_supported", lambda *a, **kw: True
    )
    quant = CompressedTensorsConfig.from_config(
        {
            "format": "float-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "channel",
                        "symmetric": True,
                        "dynamic": False,
                    },
                    "input_activations": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "token",
                        "symmetric": True,
                        "dynamic": True,
                    },
                }
            },
        }
    )
    quant.packed_modules_mapping = dory.DoryForCausalLM.packed_modules_mapping
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=2, rank_in_group=1)
    )
    model = model_factory(
        quant_config=quant,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
    )
    attn = "backbone.layers.0.mixer"
    mlp = "backbone.layers.1.mixer"
    o_scale = torch.linspace(0.1, 1.0, 64).reshape(64, 1)
    down_scale = torch.linspace(1.1, 2.0, 64).reshape(64, 1)
    g_scale = torch.linspace(2.1, 3.0, 128).reshape(128, 1)
    q_scale = torch.linspace(3.1, 4.0, 128).reshape(128, 1)
    k_scale = torch.linspace(4.1, 5.0, 64).reshape(64, 1)
    v_scale = torch.linspace(5.1, 6.0, 64).reshape(64, 1)

    loaded = model.load_weights(
        [
            (f"{attn}.q_proj.weight_scale", q_scale),
            (f"{attn}.k_proj.weight_scale", k_scale),
            (f"{attn}.v_proj.weight_scale", v_scale),
            (f"{attn}.g_proj.weight_scale", g_scale),
            (f"{attn}.o_proj.weight_scale", o_scale),
            (f"{mlp}.down_proj.weight_scale", down_scale),
        ]
    )
    assert loaded == {
        f"{attn}.qkv_proj.weight_scale",
        f"{attn}.g_proj.weight_scale",
        f"{attn}.o_proj.weight_scale",
        f"{mlp}.down_proj.weight_scale",
    }
    torch.testing.assert_close(
        model.backbone.layers[0].mixer.g_proj.weight_scale, g_scale[64:]
    )
    torch.testing.assert_close(
        model.backbone.layers[0].mixer.o_proj.weight_scale, o_scale
    )
    torch.testing.assert_close(
        model.backbone.layers[1].mixer.down_proj.weight_scale, down_scale
    )
    with pytest.raises(ValueError, match="expected shape"):
        model.load_weights([(f"{attn}.o_proj.weight_scale", torch.zeros(64, 2))])
