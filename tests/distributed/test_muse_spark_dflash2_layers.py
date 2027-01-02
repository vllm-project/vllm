# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark's DFlash2 draft layers as one launch (`--monokernel`, TP8) against the
stock draft layers of the same model and an fp32 computation: eager, and as a captured
graph whose inputs change between replays as in a server.

Both paths round to bf16 (and the K / V to FP8) at many points, so the error of each is
taken against the fp32 result. All ranks must hold the same final rows: each picks its
draft tokens from its own copy."""

import dataclasses
import json
import os
from typing import Any

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.platforms import current_platform

from ..utils import multi_gpu_test
from .eplb_utils import distributed_run, set_env_vars_and_device

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="Muse Spark ROCm draft kernels"
)

WORLD, ROWS, LAYERS, WINDOW = 8, 8, 5, 2048
K_SCALE, V_SCALE = 0.5, 2.0
MAX_BLOCKS = 170
# Error of the final rows to fp32, as a multiple of the stock layers' own error, and
# the relative difference to the stock layers of the first layer's K / V.
ERROR_RATIO, KV_RTOL = 1.25, 3e-2

# The checkpoint's draft shape with a small vocabulary.
DRAFT: dict[str, Any] = {
    "architectures": ["DFlash2DraftModel"],
    "model_type": "qwen3",
    "attention_bias": False,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "pad_token_id": 2,
    "dflash_config": {
        "attention_mode": "gqa",
        "block_size": ROWS,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "final_logit_softcapping": 20,
        "mask_token_id": 510,
        "output_multiplier": 0.1767766952966369,
        "selector_rank": 256,
        "selector_top_k": 16,
        "target_layer_ids": [1, 16, 30, 44, 59],
    },
    "draft_vocab_size": 512,
    "vocab_size": 512,
    "dtype": "bfloat16",
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 8192,
    "intermediate_size": 28672,
    "is_causal": False,
    "layer_types": ["sliding_attention"] * LAYERS,
    "max_position_embeddings": 4096,
    "max_window_layers": LAYERS,
    "num_attention_heads": 64,
    "num_hidden_layers": LAYERS,
    "num_key_value_heads": 8,
    "num_target_layers": 62,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {"rope_theta": 500000, "rope_type": "default"},
    "sliding_window": WINDOW,
    "tie_word_embeddings": False,
    "use_sliding_window": True,
}

# Context lengths of the requests of each step (None: a request that only pads the
# graph): below and past the window, and at a page and a 64-key border.
STEPS: dict[int, list[list[int | None]]] = {
    1: [[2600], [40], [2112]],
    2: [[2600, 40], [2047, 2112], [500, None]],
}


def _load_draft(vllm_config: Any, device: torch.device, rank: int):
    """The draft model with random weights; a tensor-parallel shard differs by rank."""
    from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
    from vllm.utils.torch_utils import set_default_torch_dtype

    with set_default_torch_dtype(torch.bfloat16), device:
        lm = DFlash2Qwen3ForCausalLM(vllm_config=vllm_config)
    sharded = ("qkv_proj", "o_proj", "gate_up", "down_proj", "embed_tokens", "lm_head")
    with torch.no_grad():
        for i, (name, p) in enumerate(lm.named_parameters()):
            if not p.dtype.is_floating_point:
                continue
            seed = 1000 * i + (rank if any(s in name for s in sharded) else 0)
            generator = torch.Generator(device=device).manual_seed(seed)
            noise = torch.randn(p.shape, generator=generator, device=device)
            scale = p.shape[-1] ** -0.5
            if "embed_tokens" in name:
                scale = 1.0
            elif "o_proj" in name or "down_proj" in name:
                scale *= 0.3  # a residual that no layer replaces keeps rounding small
            elif p.dim() == 3:
                scale = 0.3  # base kernels
            p.copy_(1 + 0.1 * noise if p.dim() == 1 else noise * scale)
    lm.process_weights_after_loading()
    for layer in lm.model.layers:
        attn = layer.self_attn.attn
        attn._k_scale.fill_(K_SCALE)
        attn._v_scale.fill_(V_SCALE)
        attn._k_scale_float, attn._v_scale_float = K_SCALE, V_SCALE
    return lm


class _Step:
    """The device inputs of a draft step at fixed addresses, refilled by `fill`."""

    def __init__(self, lm: Any, vllm_config: Any, num_reqs: int, kv_fp8: bool) -> None:
        from tests.v1.attention.utils import dense_kv_cache_views
        from vllm.v1.kv_cache_interface import AttentionSpec
        from vllm.v1.kv_cache_layout import KVCacheLayout

        self.lm, self.config, self.n, self.kv_fp8 = lm, vllm_config, num_reqs, kv_fp8
        self.dev = torch.device("cuda", torch.accelerator.current_device_index())
        self.names = [layer.self_attn.attn.layer_name for layer in lm.model.layers]
        self.spec = AttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.uint8 if kv_fp8 else torch.bfloat16,
        )
        generator = torch.Generator().manual_seed(num_reqs)
        blocks = num_reqs * MAX_BLOCKS
        self.table = torch.randperm(blocks, generator=generator, dtype=torch.int32)
        self.table = self.table.view(num_reqs, MAX_BLOCKS).to(self.dev)
        rows = num_reqs * ROWS
        self.ids = torch.randint(0, 512, (rows,), generator=generator).to(self.dev)
        self.positions = torch.zeros(rows, dtype=torch.int64, device=self.dev)
        self.slots = torch.zeros(rows, dtype=torch.int64, device=self.dev)
        self.seq_lens = torch.zeros(num_reqs, dtype=torch.int32, device=self.dev)
        self.kv, self.kv_init, self.random = {}, {}, {}
        for name in self.names:
            raw = torch.zeros(
                blocks * self.spec.page_size_bytes, dtype=torch.int8, device=self.dev
            )
            (self.kv[name],) = dense_kv_cache_views(
                raw, self.spec, blocks, 1, KVCacheLayout.LBHNC
            )
            self.random[name] = torch.randn(self.kv[name].shape, generator=generator)

    def fill(self, contexts: list[int | None]) -> None:
        for name, cache in self.kv.items():
            values = self.random[name].to(self.dev)
            for r, context in enumerate(contexts):
                if context is not None and context >= WINDOW:
                    # Both sides of the window's edge must show in the output.
                    keys = torch.tensor([context - WINDOW, context - WINDOW + 1])
                    block = self.table[r, keys // 16]
                    values[block, 0, keys % 16, 128:] *= 100
            if self.kv_fp8:
                values = values.clamp(-448, 448).to(torch.float8_e4m3fn)
                values = values.view(torch.uint8)
            self.kv_init[name] = values.to(cache.dtype)
            cache.copy_(self.kv_init[name])
        for r, context in enumerate(contexts):
            rows = slice(ROWS * r, ROWS * r + ROWS)
            if context is None:
                self.positions[rows], self.slots[rows], self.seq_lens[r] = 0, -1, 0
                continue
            positions = torch.arange(context, context + ROWS, device=self.dev)
            self.positions[rows] = positions
            pages = self.table[r, positions // 16].long()
            self.slots[rows] = pages * 16 + positions % 16
            self.seq_lens[r] = context + ROWS

    def metadata(self, num_reqs: int) -> dict[str, Any]:
        """Attention metadata of the first `num_reqs` requests on the fixed tensors."""
        from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata

        lens = BatchSpec(
            seq_lens=[MAX_BLOCKS * 16] * num_reqs, query_lens=[ROWS] * num_reqs
        )
        common = dataclasses.replace(
            create_common_attn_metadata(lens, 16, self.dev),
            block_table_tensor=self.table[:num_reqs],
            seq_lens=self.seq_lens[:num_reqs],
            slot_mapping=self.slots[: num_reqs * ROWS],
            causal=False,
        )
        backend = self.lm.model.layers[0].self_attn.attn.attn_backend
        builder = backend.get_builder_cls()(
            self.spec, self.names, self.config, self.dev
        )
        return dict.fromkeys(self.names, builder.build(0, common))

    def forward(
        self, metadata: dict[str, Any], num_reqs: int, mode=CUDAGraphMode.NONE
    ) -> torch.Tensor:
        """The draft model on the first `num_reqs` requests."""
        from vllm.config import set_current_vllm_config
        from vllm.forward_context import set_forward_context
        from vllm.v1.worker.utils import bind_kv_cache

        rows = num_reqs * ROWS
        context = self.config.compilation_config.static_forward_context
        bind_kv_cache(self.kv, context, [])
        with (
            set_current_vllm_config(self.config),
            set_forward_context(
                metadata,
                self.config,
                num_tokens=rows,
                cudagraph_runtime_mode=mode,
                slot_mapping=dict.fromkeys(self.names, self.slots[:rows]),
            ),
        ):
            return self.lm(self.ids[:rows], self.positions[:rows], None)

    def query_kv(self, name: str, num_reqs: int) -> torch.Tensor:
        """The query rows' K / V in the cache; resets them to the initial values."""
        slots = self.slots[: num_reqs * ROWS]
        block, token = slots // 16, slots % 16
        got = self.kv[name][block, 0, token].clone()
        self.kv[name][block, 0, token] = self.kv_init[name][block, 0, token]
        return self.values(got)

    def values(self, cached: torch.Tensor) -> torch.Tensor:
        """Cache rows `[..., K | V]` as fp32 values."""
        if not self.kv_fp8:
            return cached.float()
        return cached.view(torch.float8_e4m3fn).float() * torch.tensor(
            [K_SCALE, V_SCALE], device=self.dev
        ).repeat_interleave(128)


def _exact(step: _Step, contexts: list[int]) -> torch.Tensor:
    """The draft layers in fp32 without any intermediate rounding: this rank's shards,
    partial results summed over the group. Reads the context K / V from the cache."""
    from vllm.distributed import get_tp_group

    group = get_tp_group().device_group

    def reduced(x: torch.Tensor) -> torch.Tensor:
        torch.distributed.all_reduce(x, group=group)
        return x

    def norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * weight.float()

    def convolve(x, delta, base):
        delta = delta.repeat_interleave(16, -1)
        previous = torch.zeros_like(x)
        previous[1:] = x[:-1]
        previous[::ROWS] = 0
        return (base[0] + delta[:, 0]) * x + (base[1] + delta[:, 1]) * previous

    model, rows = step.lm.model, len(contexts) * ROWS
    positions = step.positions[:rows]
    freq = 500000.0 ** (-torch.arange(0, 128, 2, device=step.dev).double() / 128)
    angle = (positions[:, None].double() * freq)[:, None]
    cos, sin = angle.cos().float(), angle.sin().float()

    def rope(x: torch.Tensor) -> torch.Tensor:
        a, b = x.chunk(2, -1)
        return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)

    def attention(layer: Any, h: torch.Tensor) -> torch.Tensor:
        attn, name = layer.self_attn, layer.self_attn.attn.layer_name
        q, k, v = (h @ attn.qkv_proj.weight.float().T).split([1024, 128, 128], -1)
        q = rope(norm(q.view(rows, 8, 128), attn.q_norm.weight))
        k = rope(norm(k.view(rows, 1, 128), attn.k_norm.weight))[:, 0]
        out = []
        for r, context in enumerate(contexts):
            keys = torch.arange(context, device=step.dev)
            old = step.values(
                step.kv_init[name][step.table[r, keys // 16], 0, keys % 16]
            )
            block = slice(ROWS * r, ROWS * r + ROWS)
            kk = torch.cat([old[:, :128], k[block]])
            vv = torch.cat([old[:, 128:], v[block]])
            age = positions[block, None] - torch.arange(context + ROWS, device=step.dev)
            score = torch.einsum("thd,kd->htk", q[block], kk) * 128**-0.5
            score = score.masked_fill(age >= WINDOW, float("-inf")).softmax(-1)
            out.append(torch.einsum("htk,kd->thd", score, vv).flatten(1))
        return torch.cat(out) @ attn.o_proj.weight.float().T

    def mlp(layer: Any, h: torch.Tensor) -> torch.Tensor:
        gate, up = (h @ layer.mlp.gate_up_proj.weight.float().T).chunk(2, -1)
        act = torch.nn.functional.silu(gate) * up
        return act @ layer.mlp.down_proj.weight.float().T

    residual = model.embed_input_ids(step.ids[:rows]).float()
    for layer in model.layers:
        for weight, conv, block in (
            (layer.input_layernorm.weight, layer.attention_conv, attention),
            (layer.post_attention_layernorm.weight, layer.mlp_conv, mlp),
        ):
            h = norm(residual, weight)
            delta = (h @ conv.kernel_projection.weight.float().T).view(rows, 2, 2, 512)
            base = conv.base_kernel.float()
            y = reduced(block(layer, convolve(h, delta[:, 0], base[0])))
            residual = residual + convolve(y, delta[:, 1], base[1])
    return norm(residual, model.norm.weight)


def _error(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got.float() - want.float()).norm() / want.float().norm())


def dflash2_layers_match_the_stock_layers(
    env: dict[str, str], world_size: int, root: str, kv_cache_dtype: str
) -> None:
    set_env_vars_and_device(env)
    os.environ["VLLM_ROCM_USE_AITER"] = "1"
    from tests.models.test_muse_spark_rocm_mono import (
        CHECKPOINT_TEXT,
        _checkpoint_config,
    )
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        KernelConfig,
        ModelConfig,
        ParallelConfig,
        SpeculativeConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import get_tp_group
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized
    from vllm.v1.worker.workspace import init_workspace_manager

    rocm_aiter_ops.refresh_env_variables()
    rank = int(env["RANK"])
    device = torch.device("cuda", torch.accelerator.current_device_index())
    paths = {}
    for name, config in (
        ("target", _checkpoint_config(CHECKPOINT_TEXT)),
        ("draft", DRAFT),
    ):
        paths[name] = os.path.join(root, f"rank{rank}", name)
        os.makedirs(paths[name], exist_ok=True)
        with open(os.path.join(paths[name], "config.json"), "w") as f:
            json.dump(config, f)
    model_config = ModelConfig(
        model=paths["target"],
        tokenizer_mode="skip",
        dtype="bfloat16",
        max_model_len=4096,
        language_model_only=True,
        enforce_eager=True,
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=world_size,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        parallel_config=parallel_config,
        speculative_config=SpeculativeConfig(
            model=paths["draft"],
            method="dflash",
            num_speculative_tokens=ROWS - 1,
            target_model_config=model_config,
            target_parallel_config=parallel_config,
        ),
        cache_config=CacheConfig(block_size=16, cache_dtype=kv_cache_dtype),
        attention_config=AttentionConfig(backend="TRITON_ATTN", use_non_causal=True),
        kernel_config=KernelConfig(monokernel=True),
    )
    with set_current_vllm_config(vllm_config), torch.inference_mode():
        ensure_model_parallel_initialized(world_size, 1)
        init_workspace_manager(device)
        lm = _load_draft(vllm_config, device, rank)
        mono = lm.mono
        assert mono is not None
        kv_fp8 = kv_cache_dtype != "auto"
        for num_reqs, steps in STEPS.items():
            step = _Step(lm, vllm_config, num_reqs, kv_fp8)
            step.fill(steps[0])
            metadata = {n: step.metadata(n) for n in range(1, num_reqs + 1)}
            lm.mono = None
            step.forward(metadata[num_reqs], num_reqs)
            lm.mono = mono
            # Before any eager step of the launch: the graph fills its own step table.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = step.forward(metadata[num_reqs], num_reqs, CUDAGraphMode.FULL)
            step.fill(steps[0])
            eager = step.forward(metadata[num_reqs], num_reqs).clone()
            for contexts in steps:
                real = num_reqs - contexts.count(None)
                rows = real * ROWS
                lm.mono = None
                step.fill(contexts)
                stock = step.forward(metadata[real], real).clone()
                stock_kv = [step.query_kv(name, real) for name in step.names]
                lm.mono = mono
                step.fill(contexts)
                graph.replay()
                torch.accelerator.synchronize()
                mono.health.poll(wait=True)
                hidden = out[:rows].clone()
                kv = [step.query_kv(name, real) for name in step.names]
                exact = _exact(step, contexts[:real])
                error, stock_error = _error(hidden, exact), _error(stock, exact)
                kv_error = _error(kv[0], stock_kv[0])
                errors = (
                    f"errors: {contexts} final rows {error:.4f}, stock "
                    f"{stock_error:.4f}, first K / V {kv_error:.4f}"
                )
                if rank == 0:
                    print(errors)
                assert error < ERROR_RATIO * stock_error and kv_error < KV_RTOL, errors
                for name in step.names:  # nothing else in the cache changed
                    assert torch.equal(step.kv[name], step.kv_init[name]), name
                if contexts is steps[0]:
                    assert _error(eager, exact) < ERROR_RATIO * stock_error
                first = hidden.clone()
                torch.distributed.broadcast(first, 0, group=get_tp_group().device_group)
                assert torch.equal(first, hidden), "ranks hold different final rows"
        mono.close()
        torch.distributed.barrier()


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@multi_gpu_test(num_gpus=WORLD)
def test_dflash2_layers_match_the_stock_layers(tmp_path, monkeypatch, kv_cache_dtype):
    """1 and 2 requests (the S = 8 / 16 builds) on the checkpoint's draft shape."""
    pytest.importorskip("flydsl")
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("the draft kernels run on gfx950")
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "cache"))
    distributed_run(
        dflash2_layers_match_the_stock_layers, WORLD, str(tmp_path), kv_cache_dtype
    )
