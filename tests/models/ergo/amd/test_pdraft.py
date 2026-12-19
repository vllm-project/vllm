# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's DSpark draft layers as persistent launches (`--monokernel`, TP8,
CDNA4) against the stock DSpark draft layers: the serving class
`ErgoAmdMonoQwen3DSparkForCausalLM` on random weights at the checkpoint's
shape, with real TRITON_ATTN metadata and KV caches. Each draft step of 1 or 2
requests runs twice on the same caches: on the stock layers, then on the
launches.

- Every layer's query, the k / v the launches insert into the KV cache and the
  final hidden states are within twice the stock layers' own spread for
  embeddings 1 ulp away (bf16 rounding in another order), and nothing else of
  the caches is written.
- A repeated step of either width is bit-identical, and the guard saw no
  failure.
- With the `amd_kernels` drafter routes on, the class keeps their draft-block
  attention kernel on the layers (both sides); the launches call it without
  k / v."""

import importlib
import json
from unittest import mock

import pytest
import torch
import torch.distributed as dist

from vllm.platforms import current_platform

from ....distributed.eplb_utils import distributed_run, set_env_vars_and_device
from ....utils import multi_gpu_test

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm draft launches"
)

WORLD = 8
REQUEST_ROWS = 6  # a request's draft block
BLOCK = 32  # the drafter routes' attention kernel needs a multiple of 32

# Amazon-FMR/Ergo-dspark config.json; target_layer_ids within the tiny target
DSPARK = {
    "architectures": ["DSparkDraftModel"],
    "attention_bias": False,
    "block_size": 8,
    "bos_token_id": 2,
    "confidence_head_with_markov": True,
    "dflash_config": {
        "attention_mode": "gqa",
        "confidence_head_alpha": 1.0,
        "confidence_head_with_markov": True,
        "enable_confidence_head": True,
        "markov_head_type": "vanilla",
        "markov_rank": 256,
        "mask_token_id": 4,
        "projector_type": "dspark",
        "target_layer_ids": [0, 1, 2, 3],
    },
    "draft_vocab_size": 262144,
    "dtype": "bfloat16",
    "enable_confidence_head": True,
    "eos_token_id": 1,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 8192,
    "intermediate_size": 16384,
    "layer_types": ["sliding_attention"] * 5,
    "markov_head_type": "vanilla",
    "markov_rank": 256,
    "max_position_embeddings": 1048576,
    "max_window_layers": 5,
    "model_type": "qwen3",
    "num_attention_heads": 64,
    "num_hidden_layers": 5,
    "num_key_value_heads": 8,
    "num_target_layers": 4,
    "pad_token_id": 0,
    "rms_norm_eps": 1e-12,
    "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
    "rope_theta": 1000000,
    "sliding_window": 32768,
    "tie_word_embeddings": False,
    "use_sliding_window": True,
    "vocab_size": 262144,
}


def _rel(a, b) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _engine_config(root, routes: bool):
    from tests.models.ergo.amd import mono_reference as M
    from vllm.engine.arg_utils import EngineArgs

    for name, config in (("target", M.CONFIG), ("draft", DSPARK)):
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "config.json").write_text(json.dumps(config))
    return EngineArgs(
        model=str(root / "target"),
        tensor_parallel_size=WORLD,
        enable_expert_parallel=True,
        load_format="dummy",
        skip_tokenizer_init=True,
        max_model_len=M.CONFIG["max_position_embeddings"],
        block_size=BLOCK,
        enforce_eager=True,
        attention_backend="TRITON_ATTN",
        speculative_config={
            "method": "dspark",
            "model": str(root / "draft"),
            "num_speculative_tokens": REQUEST_ROWS,
        },
        kernel_config={"amd_kernels": {"enabled": routes}},
    ).create_engine_config()


class _Step:
    """One draft step of `requests` requests: TRITON_ATTN metadata of the draft
    layers (causal, as the checkpoint's layers are), KV caches with random
    context and the draft block's input ids."""

    def __init__(self, vc, names, requests: int, device) -> None:
        from tests.v1.attention.utils import (
            BatchSpec,
            create_common_attn_metadata,
            dense_kv_cache_views,
        )
        from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
        from vllm.v1.kv_cache_interface import AttentionSpec
        from vllm.v1.kv_cache_layout import KVCacheLayout

        g = torch.Generator().manual_seed(requests)
        query = [REQUEST_ROWS] * requests
        seq_lens = [int(torch.randint(40, 3000, (), generator=g)) + q for q in query]
        self.positions = torch.cat(
            [torch.arange(s - q, s) for s, q in zip(seq_lens, query)]
        ).to(device)
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=seq_lens, query_lens=query),
            BLOCK,
            device,
            arange_block_indices=True,
        )
        req = torch.arange(requests, device=device).repeat_interleave(REQUEST_ROWS)
        bt = common.block_table_tensor
        common.slot_mapping.copy_(
            bt[req, self.positions // BLOCK].long() * BLOCK + self.positions % BLOCK
        )
        self.slots = common.slot_mapping
        blocks = int(bt.max()) + 1
        spec = AttentionSpec(
            block_size=BLOCK, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
        )
        md = TritonAttentionBackend.get_builder_cls()(spec, names, vc, device).build(
            0, common
        )
        self.metadata = dict.fromkeys(names, md)
        self.slot_mapping = dict.fromkeys(names, self.slots)
        self.caches, self.init = {}, {}
        for name in names:
            raw = torch.zeros(blocks * spec.page_size_bytes, dtype=torch.int8)
            (view,) = dense_kv_cache_views(
                raw.to(device), spec, blocks, 1, KVCacheLayout.LBHNC
            )
            self.caches[name] = view
            self.init[name] = torch.randn(view.shape, generator=g).to(
                device, view.dtype
            )
        self.input_ids = torch.randint(
            0, DSPARK["vocab_size"], (len(req),), generator=g
        ).to(device)

    def run(self, vc, forward):
        """`forward` on the initial caches: (hidden states, caches after)."""
        from vllm.config import set_current_vllm_config
        from vllm.forward_context import set_forward_context
        from vllm.v1.worker.utils import bind_kv_cache

        for name, cache in self.caches.items():
            cache.copy_(self.init[name])
        bind_kv_cache(self.caches, vc.compilation_config.static_forward_context, [])
        with (
            set_current_vllm_config(vc),
            set_forward_context(
                self.metadata,
                vc,
                num_tokens=len(self.input_ids),
                slot_mapping=self.slot_mapping,
            ),
        ):
            out = forward(self.input_ids, self.positions)
        return out.clone(), {n: c.clone() for n, c in self.caches.items()}


def draft_layers_match_the_stock_layers(env, world_size, root, routes):
    set_env_vars_and_device(env)
    from pathlib import Path

    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import ensure_model_parallel_initialized
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM
    from vllm.models.ergo.amd.mono.common import guard
    from vllm.models.ergo.amd.pdraft.drafter import ErgoAmdMonoQwen3DSparkForCausalLM
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.workspace import init_workspace_manager

    rank = int(env["RANK"])
    device = torch.device("cuda", torch.accelerator.current_device_index())
    vc = _engine_config(Path(root) / f"rank{rank}", routes)
    with set_current_vllm_config(vc), torch.inference_mode():
        ensure_model_parallel_initialized(WORLD, 1)
        init_workspace_manager(device)
        with set_default_torch_dtype(torch.bfloat16), device:
            lm = ErgoAmdMonoQwen3DSparkForCausalLM(vllm_config=vc)
        # one seed on every rank: the replicated weights agree; matrices at
        # 1 / sqrt(fan-in), norm weights near 1
        g = torch.Generator(device=device).manual_seed(0)
        for _, p in lm.named_parameters():
            if p.dtype.is_floating_point:
                r = torch.randn(p.shape, generator=g, device=device)
                p.copy_(1 + 0.1 * r if p.dim() == 1 else r * p.shape[-1] ** -0.5)
        lm.process_weights_after_loading()
        layers = lm.draft_layers
        assert layers is not None
        names = lm.get_draft_kv_cache_layer_names()

        # the routes' draft-block attention kernel, counted: a route that
        # declines runs the stock attention, which would pass vacuously
        kernel = None
        if routes:
            swa = importlib.import_module(
                "amd_kernels.attention.swa_draft_block_bf16kv_gqa8_d128_w32k"
            )
            kernel = mock.patch.object(
                swa, "swa_draft_block_bf16kv", wraps=swa.swa_draft_block_bf16kv
            ).start()

        # every layer's query, and whether the attention took k / v
        seen: list[tuple[torch.Tensor, bool]] = []
        for layer in lm.model.layers:
            layer.self_attn.attn.register_forward_pre_hook(
                lambda m, a: seen.append((a[0].clone(), a[1] is not None))
            )

        def run(step, forward, embeds):
            seen.clear()
            out, kv = step.run(vc, lambda ids, pos: forward(lm, ids, pos, embeds))
            q = [q for q, _ in seen]
            took_kv = [t for _, t in seen]
            assert len(q) == len(names)
            # rows of the draft block (the inserted k / v), every layer
            rows = (step.slots // BLOCK, 0, step.slots % BLOCK)
            return out, q + [kv[n][rows] for n in names], kv, took_kv

        stock = Qwen3DSparkForCausalLM.forward
        first = {}
        for requests in (1, 2, 1, 2):
            step = _Step(vc, names, requests, device)
            tag = f"{requests} requests"
            emb = lm.model.embed_input_ids(step.input_ids)
            want, want_qkv, _, took_kv = run(step, stock, emb)
            assert all(took_kv), tag
            before = 0 if kernel is None else kernel.call_count
            got, got_qkv, got_kv, took_kv = run(step, type(lm).forward, emb)
            # the launches ran: the attention took no k / v, and with the
            # routes it was their kernel on every layer
            assert not any(took_kv), tag
            if kernel is not None:
                assert kernel.call_count - before == len(names), tag
            if requests in first:  # a repeat, another epoch
                assert torch.equal(got, first[requests][0]), tag
                assert all(
                    torch.equal(got_kv[n], first[requests][1][n]) for n in names
                ), tag
                continue
            first[requests] = (got, got_kv)
            # the floor: the stock layers on embeddings 1 ulp away
            g = torch.Generator(device=device).manual_seed(requests)
            up = torch.rand(emb.shape, generator=g, device=device) < 0.5
            far = torch.where(up, torch.inf, -torch.inf).to(emb.dtype)
            floor, floor_qkv, _, _ = run(step, stock, torch.nextafter(emb, far))
            for i, (a, b, f) in enumerate(zip(got_qkv, want_qkv, floor_qkv)):
                assert _rel(a, b) < 2 * _rel(f, b), (tag, i, _rel(a, b), _rel(f, b))
            assert _rel(got, want) < 2 * _rel(floor, want), tag
            # nothing else of the caches written
            for name in names:
                rows = (step.slots // BLOCK, 0, step.slots % BLOCK)
                kv = got_kv[name].clone()
                kv[rows] = step.init[name][rows]
                assert torch.equal(kv, step.init[name]), (tag, name)
        # a reload: new MLP weights reach the launches' copies
        g = torch.Generator(device=device).manual_seed(7)
        for layer in lm.model.layers:
            for p in (layer.mlp.gate_up_proj.weight, layer.mlp.down_proj.weight):
                r = torch.randn(p.shape, generator=g, device=device)
                p.copy_(r * p.shape[-1] ** -0.5)
        lm.process_weights_after_loading()
        step = _Step(vc, names, 1, device)
        emb = lm.model.embed_input_ids(step.input_ids)
        want, _, _, _ = run(step, stock, emb)
        got, _, _, took_kv = run(step, type(lm).forward, emb)
        up = torch.rand(emb.shape, generator=g, device=device) < 0.5
        far = torch.where(up, torch.inf, -torch.inf).to(emb.dtype)
        floor, _, _, _ = run(step, stock, torch.nextafter(emb, far))
        assert not any(took_kv)
        assert _rel(got, want) < 2 * _rel(floor, want), "after a reload"
        words = layers.epoch.cpu()
        assert all(int(words[i]) == 0 for i in guard.ERROR_WORDS), words
        peer = layers.peer.bytes
        assert peer is not None and not peer[: guard.FLAG_BYTES].any()
        dist.barrier()


@pytest.mark.parametrize("routes", [False, True], ids=["stock_attention", "routes"])
@multi_gpu_test(num_gpus=WORLD)
def test_draft_layers_match_the_stock_layers(tmp_path, routes):
    pytest.importorskip("flydsl")
    if routes:
        pytest.importorskip("amd_kernels")
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("the draft launches run on gfx950")
    distributed_run(draft_layers_match_the_stock_layers, WORLD, str(tmp_path), routes)
