# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU weight prefetch for routed experts and dense layers."""

import itertools
import math
import random

import torch

from tests.conftest import VllmRunner
from tests.models.nemotron_shortcut.utils import make_config, save_checkpoint_config
from vllm import SamplingParams
from vllm.model_executor.model_loader import dummy_loader, weight_utils

VOCAB = 32
# The last token id is the image token, so the prompt does not use it.
PROMPT = [random.Random(0).randrange(VOCAB - 1) for _ in range(300)]


def test_sparse_prefetch_repairs_overwritten_rows() -> None:
    """Prefetch only repeated routes, then repair misses in a shared slot."""
    from vllm.models.nemotron_shortcut.nvidia.moe.prefetch import SparseExpertPrefetch

    owners: dict[torch.Tensor, torch.Tensor] = {}
    first, second = [
        SparseExpertPrefetch(4, torch.device("cuda"), i, owners) for i in range(2)
    ]
    host = torch.empty(4, 256, 256, dtype=torch.uint8, pin_memory=True)
    host.copy_(torch.arange(4, dtype=torch.uint8)[:, None, None])
    other = torch.full_like(host, 255, pin_memory=True)
    slot = torch.empty_like(host, device="cuda")
    staged = torch.empty_like(slot)
    route = torch.tensor([0, 1, 1, -1], device="cuda")
    competing = torch.arange(4, device="cuda")

    def load() -> None:
        second.stage(slot, other)
        second.ensure(competing)
        first.stage(slot, host)
        staged.copy_(slot)
        first.ensure(route)

    load()
    load()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        load()
    for expert, before, after in [
        (2, [0, 1, 255, 255], [0, 1, 2, 255]),
        (2, [255, 1, 255, 255], [255, 1, 2, 255]),
        (3, [255, 1, 2, 255], [255, 1, 2, 3]),
    ]:
        route[0] = expert
        graph.replay()
        assert (staged.cpu() == torch.tensor(before)[:, None, None]).all()
        assert (slot.cpu() == torch.tensor(after)[:, None, None]).all()


def _same_weights_on_every_device(monkeypatch) -> None:
    """Dummy weights for the next load at a realistic scale that do not
    depend on the device they are made on (a prefetched weight is made on the
    CPU, a resident one on the GPU): each tensor's seed is its place in the
    load, so every load makes the same weights; matrices are
    +-1/sqrt(fan_in), norm weights 1 and other vectors +-1e-3."""
    original = weight_utils.initialize_single_dummy_weight
    seeds = itertools.count()

    @torch.no_grad()
    def fill(param, low=None, high=None, seed=1234, name=""):
        generator = torch.Generator().manual_seed(next(seeds))
        if not torch.is_floating_point(param) or param.device.type == "meta":
            return original(param, low, high, seed, name)
        values = torch.rand(param.shape, generator=generator) * 2 - 1
        if param.dim() >= 2:
            values /= math.sqrt(param.shape[-1])
        elif name == "weight":
            values.fill_(1.0)
        else:
            values *= 1e-3
        param.copy_(values)

    monkeypatch.setattr(dummy_loader, "initialize_single_dummy_weight", fill)


def _fused_paths(model) -> list[tuple[bool, bool]]:
    return [
        (module.resid_fast, module.resid_quant)
        for module in model.modules()
        if hasattr(module, "resid_quant")
    ]


def _run(path, monkeypatch, **offload) -> tuple[list[float], list]:
    """The prompt's scores and the text model's (resid_fast, resid_quant)."""
    _same_weights_on_every_device(monkeypatch)
    params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0)
    with VllmRunner(
        str(path),
        trust_remote_code=True,  # the checkpoint's config is remote code
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=1024,
        block_size=None,  # the hybrid model picks it
        enforce_eager=True,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
        **offload,
    ) as vllm:
        llm = vllm.llm
        paths = llm.apply_model(_fused_paths)[0]
        (out,) = llm.generate([{"prompt_token_ids": PROMPT}], params)
    scores = [step[t].logprob for t, step in zip(PROMPT[1:], out.prompt_logprobs[1:])]
    return scores, paths


def _save_checkpoint(tmp_path, monkeypatch, layer_types: list[str], **kwargs) -> None:
    # In process, so the test's dummy weights reach the worker.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    text = make_config(
        layer_types=layer_types,
        vocab_size=VOCAB,
        hidden_size=1024,
        intermediate_size=2048,
        num_attention_heads=8,
        head_dim=128,
        max_position_embeddings=1024,
        tie_word_embeddings=False,
        wide_residual_num_streams=3,
        residual_in_fp32=True,
        **kwargs,
    )
    save_checkpoint_config(tmp_path, text, image_token_id=VOCAB - 1)


def test_weight_prefetch_runs_the_layer_loop(tmp_path, monkeypatch) -> None:
    """The two MLP layers share one slot. Their forward wrappers must run
    so the second layer gets its own matrix. The eager layer loop rounds a
    little differently from the fused resident path (about 1e-3 here).
    """
    _save_checkpoint(tmp_path, monkeypatch, ["mlp", "full_attention", "mlp"])
    resident, paths = _run(tmp_path, monkeypatch)
    assert paths == [(True, True)]
    # Every layer is offloaded alone, its up_proj only, and one slot holds the
    # prefetched weights: layer 0's and layer 2's up_proj share it.
    prefetch = dict(
        offload_group_size=1,
        offload_num_in_group=1,
        offload_prefetch_step=1,
        offload_params={"mlp.up_proj"},
    )
    offloaded, paths = _run(tmp_path, monkeypatch, **prefetch)
    torch.testing.assert_close(
        torch.tensor(offloaded), torch.tensor(resident), atol=1e-2, rtol=0
    )
    assert paths == [(False, False)]


def test_fused_backbone_prefetches_routed_experts(tmp_path, monkeypatch) -> None:
    """Three expert groups share two slots. The third needs the first
    slot refilled even though the fused loop skips each layer's forward.
    """
    _save_checkpoint(
        tmp_path,
        monkeypatch,
        ["shortcut_moe_attn"] * 3,
        moe_latent_size=128,
        moe_intermediate_size=128,
        moe_shared_expert_intermediate_size=128,
    )
    resident, resident_paths = _run(tmp_path, monkeypatch)
    offloaded, paths = _run(
        tmp_path,
        monkeypatch,
        offload_group_size=1,
        offload_num_in_group=1,
        offload_prefetch_step=2,
        offload_params={"w13_weight", "w2_weight"},
    )
    assert paths == resident_paths == [(True, True)]
    torch.testing.assert_close(offloaded, resident, atol=0, rtol=0)
