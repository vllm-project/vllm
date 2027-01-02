# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA's settings and torch.compile rules, on CPU."""

from types import SimpleNamespace

import pytest
import torch

from vllm import envs
from vllm.config import CompilationConfig, CompilationMode
from vllm.model_executor.layers.linear import LinearBase
from vllm.models.nemotron_shortcut.nvidia.sdsa import (
    SdsaAttention,
    SdsaConfig,
    get_sdsa_config,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.attention import (
    SDSA_INDEXER_OP,
    _split_at_indexer,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import (
    validate_dense_prefill_budget,
)

from ..configuration_nemotron4 import Nemotron4TextConfig as TextConfig

# The indexer's key projection, in a BF16 model and in an FP16 one.
BF16_PROJ = LinearBase(
    16, 128, bias=False, params_dtype=torch.bfloat16, disable_tp=True
)
FP16_PROJ = LinearBase(16, 128, bias=False, params_dtype=torch.float16, disable_tp=True)


def test_sdsa_config_comes_from_the_model_config() -> None:
    """K is index_topk and the sdsa_* fields set the rest, "auto" when the
    config does not have them, as checkpoints' configs do not. An "auto" k cache
    dtype follows the KV cache dtype (FP8 or NVFP4, else BF16); a set one wins."""
    config = TextConfig(index_topk=512, sdsa_prefill_core="token")
    expected = SdsaConfig(top_k=512, indexer_dtype="bf16", prefill_core="token")
    assert get_sdsa_config(config, "auto", BF16_PROJ) == expected
    config = TextConfig(index_topk=2048)
    assert get_sdsa_config(config, "nvfp4", BF16_PROJ).indexer_dtype == "nvfp4"
    assert get_sdsa_config(config, "fp8_e4m3", BF16_PROJ).indexer_dtype == "fp8"
    config = TextConfig(index_topk=2048, sdsa_indexer_dtype="fp8")
    assert get_sdsa_config(config, "auto", BF16_PROJ).indexer_dtype == "fp8"
    config = TextConfig(index_topk=2048, sdsa_indexer_dtype="bf16")
    assert get_sdsa_config(config, "nvfp4", BF16_PROJ).indexer_dtype == "bf16"


def test_sdsa_hopper_resolves_auto_to_dense_fa4() -> None:
    config = get_sdsa_config(
        TextConfig(index_topk=512), "auto", BF16_PROJ, is_hopper=True
    )
    assert config == SdsaConfig(
        top_k=512,
        indexer_dtype="bf16",
        decode_core="fa4",
        prefill_core="fa4",
        decode_fused=False,
        prefill_fused=False,
    )


@pytest.mark.parametrize(
    ("settings", "kv_dtype", "error"),
    [
        (dict(sdsa_indexer_dtype="nvfp4"), "auto", "BF16 K/V and BF16 indexer keys"),
        ({}, "fp8", "BF16 K/V and BF16 indexer keys"),
        (dict(sdsa_decode_core="token"), "auto", "FA4 for decode"),
        (dict(sdsa_prefill_core="union"), "auto", "FA4 for prefill"),
        (dict(sdsa_decode_fused=True), "auto", "dense selection"),
        (dict(sdsa_prefill_fused=True), "auto", "dense selection"),
    ],
)
def test_sdsa_hopper_rejects_unsupported_config(settings, kv_dtype, error) -> None:
    with pytest.raises(ValueError, match=error):
        get_sdsa_config(
            TextConfig(index_topk=512, **settings), kv_dtype, BF16_PROJ, is_hopper=True
        )


def test_sdsa_hopper_requires_room_for_a_dense_prefill_tile(monkeypatch) -> None:
    env_var = "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"
    monkeypatch.setattr(envs, env_var, 512)
    validate_dense_prefill_budget(1048576)
    with pytest.raises(ValueError, match=env_var + " >= 513"):
        validate_dense_prefill_budget(1048577)
    monkeypatch.setattr(envs, env_var, 513)
    validate_dense_prefill_budget(1048577)


@pytest.mark.parametrize("include_drafts", [None, False, True])
def test_mtp_draft_token_inclusion_comes_from_text_config(include_drafts) -> None:
    config = TextConfig(index_topk=512)
    if include_drafts is not None:
        config.sdsa_mtp_include_draft_tokens = include_drafts
    resolved = get_sdsa_config(config, "auto", BF16_PROJ)
    assert resolved.mtp_include_draft_tokens is (include_drafts is not False)
    assert resolved.top_k == 512


def test_sdsa_config_refuses_what_sdsa_does_not_have() -> None:
    """Reject unsupported K, core, KV cache dtype, and BF16 keys on FP16 models."""
    with pytest.raises(ValueError, match="fp8_e5m2"):
        get_sdsa_config(TextConfig(index_topk=512), "fp8_e5m2", BF16_PROJ)
    with pytest.raises(ValueError, match="index_topk"):
        get_sdsa_config(TextConfig(index_topk=1024), "auto", BF16_PROJ)
    config = TextConfig(index_topk=512, sdsa_prefill_core="fa5")
    with pytest.raises(ValueError, match="prefill_core"):
        get_sdsa_config(config, "auto", BF16_PROJ)
    with pytest.raises(ValueError, match="BF16 model"):
        get_sdsa_config(TextConfig(index_topk=512), "auto", FP16_PROJ)
    config = TextConfig(index_topk=512, sdsa_indexer_dtype="bf16")
    with pytest.raises(ValueError, match="BF16 model"):
        get_sdsa_config(config, "nvfp4", FP16_PROJ)


def compilation(mode, splitting_ops, use_inductor_graph_partition=False):
    """A stand-in vLLM config with the compilation fields the split rule reads."""
    fields = dict(mode=mode, splitting_ops=splitting_ops)
    fields["use_inductor_graph_partition"] = use_inductor_graph_partition
    return SimpleNamespace(compilation_config=SimpleNamespace(**fields))


def test_torch_compile_splits_at_the_indexer() -> None:
    """VLLM's default splitting ops have the indexer op, and an eager config
    needs none. A torch.compile config that cannot split at it is refused: no
    splitting ops, a list without the op, Inductor graph partition, and stock
    torch.compile."""
    defaults = CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
    defaults.set_splitting_ops_for_v1(all2all_backend="naive")
    assert defaults.splitting_ops is not None
    assert SDSA_INDEXER_OP in defaults.splitting_ops
    _split_at_indexer(SimpleNamespace(compilation_config=defaults))
    _split_at_indexer(compilation(CompilationMode.NONE, None))
    for config in [
        compilation(CompilationMode.VLLM_COMPILE, []),
        compilation(CompilationMode.VLLM_COMPILE, ["vllm::unified_attention"]),
        compilation(CompilationMode.VLLM_COMPILE, [SDSA_INDEXER_OP], True),
        compilation(CompilationMode.STOCK_TORCH_COMPILE, None),
    ]:
        with pytest.raises(NotImplementedError, match="splitting op"):
            _split_at_indexer(config)


def test_kv_cache_scales_load_into_the_core() -> None:
    """The checkpoint's KV cache scales load into the layer's core. Without a
    query scale, an FP8 cache takes the key scale for Q; a query scale that
    loads later replaces it."""
    core = torch.nn.Module()
    core.kv_cache_dtype = "fp8"
    for name in ("q_scale", "k_scale", "v_scale"):
        unset = torch.nn.Parameter(torch.tensor(-1.0), requires_grad=False)
        setattr(core, name, unset)
    layer = SimpleNamespace(core=core)
    scales = [("k_scale", torch.tensor(0.025)), ("v_scale", torch.tensor(0.035))]
    loaded = SdsaAttention.load_weights(layer, scales)
    assert loaded == {"core.k_scale", "core.v_scale"}
    assert core.q_scale.item() == pytest.approx(0.025)
    SdsaAttention.load_weights(layer, [("q_scale", torch.tensor(0.017))])
    assert core.q_scale.item() == pytest.approx(0.017)
