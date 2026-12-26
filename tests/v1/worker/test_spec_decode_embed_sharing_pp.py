# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.config import ParallelConfig
from vllm.model_executor.model_loader.reload import lifecycle
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    spec_decode_needs_target_embed,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

VOCAB, HIDDEN = 32, 8


def _fake_pp(world_size: int, is_last_rank: bool = True):
    return lambda: SimpleNamespace(
        world_size=world_size,
        is_last_rank=is_last_rank,
        is_first_rank=world_size == 1,
    )


def _inner(embed: nn.Module | None) -> nn.Module:
    inner = nn.Module()
    if embed is not None:
        inner.embed_tokens = embed
    return inner


def _embed(fill: float | None = None) -> nn.Embedding:
    embed = nn.Embedding(VOCAB, HIDDEN)
    if fill is not None:
        with torch.no_grad():
            embed.weight.fill_(fill)
    return embed


@pytest.mark.parametrize("draft_embed", ["loaded", "unset"])
def test_drafter_without_own_embedding_gets_the_targets(draft_embed):
    target_embed = _embed()
    draft_inner = _inner(_embed() if draft_embed == "loaded" else None)
    if draft_embed == "unset":
        draft_inner.embed_tokens = None
    draft = SimpleNamespace(has_own_embed_tokens=False)

    eagle_utils.maybe_share_target_embed(draft, draft_inner, _inner(target_embed))

    assert draft_inner.embed_tokens is target_embed


def test_missing_target_embedding_raises_instead_of_running_on_garbage():
    draft_inner = _inner(_embed())
    draft = SimpleNamespace(has_own_embed_tokens=False)

    with pytest.raises(RuntimeError, match="needs the target input embedding"):
        eagle_utils.maybe_share_target_embed(
            draft, draft_inner, _inner(PPMissingLayer())
        )


def test_drafter_with_distinct_weights_keeps_them():
    draft_embed = _embed(fill=1.0)
    draft_inner = _inner(draft_embed)
    draft = SimpleNamespace(has_own_embed_tokens=True)

    eagle_utils.maybe_share_target_embed(draft, draft_inner, _inner(_embed(fill=2.0)))

    assert draft_inner.embed_tokens is draft_embed


class _Drafter(nn.Module):
    pass


class _DrafterWithOwnEmbedding(nn.Module):
    has_own_embed_tokens = True


def test_inkling_mtp_gets_the_target_embedding_under_pp(monkeypatch):
    """InklingMTP builds no embedding of its own (embed_tokens is None until
    the target's is attached), so it must be shared under PP as well."""
    if not current_platform.is_cuda_alike():
        pytest.skip("Inkling model imports require CUDA or ROCm dependencies")
    backend = "amd" if current_platform.is_rocm() else "nvidia"
    mtp = importlib.import_module(f"vllm.models.inkling.{backend}.mtp")
    monkeypatch.setattr(eagle_utils, "get_pp_group", _fake_pp(2))
    draft = mtp.InklingMTP.__new__(mtp.InklingMTP)
    draft_inner = _inner(None)
    draft_inner.embed_tokens = None
    target_embed = _embed()

    eagle_utils.maybe_share_target_embed(draft, draft_inner, _inner(target_embed))

    assert draft_inner.embed_tokens is target_embed


@pytest.mark.parametrize(
    "method,draft_cls,pp_size,is_last_rank,expected",
    [
        ("eagle", _Drafter, 2, True, True),
        ("eagle3", _Drafter, 2, True, True),
        ("dflash", _Drafter, 2, True, True),
        ("dspark", _Drafter, 2, True, True),
        ("eagle3", _Drafter, 1, True, False),
        ("eagle3", _Drafter, 2, False, False),
        ("mtp", _Drafter, 2, True, True),
        # Never reuses the target's embedding, as it always owns one.
        ("mtp", _DrafterWithOwnEmbedding, 2, True, False),
        # Not a hidden-state drafter, so never reuses the target's embedding.
        ("draft_model", _Drafter, 2, True, False),
        (None, _Drafter, 2, True, False),
    ],
)
def test_target_embedding_provisioning(
    monkeypatch, method, draft_cls, pp_size, is_last_rank, expected
):
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pp_group",
        _fake_pp(pp_size, is_last_rank),
        raising=True,
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.get_model_cls",
        lambda _: draft_cls,
        raising=True,
    )
    speculative_config = (
        None
        if method is None
        else fake_speculative_config(method=method, draft_model_config=None)
    )
    config = SimpleNamespace(speculative_config=speculative_config)
    assert spec_decode_needs_target_embed(config) is expected


@pytest.fixture
def m3_modules():
    if not current_platform.is_cuda_alike():
        pytest.skip("M3 model imports require CUDA or ROCm dependencies")
    backend = "amd" if current_platform.is_rocm() else "nvidia"
    root = f"vllm.models.minimax_m3.{backend}"
    return importlib.import_module(f"{root}.mtp"), importlib.import_module(
        f"{root}.model"
    )


@pytest.fixture
def m3_config():
    hf_config = SimpleNamespace(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        num_local_experts=0,
        num_hidden_layers=0,
        layer_types=[],
        rms_norm_eps=1e-5,
    )
    return SimpleNamespace(
        load_config=SimpleNamespace(load_format="auto"),
        model_config=SimpleNamespace(hf_text_config=hf_config),
        speculative_config=fake_speculative_config(
            method="mtp",
            draft_model_config=SimpleNamespace(hf_config=hf_config),
        ),
        parallel_config=ParallelConfig(),
        quant_config=None,
        cache_config=None,
        kernel_config=SimpleNamespace(monokernel=False, moe_backend="auto"),
    )


@pytest.fixture
def make_m3_draft(monkeypatch, m3_modules, m3_config):
    mtp, _ = m3_modules
    inner = _inner(_embed())
    inner.layers = nn.ModuleDict({"0": nn.Linear(1, 1, bias=False)})
    inner.num_mtp_layers = 1
    monkeypatch.setattr(mtp, "MiniMaxM3MultiTokenPredictor", lambda **_: inner)
    monkeypatch.setattr(mtp, "ParallelLMHead", lambda *_, **kw: _embed())
    monkeypatch.setattr(mtp, "LogitsProcessor", lambda *_: None)
    monkeypatch.setattr(
        mtp, "fused_moe_make_expert_params_mapping", lambda *_, **kw: []
    )
    monkeypatch.setattr(mtp, "in_single_pp_stage", lambda: True)
    return lambda: mtp.MiniMaxM3MTP(vllm_config=m3_config)


@pytest.mark.parametrize(
    "key",
    [None, "model.embed_tokens.weight", "language_model.model.embed_tokens.weight"],
)
def test_m3_checkpoint_embedding_ownership(monkeypatch, make_m3_draft, key):
    """Actual M3 loading determines sharing and survives an unrelated reload."""
    draft = make_m3_draft()
    assert draft.has_own_embed_tokens
    weights = [("model.mtp.layers.0.weight", torch.ones(1, 1))]
    if key is not None:
        weights.append((key, torch.ones(VOCAB, HIDDEN)))
    loaded = draft.load_weights(weights)
    assert ("model.embed_tokens.weight" in loaded) is (key is not None)
    monkeypatch.setattr(lifecycle, "_weight_update_active", True)
    draft.load_weights([("lm_head.weight", torch.zeros(VOCAB, HIDDEN))])
    assert draft.has_own_embed_tokens is (key is not None)
    target = _inner(_embed(fill=2.0))
    original = draft.model.embed_tokens
    eagle_utils.maybe_share_target_embed(draft, draft.model, target)
    if key is None:
        assert draft.model.embed_tokens is target.embed_tokens
    else:
        assert draft.model.embed_tokens is original
        torch.testing.assert_close(original.weight, torch.ones(VOCAB, HIDDEN))


@pytest.mark.parametrize(
    "load_format", ["dummy", "sharded_state", "runai_streamer_sharded", "tensorizer"]
)
def test_m3_direct_loader_embedding_ownership(
    monkeypatch, make_m3_draft, m3_config, load_format
):
    """Directly loaded embeddings survive transfers and share only when equal."""
    m3_config.load_config.load_format = load_format
    draft = make_m3_draft()
    draft.load_state_dict(
        {key: torch.ones_like(value) for key, value in draft.state_dict().items()}
    )
    monkeypatch.setattr(lifecycle, "_weight_update_active", True)
    draft.load_weights([("model.mtp.layers.0.weight", torch.zeros(1, 1))])
    target = _inner(_embed(fill=2.0))
    original = draft.model.embed_tokens
    eagle_utils.maybe_share_target_embed(draft, draft.model, target)
    assert draft.model.embed_tokens is (
        target.embed_tokens if load_format == "dummy" else original
    )
    if load_format != "dummy":
        equal_target = _inner(_embed(fill=1.0))
        eagle_utils.maybe_share_target_embed(draft, draft.model, equal_target)
        assert draft.model.embed_tokens is equal_target.embed_tokens


def test_m3_preserves_legacy_embedding_sharing(monkeypatch, m3_modules, make_m3_draft):
    mtp, _ = m3_modules
    monkeypatch.setattr(mtp, "in_single_pp_stage", lambda: False)
    draft = make_m3_draft()
    draft.load_weights(
        [
            ("model.mtp.layers.0.weight", torch.ones(1, 1)),
            ("model.embed_tokens.weight", torch.ones(VOCAB, HIDDEN)),
        ]
    )
    # Not tracked, so the target's embedding is shared.
    assert draft.has_own_embed_tokens is False


@pytest.mark.parametrize("initial_embed", [False, True])
def test_m3_weight_transfer_updates_embedding_ownership(
    monkeypatch, make_m3_draft, initial_embed
):
    """Layer transfers retain ownership; newly loaded embeddings become owned."""
    draft = make_m3_draft()
    weights = [("model.mtp.layers.0.weight", torch.ones(1, 1))]
    if initial_embed:
        weights.append(("model.embed_tokens.weight", torch.ones(VOCAB, HIDDEN)))
    draft.load_weights(weights)
    monkeypatch.setattr(lifecycle, "_weight_update_active", True)
    draft.load_weights([("model.mtp.layers.0.weight", torch.zeros(1, 1))])
    assert draft.has_own_embed_tokens is initial_embed
    draft.load_weights(
        [("model.embed_tokens.weight", torch.full((VOCAB, HIDDEN), 3.0))]
    )
    assert draft.has_own_embed_tokens
    target = _inner(_embed(fill=2.0))
    original = draft.model.embed_tokens
    eagle_utils.maybe_share_target_embed(draft, draft.model, target)
    assert draft.model.embed_tokens is original
    torch.testing.assert_close(original.weight, torch.full((VOCAB, HIDDEN), 3.0))


@pytest.fixture
def nemotron_draft(monkeypatch, default_vllm_config):
    from vllm.models.nemotron_h.common import mtp

    hf_config = SimpleNamespace(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        num_hidden_layers=1,
        num_nextn_predict_layers=1,
        mtp_hybrid_override_pattern="*",
    )
    hf_config.get_text_config = lambda: hf_config
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=hf_config),
        ),
        parallel_config=SimpleNamespace(eplb_config=None),
        cache_config=None,
        compilation_config=SimpleNamespace(mode=0),
    )
    monkeypatch.setattr(mtp, "VocabParallelEmbedding", nn.Embedding)
    monkeypatch.setattr(mtp, "get_draft_quant_config", lambda _: None)
    monkeypatch.setattr(
        mtp.NemotronHMTP, "_find_quant_config", staticmethod(lambda **_: None)
    )
    monkeypatch.setattr(
        mtp,
        "NemotronHMTPAttentionDecoderLayer",
        lambda **_: nn.Linear(1, 1, bias=False),
    )
    return mtp.NemotronHMTP(vllm_config=config)


@pytest.mark.parametrize("prefix", ["", "language_model."])
def test_nemotron_only_reports_loaded_mtp_weights(nemotron_draft, prefix):
    weights = [
        (prefix + "mtp.layers.0.weight", torch.ones(1, 1)),
        (prefix + "backbone.embeddings.weight", torch.zeros(VOCAB, HIDDEN)),
        (prefix + "lm_head.weight", torch.zeros(VOCAB, HIDDEN)),
    ]
    assert not nemotron_draft.is_unused_checkpoint_weight(weights[0][0])
    assert all(nemotron_draft.is_unused_checkpoint_weight(k) for k, _ in weights[1:])
    assert nemotron_draft.load_weights(weights) == {"model.layers.0.weight"}
    assert nemotron_draft.model.embed_tokens is None
    assert nemotron_draft.lm_head is None


def test_nemotron_shares_target_embedding_and_refit(nemotron_draft):
    """Sharing must preserve the target's embedding identity through a refit."""
    target = _inner(_embed(fill=2.0))
    eagle_utils.maybe_share_target_embed(nemotron_draft, nemotron_draft.model, target)
    assert nemotron_draft.model.embed_tokens is target.embed_tokens
    with torch.no_grad():
        target.embed_tokens.weight.fill_(3.0)
    torch.testing.assert_close(
        nemotron_draft.get_input_embeddings(torch.tensor([1])),
        torch.full((1, HIDDEN), 3.0),
    )
