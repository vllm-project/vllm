# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm Kimi-K3 KDA ReplaySSM through the metadata builder.

The builder keeps one state slot a speculative row, reads it from the first
entry (num_accepted_tokens is one) and attaches the commit the model runner
calls after sampling. Driving the layer's speculative ops from builder metadata,
ReplaySSM must track the full-state builder path step after step, eager and with
the FULL-graph staged buffers.
"""

import dataclasses
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.platforms import current_platform
from vllm.v1.attention.backends.recoverssm_metadata import (
    RecoverSSMMetadata,
    RecoverSSMPostprocessMetadata,
)
from vllm.v1.kv_cache_interface import MambaSpec

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm Kimi-K3 KDA ReplaySSM"
)

BLOCK_SIZE = 16
HEAD_DIM = 128
CONV_WIDTH = 4
GATE_LOWER_BOUND = -5.0
DTYPE = torch.bfloat16
NUM_SPEC = 7
Q = NUM_SPEC + 1
DEVICE = torch.device("cuda")


@pytest.fixture(autouse=True)
def _ring(monkeypatch):
    # The builders below carry no decode backend, which by default selects
    # K3's RecoverSSM records under use_kda_recoverssm.
    monkeypatch.setenv("VLLM_ROCM_KDA_REPLAYSSM", "ring")


@pytest.mark.parametrize(
    ("recoverssm", "env", "backend", "expected"),
    [
        (False, "auto", "latency_specialized", None),
        (False, "ring", None, None),
        (True, "auto", "latency_specialized", "ring"),
        (True, "auto", None, "recoverssm"),
        (True, "auto", "auto", "recoverssm"),
        (True, "ring", None, "ring"),
        (True, "recoverssm", "latency_specialized", "recoverssm"),
    ],
)
def test_replayssm_mode(monkeypatch, recoverssm, env, backend, expected):
    from vllm.models.kimi_k3.amd.kda_metadata import kda_replayssm_mode

    monkeypatch.setenv("VLLM_ROCM_KDA_REPLAYSSM", env)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(use_kda_recoverssm=recoverssm),
        additional_config={} if backend is None else {"decode_backend": backend},
    )
    assert kda_replayssm_mode(config) == expected


def _builder(use_replayssm: bool, full_graph: bool, mode: str = "none"):
    from vllm.models.kimi_k3.amd.kda_metadata import KimiK3ROCmKDAMetadataBuilder

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=DTYPE, hf_text_config=SimpleNamespace(linear_key_head_dim=32)
        ),
        cache_config=SimpleNamespace(
            mamba_cache_mode=mode,
            use_replayssm=use_replayssm,
            use_kda_recoverssm=use_replayssm,
            prefix_match_unit=None,
            hash_block_size=BLOCK_SIZE,
            cache_hit_alignment_tokens=BLOCK_SIZE,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=NUM_SPEC,
            max_num_new_slots_for_drafting=0,
            parallel_drafting=False,
            enable_adaptive_verification=False,
            use_eagle_block_drop=Mock(return_value=False),
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=(
                CUDAGraphMode.FULL_AND_PIECEWISE if full_graph else CUDAGraphMode.NONE
            ),
            max_cudagraph_capture_size=None,
            static_forward_context={},
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        additional_config={},
        num_speculative_tokens=NUM_SPEC,
        num_hash_lookahead_tokens=0,
        use_v2_model_runner=True,
    )
    return KimiK3ROCmKDAMetadataBuilder(
        kv_cache_spec=MambaSpec(
            block_size=BLOCK_SIZE, shapes=((16, 64),), dtypes=(torch.float16,)
        ),
        layer_names=["layer.0"],
        vllm_config=config,
        device=DEVICE,
    )


def _common(seq_lens, query_lens, prefilling=None):
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens),
        BLOCK_SIZE,
        DEVICE,
        arange_block_indices=True,
    )
    if prefilling is None:
        prefilling = [False] * len(seq_lens)
    return common.replace(is_prefilling=torch.tensor(prefilling))


def _bind_layer(builder, num_slots, num_heads, gen):
    from vllm.models.kimi_k3.amd.ops.kda_replayssm import KDAReplaySSMRing

    dim = num_heads * HEAD_DIM
    layer = SimpleNamespace(
        kv_cache=(
            (
                torch.randn(
                    num_slots, CONV_WIDTH - 1 + NUM_SPEC, 3 * dim, generator=gen
                )
                * 0.5
            ).to(DEVICE, DTYPE),
            (
                torch.randn(num_slots, num_heads, HEAD_DIM, HEAD_DIM, generator=gen)
                * 0.1
            ).to(DEVICE),
        ),
        replayssm_ring=KDAReplaySSMRing.allocate(
            4, num_heads, Q, HEAD_DIM, DTYPE, DEVICE
        ),
    )
    builder.vllm_config.compilation_config.static_forward_context["layer.0"] = layer
    return layer


def test_replayssm_metadata():
    gen = torch.Generator().manual_seed(0)
    builder = _builder(use_replayssm=True, full_graph=True)
    _bind_layer(builder, 64, 2, gen)
    drafts = torch.tensor([NUM_SPEC, NUM_SPEC], dtype=torch.int32)
    stale = torch.tensor([3, 5], dtype=torch.int32, device=DEVICE)
    m = builder.build(0, _common([40, 50], [Q, Q]), stale, drafts)
    assert isinstance(m, RecoverSSMMetadata)
    assert m.num_spec_decodes == 2
    assert m.spec_state_indices_tensor.shape == (2, 1)
    assert m.num_accepted_tokens.tolist() == [1, 1]
    commit = m.replayssm_commit
    assert commit is not None and commit.request_indices is None
    assert commit.align is None
    assert m.replayssm_context is not None
    # the block table's first column (mode none: one slot a request)
    assert m.spec_state_indices_tensor[:, 0].tolist() == [0, 4]

    # a prefill beside the speculative rows: they are gathered by mask
    m = builder.build(
        0,
        _common([40, 30, 50], [Q, 30, Q], [False, True, False]),
        torch.ones(3, dtype=torch.int32, device=DEVICE),
        torch.tensor([NUM_SPEC, -1, NUM_SPEC], dtype=torch.int32),
    )
    assert m.num_spec_decodes == 2 and m.num_prefills == 1
    assert m.replayssm_commit.request_indices.tolist() == [0, 2]

    # align mode: the commit carries the block table and returns the runner's
    # postprocess metadata
    builder = _builder(use_replayssm=True, full_graph=False, mode="align")
    layer = _bind_layer(builder, 256, 2, gen)
    m = builder.build(0, _common([40, 50], [Q, Q]), stale, drafts)
    assert m.replayssm_commit.align is not None
    assert m.replayssm_commit.align.num_computed_tokens.tolist() == [32, 42]
    post = m.commit_recoverssm_state(
        torch.tensor([3, 8], dtype=torch.int32, device=DEVICE)
    )
    assert isinstance(post, RecoverSSMPostprocessMetadata)
    assert post.num_spec_decodes == 2 and post.block_size == BLOCK_SIZE
    del layer

    # without ReplaySSM the stock metadata is unchanged
    builder = _builder(use_replayssm=False, full_graph=True)
    table = (torch.arange(2 * Q, dtype=torch.int32) + 1).view(2, Q).to(DEVICE)
    m = builder.build(
        0, _common([40, 50], [Q, Q]).replace(block_table_tensor=table), stale, drafts
    )
    assert not isinstance(m, RecoverSSMMetadata)
    assert m.spec_state_indices_tensor.shape == (2, Q)
    assert m.num_accepted_tokens.tolist() == [3, 5]


def _same(a, b, name="metadata"):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor), name
        assert a.shape == b.shape and a.dtype == b.dtype, name
        assert torch.equal(a.cpu(), b.cpu()), name
    elif dataclasses.is_dataclass(a) and not isinstance(a, type):
        assert type(a) is type(b), name
        for f in dataclasses.fields(a):
            if f.compare:
                _same(getattr(a, f.name), getattr(b, f.name), f"{name}.{f.name}")
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), name
        for k in a:
            _same(a[k], b[k], f"{name}[{k}]")
    else:
        assert a == b, (name, a, b)


@pytest.mark.parametrize("mode", ["none", "align"])
@pytest.mark.parametrize(
    "query_lens, seq_lens, drafts, fused",
    [
        ([Q, Q], [40, 50], [NUM_SPEC, NUM_SPEC], True),
        ([Q, 0, 0], [40, 0, 0], [NUM_SPEC, -1, -1], True),  # trailing padding
        ([2, Q], [40, 50], [1, NUM_SPEC], True),  # ragged verify
        ([Q, 30], [40, 30], [NUM_SPEC, -1], False),  # verify + prefill
    ],
)
def test_eagerprep_staging_matches_reference(
    monkeypatch, mode, query_lens, seq_lens, drafts, fused
):
    """The one-launch spec-decode staging (EAGERPREP) under the ring: one state
    slot a request, num_accepted_tokens one, the commit attached, as the
    reference build does."""
    from vllm.models.kimi_k3.amd.specialized_decode import levers

    gen = torch.Generator().manual_seed(4)
    builders = [_builder(True, full_graph=True, mode=mode) for _ in range(2)]
    for b in builders:
        _bind_layer(b, 256, 2, gen)
        g = torch.Generator(device="cpu").manual_seed(0)
        for name in (
            "spec_state_indices_tensor",
            "spec_token_indx",
            "spec_query_start_loc",
            "num_accepted_tokens",
        ):
            buf = getattr(b, name)
            buf.copy_(torch.randint(-50, 50, buf.shape, generator=g, dtype=buf.dtype))
    prefilling = [q > Q for q in query_lens]
    m = _common(seq_lens, query_lens, prefilling)
    accepted = torch.tensor([3] * len(query_lens), dtype=torch.int32, device=DEVICE)
    draft_cpu = torch.tensor(drafts, dtype=torch.int32)

    monkeypatch.setenv("VLLM_K31_BEAT_EAGERPREP", "0")
    ref = builders[0].build(0, m, accepted.clone(), draft_cpu.clone())
    took = []
    fused_fn = builders[1]._build_spec_decode_fused

    def spy(*args, **kwargs):
        out = fused_fn(*args, **kwargs)
        took.append(out is not None)
        return out

    monkeypatch.setattr(builders[1], "_build_spec_decode_fused", spy)
    monkeypatch.setenv("VLLM_K31_BEAT_EAGERPREP", "1")
    monkeypatch.setattr(levers, "_active", True)
    new = builders[1].build(0, m, accepted.clone(), draft_cpu.clone())
    torch.accelerator.synchronize()
    assert took == [fused]
    assert new.spec_state_indices_tensor.shape[-1] == 1
    assert bool((new.num_accepted_tokens == 1).all())
    assert new.replayssm_context is not None
    _same(ref, new)
    for name in ("spec_state_indices_tensor", "num_accepted_tokens"):
        assert torch.equal(getattr(builders[0], name), getattr(builders[1], name))


@pytest.mark.parametrize("mode", ["none", "align"])
def test_groups_commit_in_one_launch(mode):
    """A step's KV cache groups (each its own builder, layers and slots) commit
    in one launch what their own commits do, with one align postprocess."""
    from vllm.models.kimi_k3.amd.kda_metadata import KimiK3ROCmKDAMetadata

    gen = torch.Generator().manual_seed(2)
    builders = [_builder(True, full_graph=mode == "none", mode=mode) for _ in range(3)]
    layers = [_bind_layer(b, 96, 2, gen) for b in builders]
    for layer in layers:
        ring = layer.replayssm_ring
        ring.kd.uniform_(0.5, 1.0)
        ring.v.normal_()
        ring.beta.uniform_()
    drafts = torch.tensor([NUM_SPEC, NUM_SPEC], dtype=torch.int32)
    stale = torch.tensor([3, 5], dtype=torch.int32, device=DEVICE)
    metadata = []
    for g, b in enumerate(builders):
        common = _common([40, 50], [Q, Q])
        common = common.replace(block_table_tensor=common.block_table_tensor + 24 * g)
        metadata.append(b.build(0, common, stale, drafts))
    sampled = torch.tensor([3, 8], dtype=torch.int32, device=DEVICE)

    def caches():
        return [tuple(t.clone() for t in layer.kv_cache) for layer in layers]

    before = caches()
    posts = [m.commit_recoverssm_state(sampled) for m in metadata]
    want = caches()
    for layer, saved in zip(layers, before):
        for t, s in zip(layer.kv_cache, saved):
            t.copy_(s)
    fused = KimiK3ROCmKDAMetadata.commit_recoverssm_states(metadata, sampled)
    for layer, w, b in zip(layers, want, before):
        assert torch.equal(layer.kv_cache[0], w[0])
        assert torch.equal(layer.kv_cache[1], w[1])
        assert not torch.equal(layer.kv_cache[1], b[1])
    if mode == "align":
        assert all(p is not None for p in posts)
        assert fused[0] is not None and fused[1:] == [None, None]
        assert fused[0].num_computed_tokens.tolist() == [32, 42]
    else:
        assert posts == [None] * 3 and list(fused) == [None] * 3


def _spec_ops(
    m,
    layer_conv,
    layer_state,
    conv_weight,
    A_log,
    dt_bias,
    mixed_qkv,
    raw_g,
    raw_beta,
    ring,
    H,
):
    """The layer's speculative path (amd/kda.py) from its metadata."""
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_update,
    )
    from vllm.models.kimi_k3.amd.ops.third_party.kda import fused_recurrent_kda

    idx = m.spec_state_indices_tensor
    conv_out = causal_conv1d_update(
        mixed_qkv,
        layer_conv.transpose(-1, -2),
        conv_weight,
        None,
        activation="silu",
        conv_state_indices=idx[:, 0][: m.num_spec_decodes],
        num_accepted_tokens=m.num_accepted_tokens,
        query_start_loc=m.spec_query_start_loc,
        max_query_len=Q if ring is not None else idx.size(-1),
        validate_data=False,
        out=torch.empty_like(mixed_qkv),
    )
    q, k, v = (x.view(1, -1, H, HEAD_DIM) for x in conv_out.split(H * HEAD_DIM, -1))
    out, _ = fused_recurrent_kda(
        q=q,
        k=k,
        v=v,
        raw_g=raw_g,
        raw_beta=raw_beta,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=GATE_LOWER_BOUND,
        initial_state=layer_state,
        cu_seqlens=m.spec_query_start_loc[: m.num_spec_decodes + 1],
        ssm_state_indices=idx,
        num_accepted_tokens=m.num_accepted_tokens,
        uniform_sequence_length=m.uniform_spec_sequence_length,
        ring=ring,
    )
    return out


@pytest.mark.parametrize("full_graph", [False, True])
def test_builder_driven_replayssm_matches_full_state(full_graph):
    gen = torch.Generator().manual_seed(1)
    H, R, steps = 4, 2, 5
    dim = H * HEAD_DIM
    full_builder = _builder(use_replayssm=False, full_graph=full_graph)
    rep_builder = _builder(use_replayssm=True, full_graph=full_graph)
    seq_lens = [40, 70]
    # full-state request r owns slots 1 + r Q .. (r + 1) Q; ReplaySSM the first
    table = (torch.arange(R * Q, dtype=torch.int32) + 1).view(R, Q).to(DEVICE)
    num_slots = 64
    layer = _bind_layer(rep_builder, num_slots, H, gen)
    rep_conv, rep_state = layer.kv_cache
    full_conv, full_state = rep_conv.clone(), rep_state.clone()
    conv_weight = (torch.randn(3 * dim, CONV_WIDTH, generator=gen) * 0.3).to(DEVICE)
    A_log = (torch.randn(H, generator=gen) * 0.5).to(DEVICE)
    dt_bias = (torch.randn(dim, generator=gen) * 0.1).to(DEVICE)
    drafts = torch.full((R,), NUM_SPEC, dtype=torch.int32)
    num_acc = torch.ones(R, dtype=torch.int32, device=DEVICE)
    max_err = 0.0
    for step in range(steps):
        common = _common(seq_lens, [Q] * R).replace(block_table_tensor=table)
        mf = full_builder.build(0, common, num_acc, drafts)
        mr = rep_builder.build(0, common, num_acc, drafts)
        mixed_qkv = (torch.randn(R * Q, 3 * dim, generator=gen) * 0.5).to(DEVICE, DTYPE)
        raw_g = (torch.randn(1, R * Q, H, HEAD_DIM, generator=gen) * 0.5).to(
            DEVICE, DTYPE
        )
        raw_beta = torch.randn(1, R * Q, H, generator=gen).to(DEVICE, DTYPE)
        out_f = _spec_ops(
            mf,
            full_conv,
            full_state,
            conv_weight,
            A_log,
            dt_bias,
            mixed_qkv,
            raw_g,
            raw_beta,
            None,
            H,
        )
        out_r = _spec_ops(
            mr,
            rep_conv,
            rep_state,
            conv_weight,
            A_log,
            dt_bias,
            mixed_qkv,
            raw_g,
            raw_beta,
            layer.replayssm_ring,
            H,
        )
        torch.testing.assert_close(out_r, out_f, atol=2e-2, rtol=2e-2)
        sampled = torch.randint(1, Q + 1, (R,), generator=gen).to(
            dtype=torch.int32, device=DEVICE
        )
        assert not isinstance(mf, RecoverSSMMetadata)
        assert mr.commit_recoverssm_state(sampled) is None
        num_acc = sampled
        full_idx = mf.spec_state_indices_tensor
        rep_idx = mr.spec_state_indices_tensor
        for r in range(R):
            n = int(sampled[r])
            want = full_state[full_idx[r, n - 1]]
            got = rep_state[rep_idx[r, 0]]
            max_err = max(max_err, (got - want).abs().max().item())
            torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(
                rep_conv[rep_idx[r, 0], : CONV_WIDTH - 1],
                full_conv[full_idx[r, 0], n - 1 : n - 1 + CONV_WIDTH - 1],
                atol=0,
                rtol=0,
            )
        seq_lens = [s + int(n) for s, n in zip(seq_lens, sampled.tolist())]
    print(
        f"builder-driven {steps} steps (full_graph={full_graph}): "
        f"max |state diff| {max_err:.3g}"
    )
