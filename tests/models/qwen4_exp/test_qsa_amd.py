# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
import itertools
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import Qwen4ExpTextConfig

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import ModelConfig, SpeculativeConfig, VllmConfig
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.models.qwen4_exp.amd import (
    model as _qwen4_exp_model,  # noqa: F401
)
from vllm.models.qwen4_exp.amd import qsa_indexer
from vllm.models.qwen4_exp.amd.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.amd.ops.qsa_prepare import (
    qsa_prepare,
    supports_fused_pre_indexer,
)
from vllm.models.qwen4_exp.amd.qsa_indexer import (
    QSAIndexer,
    apply_qsa_rmsnorm,
    apply_qsa_rope,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="AMD QSA requires ROCm",
)

requires_qsa_kernels = pytest.mark.skipif(
    not HAS_TRITON,
    reason="AMD QSA kernels require Triton",
)


def _qsa_sparse_paged_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    output = torch.zeros_like(q)
    repeats = q.shape[1] // k_cache.shape[2]
    page_size = k_cache.shape[1]
    for row in range(q.shape[0]):
        logical = logical_indices[row]
        logical = logical[logical >= 0].long()
        if not logical.numel():
            continue
        request = token_to_req[row].long()
        pages = block_table[request, logical // page_size].long()
        offsets = logical % page_size
        keys = k_cache[pages, offsets].repeat_interleave(repeats, dim=1)
        values = v_cache[pages, offsets].repeat_interleave(repeats, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), keys.float())
        probabilities = torch.softmax(scores * softmax_scale, dim=-1)
        output[row] = torch.einsum("hk,khd->hd", probabilities, values.float()).to(
            q.dtype
        )
    return output


def test_qsa_rope_uses_platform_dispatch() -> None:
    tensor = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
    positions = torch.tensor([0, 1])
    calls = []

    def apply_rotary_emb(
        rotary_input: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        calls.append((rotary_input, cos, sin))
        return rotary_input + 1

    rotary_emb = SimpleNamespace(
        rotary_dim=2,
        apply_rotary_emb=apply_rotary_emb,
        _match_cos_sin_cache_dtype=lambda _: torch.zeros(2, 4),
    )

    output = apply_qsa_rope(rotary_emb, positions, tensor)

    assert len(calls) == 1
    torch.testing.assert_close(output[..., :2], tensor[..., :2] + 1)
    torch.testing.assert_close(output[..., 2:], tensor[..., 2:])


def test_qsa_rmsnorm_uses_portable_implementation(default_vllm_config) -> None:
    norm = GemmaRMSNorm(4, eps=1e-6)
    norm.weight.data.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))
    tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    output = apply_qsa_rmsnorm(norm, tensor)

    torch.testing.assert_close(output, norm.forward_native(tensor))


def _make_attn(*, use_fused: bool) -> SimpleNamespace:
    """The main-attention fields the fused QSA prepare reads from its owner."""
    return SimpleNamespace(
        use_fused_qsa_prepare=use_fused,
        kv_cache=torch.zeros(1, 2, 16, 8),
        kv_cache_dtype="auto",
        q_norm=GemmaRMSNorm(4, eps=1e-6),
        k_norm=GemmaRMSNorm(4, eps=1e-6),
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )


def _make_indexer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    use_fused: bool,
    skip_topk: bool = True,
    num_tokens: int = 2,
) -> QSAIndexer:
    """A QSAIndexer whose unfused path runs for real, with no projection weights.

    Both branches have to be reachable: a fused-path test is only meaningful if
    the unfused one it replaces would otherwise have executed. The step leaves
    the selection unwritten, so the top-k must not run.
    """
    heads, head_dim = 2, 4
    indexer = QSAIndexer.__new__(QSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_n_heads = heads
    indexer.index_kv_heads = 1
    indexer.index_head_dim = head_dim
    indexer.compress_ratio = 2
    indexer.indexer_dtype = torch.bfloat16
    indexer.use_fused_pre_indexer = use_fused
    indexer.skip_topk = skip_topk
    monkeypatch.setattr(
        indexer, "_select", lambda *args, **kwargs: pytest.fail("ran the top-k")
    )
    indexer.index_qk_proj = lambda hidden_states: (
        torch.zeros(hidden_states.shape[0], (heads + 1) * head_dim),
        None,
    )
    indexer.q_layernorm = GemmaRMSNorm(head_dim, eps=1e-6)
    indexer.k_layernorm = GemmaRMSNorm(head_dim, eps=1e-6)
    indexer.rotary_emb = SimpleNamespace(
        cos_sin_cache=torch.zeros(16, head_dim),
        rotary_dim=head_dim // 2,
        apply_rotary_emb=lambda tensor, cos, sin: tensor,
        _match_cos_sin_cache_dtype=lambda _: torch.zeros(16, head_dim),
    )
    # The raw cache's full width carries the MRoPE position tail that the fused
    # kernel writes; key_cache is only the leading key columns.
    indexer.raw_key_cache = SimpleNamespace(
        kv_cache=torch.zeros(1, 4, 1, head_dim + 12),
        key_cache=torch.zeros(1, 4, 1, head_dim),
        cache_rope_positions=True,
        rope_position_offset=head_dim,
    )
    indexer.compressed_key_cache = SimpleNamespace(
        kv_cache=torch.zeros(1, 2, 1, head_dim)
    )
    raw_metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        slot_mapping=torch.arange(num_tokens),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_tokens], dtype=torch.int32),
        logical_positions=torch.arange(num_tokens),
        token_to_req=torch.zeros(num_tokens, dtype=torch.int32),
    )
    compressed_metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        slot_mapping=torch.arange(num_tokens),
        k_work_metadata=torch.zeros(1, 2, dtype=torch.int32),
    )
    monkeypatch.setattr(
        indexer, "_metadata", lambda: (raw_metadata, compressed_metadata)
    )
    indexer.test_metadata = (raw_metadata, compressed_metadata)
    return indexer


# The two ways a step leaves the selection unwritten but still writes the
# caches: an MTP draft step reusing the first step's selection, and a step
# whose attention runs dense.
skips_selection = pytest.mark.parametrize(
    ("skip_topk", "skip_scoring"),
    [(True, False), (False, True)],
    ids=["mtp-reuse", "dense"],
)


@skips_selection
@pytest.mark.usefixtures("default_vllm_config")
def test_qsa_fused_prepare_replaces_the_unfused_chain(
    monkeypatch: pytest.MonkeyPatch, skip_topk: bool, skip_scoring: bool
) -> None:
    indexer = _make_indexer(monkeypatch, use_fused=True, skip_topk=skip_topk)
    attn = _make_attn(use_fused=True)
    calls = []
    main_outputs = (torch.empty(0), torch.empty(0))

    def fake_prepare(*args, **kwargs):
        calls.append((args, kwargs))
        return main_outputs

    monkeypatch.setattr(qsa_indexer, "qsa_prepare", fake_prepare)
    monkeypatch.setattr(
        QSAIndexer,
        "_update_and_compress",
        lambda *args, **kwargs: pytest.fail("fused path ran the unfused chain"),
    )
    rows = torch.tensor([[3, 1, -1], [5, 2, 0]], dtype=torch.int32)
    qkv = torch.zeros(4, 16)
    slot_mapping = torch.arange(4)
    gate_out = torch.empty(4, 1, 4)

    actual, actual_main = QSAIndexer.forward(
        indexer,
        torch.zeros(2, 8),
        torch.tensor([7, 8]),
        rows,
        attn=attn,
        qkv=qkv,
        slot_mapping=slot_mapping,
        gate_out=gate_out,
        skip_scoring=skip_scoring,
    )

    assert actual is rows
    assert actual_main is main_outputs
    assert len(calls) == 1
    args, kwargs = calls[0]
    passed = inspect.signature(qsa_prepare).bind(*args, **kwargs).arguments
    _, compressed_metadata = indexer.test_metadata
    # The kernel addresses the raw cache at its full width and writes the MRoPE
    # position tail itself, so it needs kv_cache, not the key_cache view.
    assert passed["state_cache"] is indexer.raw_key_cache.kv_cache
    assert passed["compressed_cache"] is indexer.compressed_key_cache.kv_cache
    assert passed["k_work_metadata"] is compressed_metadata.k_work_metadata
    assert passed["compress_ratio"] == indexer.compress_ratio
    assert passed["rope_pos_offset"] == indexer.index_head_dim
    # Main attention: only the real tokens, the vLLM cache viewed per token,
    # and the gate landing in the caller's buffer.
    assert passed["main_qkv"].shape[0] == 2
    assert passed["main_qkv"].data_ptr() == qkv.data_ptr()
    assert passed["main_slot_mapping"].shape == (2,)
    assert passed["main_kv_cache"].shape == (1, 16, 2, 8)
    assert passed["main_kv_cache"].data_ptr() == attn.kv_cache.data_ptr()
    assert passed["main_gate_out"].shape[0] == 2
    assert passed["main_gate_out"].data_ptr() == gate_out.data_ptr()
    assert passed["main_q_norm_weight"] is attn.q_norm.weight
    assert passed["main_k_norm_weight"] is attn.k_norm.weight


@skips_selection
@pytest.mark.usefixtures("default_vllm_config")
def test_qsa_unsupported_config_keeps_the_unfused_chain(
    monkeypatch: pytest.MonkeyPatch, skip_topk: bool, skip_scoring: bool
) -> None:
    indexer = _make_indexer(monkeypatch, use_fused=False, skip_topk=skip_topk)
    monkeypatch.setattr(
        qsa_indexer,
        "qsa_prepare",
        lambda *args, **kwargs: pytest.fail("unfused path ran the fused kernel"),
    )
    updates = []
    monkeypatch.setattr(
        QSAIndexer,
        "_update_and_compress",
        lambda *args, **kwargs: updates.append(args),
    )
    rows = torch.tensor([[3, 1, -1], [5, 2, 0]], dtype=torch.int32)

    actual, main_outputs = QSAIndexer.forward(
        indexer,
        torch.zeros(2, 8),
        torch.tensor([7, 8]),
        rows,
        attn=_make_attn(use_fused=False),
        skip_scoring=skip_scoring,
    )

    assert actual is rows
    assert main_outputs is None
    assert len(updates) == 1


@pytest.mark.parametrize(
    ("kv_quant_mode", "aiter_enabled", "dense"),
    [
        pytest.param(KVQuantMode.NONE, True, True, id="bf16"),
        pytest.param(KVQuantMode.FP8_PER_TENSOR, True, True, id="fp8"),
        # Only the Octave kernels read Octave slots.
        pytest.param(KVQuantMode.OCTAVE_K3V4, True, False, id="octave"),
        pytest.param(KVQuantMode.NONE, False, False, id="no-aiter"),
    ],
)
def test_qsa_rocm_builder_marks_steps_that_select_every_token_dense(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    kv_quant_mode: KVQuantMode,
    aiter_enabled: bool,
    dense: bool,
) -> None:
    """With an indexer budget of 2048 and compress ratio 4, a row at position
    `p <= 2050` selects every token of its prefix, so a step whose sequences
    all fit runs dense attention over a bf16 or fp8 cache when AITER is on.
    Longer, decode-only and speculative steps keep the sparse path, as do
    Octave caches, AITER off and GPUs other than gfx950."""
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpROCmQSAMetadataBuilder

    # Runner probes, patched so that one runner covers both sides of each gate.
    monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: aiter_enabled)
    Qwen4ExpTextConfig(
        architectures=["Qwen4ExpForCausalLM"],
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=256,
        indexer_budget=2048,
        indexer_compress_ratio=4,
    ).save_pretrained(tmp_path)
    model_config = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True)
    device = torch.device("cpu")

    def builder_for(
        *, speculative: bool = False, gfx950: bool = True
    ) -> Qwen4ExpROCmQSAMetadataBuilder:
        monkeypatch.setattr("vllm.platforms.rocm.on_gfx950", lambda: gfx950)
        config = VllmConfig(model_config=model_config)
        if speculative:
            config.speculative_config = SpeculativeConfig(
                method="ngram", num_speculative_tokens=3
            )
        spec = AttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.bfloat16,
            kv_quant_mode=kv_quant_mode,
        )
        return Qwen4ExpROCmQSAMetadataBuilder(spec, ["attn"], config, device)

    def is_dense(
        builder: Qwen4ExpROCmQSAMetadataBuilder,
        seq_lens: list[int],
        query_lens: list[int],
    ) -> bool:
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=seq_lens, query_lens=query_lens), 16, device
        )
        return getattr(builder.build(0, common), "use_dense_attention", False)

    builder = builder_for()
    # A 512-token chunk ending at position 2050, next to a decode row.
    step = ([2051, 300], [512, 1])
    assert [
        is_dense(builder, *step),
        is_dense(builder, [2052, 300], [512, 1]),
        is_dense(builder, [2051, 300], [1, 1]),
        is_dense(builder_for(speculative=True), *step),
        is_dense(builder_for(gfx950=False), *step),
    ] == [dense, False, False, False, False]


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param({}, True, id="qwen3_8_flash_next"),
        pytest.param({"is_neox_style": False}, False, id="not-neox"),
        pytest.param({"rotary_dim": 128}, False, id="rotary-dim"),
        pytest.param({"mrope_interleaved": False}, False, id="mrope-not-interleaved"),
        pytest.param({"mrope_section": (11, 11, 10, 0)}, False, id="mrope-section-len"),
    ],
)
def test_fused_pre_indexer_gate_is_config_shaped(overrides, expected) -> None:
    # Qwen3.8-Flash-Next's indexer geometry, which both vendors satisfy.
    rotary = SimpleNamespace(
        rotary_dim=64,
        is_neox_style=True,
        mrope_section=(11, 11, 10),
        mrope_interleaved=True,
    )
    for name, value in overrides.items():
        setattr(rotary, name, value)

    assert (
        supports_fused_pre_indexer(
            rotary, head_dim=128, num_kv_heads=1, compress_ratio=4
        )
        is expected
    )


def test_qsa_selection_uses_portable_topk_on_rocm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = 2
    token_topk = 8
    compress_ratio = 4
    block_topk = token_topk // compress_ratio
    blocks = torch.empty((rows, block_topk), dtype=torch.int32)
    visible_blocks = torch.tensor([4, 6], dtype=torch.int32)
    logits = torch.empty((rows, 8), dtype=torch.float32)
    selection_output = torch.empty(
        (rows, token_topk + compress_ratio - 1), dtype=torch.int32
    )
    topk_call: dict[str, Any] = {}

    monkeypatch.setattr(
        qsa_ops,
        "qsa_mqa_paged",
        lambda *args, **kwargs: (logits, visible_blocks),
    )
    monkeypatch.setattr(qsa_ops.current_platform, "is_cuda", lambda: False)

    def top_k_per_row_decode(
        topk_logits,
        next_n,
        seq_lens,
        raw_topk_indices,
        num_rows,
        stride0,
        stride1,
        topk_tokens,
    ) -> None:
        topk_call.update(
            logits=topk_logits,
            next_n=next_n,
            seq_lens=seq_lens,
            raw_topk_indices=raw_topk_indices,
            num_rows=num_rows,
            strides=(stride0, stride1),
            topk_tokens=topk_tokens,
        )
        raw_topk_indices.zero_()

    def expand_qsa_block_indices(*args) -> None:
        args[-1].fill_(-1)

    monkeypatch.setattr(qsa_ops.ops, "top_k_per_row_decode", top_k_per_row_decode)
    monkeypatch.setattr(
        qsa_ops,
        "expand_qsa_block_indices_cuda",
        expand_qsa_block_indices,
    )

    output = qsa_ops.qsa_select_paged_tokens(
        torch.empty((rows, 1, 1)),
        torch.empty((1, 4, 1, 1)),
        torch.empty((1, 2), dtype=torch.int32),
        torch.zeros(rows, dtype=torch.int32),
        torch.arange(rows, dtype=torch.int32),
        torch.tensor([8], dtype=torch.int32),
        token_topk,
        compress_ratio,
        selection_output,
    )

    assert output is selection_output
    assert torch.all(output == -1)
    assert topk_call["logits"] is logits
    assert topk_call["next_n"] == 1
    assert topk_call["seq_lens"] is visible_blocks
    assert topk_call["raw_topk_indices"].shape == blocks.shape
    assert topk_call["num_rows"] == rows
    assert topk_call["strides"] == (logits.stride(0), logits.stride(1))
    assert topk_call["topk_tokens"] == block_topk


def _qsa_mqa_paged_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    visible_lengths: torch.Tensor,
) -> torch.Tensor:
    pages = page_table.index_select(0, token_to_req.long()).long()
    keys = k_cache[pages, :, 0, :].flatten(1, 2)
    scores = torch.einsum("rhd,rnd->rnh", q.float(), keys.float())
    logits = torch.relu(scores).sum(dim=-1) / math.sqrt(q.shape[-1])
    positions = torch.arange(keys.shape[1], device=q.device).unsqueeze(0)
    return logits.masked_fill(positions >= visible_lengths.unsqueeze(1), -torch.inf)


def _indexer_tensor(shape: tuple[int, ...], dtype: str) -> torch.Tensor:
    torch_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp8": current_platform.fp8_dtype(),
    }[dtype]
    return torch.randn(shape, device="cuda").to(torch_dtype)


class _KernelSpy:
    """Counts launches of a Triton kernel."""

    def __init__(self, kernel) -> None:
        self.kernel = kernel
        self.launches = 0

    def __getitem__(self, grid):
        self.launches += 1
        return self.kernel[grid]


@requires_qsa_kernels
@pytest.mark.parametrize("rows_profile", [3, 4], ids=["cdna3_rows", "cdna4_rows"])
@pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp8"])
@pytest.mark.parametrize("case", ["mixed", "decode1", "decode_max", "decode_over"])
def test_qsa_mqa_paged_matches_reference(
    monkeypatch: pytest.MonkeyPatch, rows_profile: int, dtype: str, case: str
) -> None:
    # mixed: a prefill chunk, a decode request and rows with nothing visible
    # share one 16-row block of the tiled kernel, whose widest row sees 257
    # columns (one past a 64-column block). decode*: one row per request,
    # lengths ending mid-page; up to the profile's max rows use the one-row
    # kernel with that profile's tile, one more uses the tiled kernel. The
    # profile is forced for this GPU's CDNA version, so the tiled kernel's
    # dot dtype still follows the hardware.
    profile = qsa_ops._ROWS_KERNEL_PROFILES[rows_profile]
    monkeypatch.setattr(
        qsa_ops, "_ROWS_KERNEL_PROFILES", {qsa_ops.get_cdna_version(): profile}
    )
    max_rows = profile[0]
    spy = _KernelSpy(qsa_ops._qsa_mqa_paged_rows_kernel)
    monkeypatch.setattr(qsa_ops, "_qsa_mqa_paged_rows_kernel", spy)
    set_random_seed(0)
    page_size, compress_ratio, table_width = 16, 4, 24
    if case == "mixed":
        positions = [range(986, 1029), range(159, 162), range(3)]
        lengths = torch.tensor([1029, 162, 3], device="cuda", dtype=torch.int32)
        token_to_req = torch.tensor(
            [r for r, p in enumerate(positions) for _ in p],
            device="cuda",
            dtype=torch.int32,
        )
        query_positions = torch.tensor(
            [i for p in positions for i in p], device="cuda", dtype=torch.int64
        )
    else:
        num_requests = {"decode1": 1, "decode_max": max_rows}.get(case, max_rows + 1)
        lengths = torch.randint(
            1,
            1500,
            (num_requests,),
            device="cuda",
            dtype=torch.int32,
        )
        token_to_req = torch.arange(num_requests, device="cuda", dtype=torch.int32)
        query_positions = (lengths - 1).to(torch.int64)
    num_requests = lengths.numel()
    num_pages = num_requests * table_width + 8
    q = _indexer_tensor((token_to_req.numel(), 2, 32), dtype)
    k_cache = _indexer_tensor((num_pages, page_size, 1, 32), dtype)
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32)[
        : num_requests * table_width
    ].view(num_requests, table_width)

    logits, visible_blocks = qsa_ops.qsa_mqa_paged(
        q,
        k_cache,
        page_table,
        token_to_req,
        query_positions,
        lengths,
        compress_ratio,
        single_row_decode=case != "mixed",
    )

    assert spy.launches == (case in ("decode1", "decode_max"))
    expected_visible = torch.minimum(
        (query_positions + 1) // compress_ratio,
        lengths[token_to_req.long()] // compress_ratio,
    ).to(torch.int32)
    torch.testing.assert_close(visible_blocks, expected_visible, rtol=0, atol=0)
    # Logits at or past visible_blocks are undefined.
    columns = torch.arange(logits.shape[1], device="cuda")
    logits = logits.masked_fill(columns >= expected_visible[:, None], -torch.inf)
    expected = _qsa_mqa_paged_reference(
        q, k_cache, page_table, token_to_req, expected_visible
    )
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)


def _flydsl_scorer_unavailable() -> bool:
    if not current_platform.is_rocm() or qsa_ops.get_cdna_version() != 4:
        return True
    try:
        import aiter.ops.qsa  # noqa: F401
        from aiter.ops.flydsl.kernels.mqa_logits import (  # noqa: F401
            qsa_flydsl_layout,
        )
    except ImportError:
        return True
    return False


@requires_qsa_kernels
@pytest.mark.skipif(
    _flydsl_scorer_unavailable(), reason="needs gfx950 and AITER's FlyDSL QSA scorer"
)
@pytest.mark.parametrize("case", ["pool", "view", "bounded"])
def test_qsa_flydsl_layout_scores_match_reference(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """AITER's scorer with `allow_flydsl` over `_flydsl_layout`'s 16-row pages
    runs its FlyDSL kernel and matches the reference: for a contiguous cache
    pool, for a cache view it first gathers ("view", with invalid pages past a
    request's visible columns), and for a column bound below the page-table
    capacity ("bounded")."""
    import aiter.ops.qsa as aiter_qsa

    calls = []
    flydsl_scores = aiter_qsa.qsa_paged_mqa_logits_flydsl

    def counted_scores(*args, **kwargs):
        calls.append(1)
        return flydsl_scores(*args, **kwargs)

    monkeypatch.setattr(aiter_qsa, "qsa_paged_mqa_logits_flydsl", counted_scores)
    set_random_seed(0)
    # Qwen4MoE's indexer: 4 heads of 128, compress ratio 4. 32-row pages
    # are read as two of the scorer's 16-row pages.
    page_size, compress_ratio, table_width, head_dim = 32, 4, 16, 128
    positions = [range(1700, 2000), range(860, 900)]
    lengths = torch.tensor([2000, 900], device="cuda", dtype=torch.int32)
    token_to_req = torch.tensor(
        [r for r, p in enumerate(positions) for _ in p],
        device="cuda",
        dtype=torch.int32,
    )
    query_positions = torch.tensor(
        [i for p in positions for i in p], device="cuda", dtype=torch.int64
    )
    num_pages = lengths.numel() * table_width + 8
    q = _indexer_tensor((token_to_req.numel(), 4, head_dim), "bf16")
    k_cache = _indexer_tensor((num_pages, page_size, 1, 2 * head_dim), "bf16")
    k_cache = k_cache[..., head_dim:] if case == "view" else k_cache[..., :head_dim]
    if case != "view":
        k_cache = k_cache.contiguous()
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32)[
        : lengths.numel() * table_width
    ].view(lengths.numel(), table_width)
    reference_table = page_table.clone()
    if case == "view":
        # Request 1 sees 225 blocks (pages 0-7); the gather maps these to -1.
        page_table[1, 12] = -1
        page_table[1, 13] = num_pages + 5
    num_columns = 500 if case == "bounded" else table_width * page_size

    layout = qsa_ops._flydsl_layout(q, k_cache, page_table, compress_ratio)
    assert layout is not None
    logits, visible_blocks = aiter_qsa.qsa_paged_mqa_logits(
        q,
        *layout,
        token_to_req,
        query_positions,
        lengths,
        compress_ratio,
        max_columns=num_columns,
        stacked_decode=True,
        allow_flydsl=True,
    )

    assert calls == [1]
    expected_visible = torch.minimum(
        (query_positions + 1) // compress_ratio,
        lengths[token_to_req.long()] // compress_ratio,
    ).to(torch.int32)
    torch.testing.assert_close(visible_blocks, expected_visible, rtol=0, atol=0)
    columns = torch.arange(logits.shape[1], device="cuda")
    logits = logits.masked_fill(columns >= expected_visible[:, None], -torch.inf)
    expected = _qsa_mqa_paged_reference(
        q, k_cache, reference_table, token_to_req, expected_visible
    )[:, : logits.shape[1]]
    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-5)


@requires_qsa_kernels
@pytest.mark.skipif(
    _flydsl_scorer_unavailable(), reason="needs gfx950 and AITER's QSA scorer"
)
@pytest.mark.parametrize("aiter_enabled", [True, False], ids=["aiter", "no_aiter"])
def test_qsa_select_takes_flydsl_layout_for_prefill_only(
    monkeypatch: pytest.MonkeyPatch, aiter_enabled: bool
) -> None:
    """Decode batches are scored without the FlyDSL layout however many rows
    they hold (large or MTP batches); prefill batches build it over only the
    pages the scored columns reach. With AITER disabled (the default), both
    score with the Triton kernel."""
    layouts = []
    triton_calls = []

    def record_layout(q, k_cache, page_table, compress_ratio):
        layouts.append(page_table.shape)
        return None

    real_mqa_paged = qsa_ops.qsa_mqa_paged

    def mqa_paged(*args, **kwargs):
        triton_calls.append(args[0].shape[0])
        return real_mqa_paged(*args, **kwargs)

    monkeypatch.setattr(qsa_ops, "_flydsl_layout", record_layout)
    monkeypatch.setattr(qsa_ops, "qsa_mqa_paged", mqa_paged)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", str(int(aiter_enabled)))
    rocm_aiter_ops.refresh_env_variables()
    try:
        set_random_seed(0)
        page_size, compress_ratio, table_width, rows = 16, 4, 64, 300
        lengths = torch.full((rows,), 100, device="cuda", dtype=torch.int32)
        num_pages = rows * table_width
        args = (
            _indexer_tensor((rows, 2, 32), "bf16"),
            _indexer_tensor((num_pages, page_size, 1, 32), "bf16"),
            torch.arange(num_pages, device="cuda", dtype=torch.int32).view(
                rows, table_width
            ),
            torch.arange(rows, device="cuda", dtype=torch.int32),
            (lengths - 1).long(),
            lengths,
            8,
            compress_ratio,
        )

        qsa_ops.qsa_select_paged_tokens(*args, max_seq_len=100, has_prefill=False)
        assert not layouts
        qsa_ops.qsa_select_paged_tokens(*args, max_seq_len=100, has_prefill=True)
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()
    if aiter_enabled:
        # 100 tokens are 25 compressed blocks: 2 pages of 16.
        assert layouts == [(rows, 2)]
        assert not triton_calls
    else:
        assert not layouts
        assert triton_calls == [rows, rows]


@requires_qsa_kernels
@pytest.mark.parametrize("single_row_decode", [False, True], ids=["tiled", "rows"])
@pytest.mark.parametrize(
    ("page_size", "compress_ratio", "table_width"),
    [(16, 4, 24), (8, 4, 24), (16, 8, 24)],
    ids=["p16_c4", "p8_c4", "p16_c8"],
)
@pytest.mark.parametrize("max_seq_len", [64, 48], ids=["covering", "short"])
def test_qsa_select_bounds_columns_to_max_seq_len(
    monkeypatch: pytest.MonkeyPatch,
    single_row_decode: bool,
    page_size: int,
    compress_ratio: int,
    table_width: int,
    max_seq_len: int,
) -> None:
    # The longest request (64 tokens) sees exactly cdiv(64, compress_ratio)
    # compressed blocks, and its last one gets the top score. A bound that
    # covers it keeps the selection; a shorter bound drops that block.
    monkeypatch.setattr(
        qsa_ops, "_ROWS_KERNEL_PROFILES", {qsa_ops.get_cdna_version(): (32, 32, 4)}
    )
    scored_columns = []
    real_mqa_paged = qsa_ops.qsa_mqa_paged

    def mqa_paged(*args, **kwargs):
        scored_columns.append(kwargs["num_columns"])
        return real_mqa_paged(*args, **kwargs)

    monkeypatch.setattr(qsa_ops, "qsa_mqa_paged", mqa_paged)
    # Where AITER's scorer is installed the scores come from its kernel, which
    # takes the column bound as `max_columns`.
    try:
        import aiter.ops.qsa as aiter_qsa
    except ImportError:
        aiter_qsa = None
    if aiter_qsa is not None:
        real_aiter_logits = aiter_qsa.qsa_paged_mqa_logits

        def aiter_logits(*args, **kwargs):
            scored_columns.append(kwargs["max_columns"])
            return real_aiter_logits(*args, **kwargs)

        monkeypatch.setattr(aiter_qsa, "qsa_paged_mqa_logits", aiter_logits)
    set_random_seed(0)
    token_topk = 8
    num_columns = -(-64 // compress_ratio)
    last_block = num_columns - 1
    lengths = torch.tensor([64, 5, 33, 8, 47, 12, 60], device="cuda", dtype=torch.int32)
    num_requests = lengths.numel()
    num_pages = num_requests * table_width + 8
    q = _indexer_tensor((num_requests, 2, 32), "bf16")
    k_cache = _indexer_tensor((num_pages, page_size, 1, 32), "bf16")
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32)[
        : num_requests * table_width
    ].view(num_requests, table_width)
    last_page = page_table[0, last_block // page_size]
    k_cache[last_page, last_block % page_size, 0] = 4 * q[0].sum(dim=0)
    args = (
        q,
        k_cache,
        page_table,
        torch.arange(num_requests, device="cuda", dtype=torch.int32),
        (lengths - 1).long(),
        lengths,
        token_topk,
        compress_ratio,
    )

    expected = qsa_ops.qsa_select_paged_tokens(
        *args, single_row_decode=single_row_decode
    )
    actual = qsa_ops.qsa_select_paged_tokens(
        *args, single_row_decode=single_row_decode, max_seq_len=max_seq_len
    )

    bounded_columns = -(-max_seq_len // compress_ratio)
    assert scored_columns == [table_width * page_size, bounded_columns]

    def top_block_selected(selection: torch.Tensor) -> bool:
        top = (selection >= last_block * compress_ratio) & (selection < 64)
        return bool(top.any())

    assert top_block_selected(expected[0])
    if max_seq_len >= 64:
        # top-k emits the selected blocks in unspecified order.
        torch.testing.assert_close(
            actual.sort(dim=1).values, expected.sort(dim=1).values, rtol=0, atol=0
        )
    else:
        assert not top_block_selected(actual[0])


@pytest.mark.parametrize(
    "cdna_version,num_cus,base_programs,expected",
    [
        # MI350P: one (block_n, splits, warps) per program band.
        (4, 128, 15, None),
        (4, 128, 16, (128, 16, 2)),
        (4, 128, 24, (32, 16, 4)),
        (4, 128, 47, (64, 16, 1)),
        (4, 128, 64, (64, 8, 1)),
        (4, 128, 383, (32, 4, 1)),
        (4, 128, 384, (128, 1, 1)),
        (4, 128, 544, None),
        (4, 128, 768, (128, 2, 1)),
        (4, 128, 1 << 20, (128, 1, 1)),
        (4, 80, 64, (64, 8, 1)),
        # MI355X and gfx942 keep the shared FP8 rule.
        (4, 256, 64, None),
        (3, 128, 64, None),
        (3, 304, 64, None),
    ],
)
def test_qsa_fp8_few_cus_profile(
    monkeypatch: pytest.MonkeyPatch,
    cdna_version: int,
    num_cus: int,
    base_programs: int,
    expected: tuple[int, int, int] | None,
) -> None:
    monkeypatch.setattr(qsa_ops, "num_compute_units", lambda: num_cus)
    assert qsa_ops._fp8_few_cus_profile(base_programs, cdna_version) == expected


@requires_qsa_kernels
@pytest.mark.parametrize("cdna_version", [3, 4])
# FP8 on 128-CU CDNA4 takes the MI350P launch table, at 256 CUs the shared rule.
@pytest.mark.parametrize(
    "kv_dtype,num_cus", [("bf16", 256), ("fp16", 256), ("fp8", 128), ("fp8", 256)]
)
@pytest.mark.parametrize(
    "num_rows,num_query_heads,num_kv_heads,page_size,first_chunk",
    [
        # Ids give programs (rows x KV heads). BF16 on CDNA3/4 pads the head
        # group to 16 rows. From 32 programs it takes its splits from the
        # program count (on CDNA4, up to 128 programs use more splits and
        # four warps), and from 2048 programs one split writes the output
        # directly. FP8 pads the same way and runs FP8 dots: 32-wide tiles
        # under 32 programs, then 64-wide on CDNA3, and on CDNA4 32-wide up
        # to 128 programs and 64-wide past them. CDNA3 widens K/V instead for
        # a full head group under 32 programs (tp1_p2, tp2_p16).
        pytest.param(1, 24, 2, 1792, False, id="tp1_p2"),
        pytest.param(257, 24, 2, 1792, False, id="tp1_p514"),
        pytest.param(16, 12, 1, 1792, False, id="tp2_p16"),
        pytest.param(513, 12, 1, 1792, False, id="tp2_p513"),
        pytest.param(8, 6, 1, 1024, False, id="tp4_p8"),
        pytest.param(32, 6, 1, 1024, False, id="tp4_p32"),
        pytest.param(128, 6, 1, 1024, False, id="tp4_p128"),
        pytest.param(129, 6, 1, 1024, False, id="tp4_p129"),
        pytest.param(257, 6, 1, 1024, False, id="tp4_p257"),
        pytest.param(513, 6, 1, 1024, False, id="tp4_p513"),
        pytest.param(2048, 6, 1, 1024, False, id="tp4_p2048"),
        pytest.param(1, 3, 1, 1024, False, id="tp8_p1"),
        pytest.param(513, 3, 1, 1024, False, id="tp8_p513"),
        # A first prefill chunk: positions start at 0, so a row selects fewer
        # tokens than the selection width and -1 pads the rest. The kernel
        # stops at the last valid index, in split-K and in one-split launches.
        pytest.param(8, 16, 2, 1792, True, id="tp1_p16_first_chunk"),
        pytest.param(300, 16, 2, 1792, True, id="tp1_p600_first_chunk"),
        pytest.param(2100, 8, 1, 1024, True, id="tp2_p2100_first_chunk"),
    ],
)
def test_qsa_sparse_paged_attention_matches_reference(
    monkeypatch: pytest.MonkeyPatch,
    cdna_version: int,
    num_rows: int,
    num_query_heads: int,
    num_kv_heads: int,
    page_size: int,
    first_chunk: bool,
    kv_dtype: str,
    num_cus: int,
    query_gain: float = 1.0,
) -> None:
    # Every CDNA version's launch profile runs on any ROCm GPU.
    monkeypatch.setattr(qsa_ops, "get_cdna_version", lambda: cdna_version)
    monkeypatch.setattr(qsa_ops, "num_compute_units", lambda: num_cus)
    torch.manual_seed(2)
    head_dim = 256
    num_requests = 2
    num_selected_pages = 64
    num_pages_per_request = num_selected_pages + 1
    num_cache_blocks = num_requests * num_pages_per_request
    indexer_budget = 2048
    indexer_compress_ratio = 4
    selection_width = indexer_budget + indexer_compress_ratio - 1
    dtype = torch.float16 if kv_dtype == "fp16" else torch.bfloat16
    q = (
        torch.randn(num_rows, num_query_heads, head_dim, device="cuda") * query_gain
    ).to(dtype)
    kv_cache = torch.randn(
        num_cache_blocks,
        page_size,
        num_kv_heads,
        2 * head_dim,
        device="cuda",
        dtype=dtype,
    )
    kv_cache[..., :head_dim] /= query_gain
    if kv_dtype == "fp8":
        fp8_dtype = current_platform.fp8_dtype()
        # The kernel's contract is that the cache already holds values in
        # the attention dtype's numeric space; quantize the stored cache and
        # have the reference consume the stored (quantized) values upcast
        # to float, not the original bf16 — the fp8 cast is lossy.
        kv_stored = kv_cache.to(fp8_dtype)
        k_cache, v_cache = kv_stored.split(head_dim, dim=-1)
        ref_k, ref_v = k_cache.float(), v_cache.float()
    else:
        k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
        ref_k, ref_v = k_cache, v_cache
    block_table = (
        torch.randperm(num_cache_blocks, device="cuda")
        .reshape(num_requests, num_pages_per_request)
        .to(torch.int32)
    )
    rows_per_request = math.ceil(num_rows / num_requests)
    row_indices = torch.arange(num_rows, device="cuda", dtype=torch.int32)
    token_to_req = row_indices // rows_per_request
    request_row_counts = torch.tensor(
        [rows_per_request, num_rows - rows_per_request],
        device="cuda",
        dtype=torch.int32,
    )

    context_length = num_pages_per_request * page_size - 1
    block_topk = indexer_budget // indexer_compress_ratio
    compressed_blocks_per_page = page_size // indexer_compress_ratio
    selection = torch.arange(block_topk, device="cuda")
    selected_pages = selection % num_selected_pages
    selected_offsets = selection // num_selected_pages
    row_shifts = 2 * row_indices.unsqueeze(1)
    selected_offsets = (selected_offsets + row_shifts) % compressed_blocks_per_page
    block_indices = (selected_pages * compressed_blocks_per_page + selected_offsets).to(
        torch.int32
    )
    rows_within_request = row_indices % rows_per_request
    query_positions = (
        context_length - request_row_counts[token_to_req.long()] + rows_within_request
    ).to(torch.int64)
    sequence_lengths = torch.full(
        (num_requests,), context_length, device="cuda", dtype=torch.int32
    )
    if first_chunk:
        query_positions = rows_within_request.to(torch.int64)
        sequence_lengths = request_row_counts
        # Each row selects the complete blocks it sees, in a rotated order.
        visible = ((query_positions + 1) // indexer_compress_ratio).clamp(min=1)
        ranks = torch.arange(block_topk, device="cuda")
        block_indices = (
            (ranks.unsqueeze(0) + row_indices.unsqueeze(1)) % visible.unsqueeze(1)
        ).to(torch.int32)
    logical_indices = qsa_ops.expand_qsa_block_indices_cuda(
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        indexer_compress_ratio,
        indexer_budget,
    )
    assert logical_indices.shape == (num_rows, selection_width)

    actual = qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
    )
    expected = _qsa_sparse_paged_attention_reference(
        q,
        ref_k,
        ref_v,
        logical_indices,
        block_table,
        token_to_req,
        q.shape[-1] ** -0.5,
    )

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    # The elementwise bound misses a dropped hi/lo half of the FP8 dots
    # (rel L2 about 2e-2); the kernel stays under 2.5e-3 here.
    diff = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert diff < 5e-3, f"rel L2 {diff:.2e}"


@requires_qsa_kernels
@pytest.mark.parametrize("cdna_version", [3, 4])
@pytest.mark.parametrize(
    "num_rows,num_query_heads,num_kv_heads,page_size",
    [
        pytest.param(8, 6, 1, 1024, id="tp4_p8"),
        pytest.param(513, 6, 1, 1024, id="tp4_p513"),
    ],
)
def test_qsa_sparse_paged_attention_fp8_large_queries(
    monkeypatch: pytest.MonkeyPatch,
    cdna_version: int,
    num_rows: int,
    num_query_heads: int,
    num_kv_heads: int,
    page_size: int,
) -> None:
    # Query row maxima of about 900 exceed both e4m3 maxima (240 fnuz, 448 fn);
    # the keys shrink by the same gain, so the scores are as at gain 1. Fails
    # if the query is cast to e4m3 unscaled.
    test_qsa_sparse_paged_attention_matches_reference(
        monkeypatch,
        cdna_version,
        num_rows,
        num_query_heads,
        num_kv_heads,
        page_size,
        False,
        kv_dtype="fp8",
        num_cus=num_compute_units(),
        query_gain=256.0,
    )


@requires_qsa_kernels
@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "fp8_e4m3"])
def test_qsa_impl_constructs_with_fp8_kv(kv_cache_dtype: str) -> None:
    """QSA accepts FP8 KV cache dtypes without probing FlashAttention."""
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAImpl

    impl = Qwen4ExpQSAImpl(
        num_heads=24,
        head_size=128,
        scale=0.088,
        num_kv_heads=2,
        kv_cache_dtype=kv_cache_dtype,
    )
    assert impl.kv_cache_dtype == kv_cache_dtype


@pytest.mark.parametrize("dense", [False, True], ids=["sparse", "dense"])
def test_qsa_step_runs_the_attention_its_metadata_selects(
    monkeypatch: pytest.MonkeyPatch, dense: bool
) -> None:
    """A dense step leaves the top-k buffer unwritten, so it must skip the
    scoring and not run the sparse attention, which reads that buffer."""
    from vllm.models.qwen4_exp.amd import qsa
    from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAMetadata

    calls: list[Any] = []
    query = torch.zeros(2, 1, 8)

    class Indexer:
        output_width = 8
        raw_key_cache = SimpleNamespace(prefix="indexer")

        def __call__(self, *args: Any, skip_scoring: bool, **kwargs: Any) -> Any:
            calls.append(("skip_scoring", skip_scoring))
            return torch.empty(2, self.output_width), (query, None)

    layer = SimpleNamespace(
        layer_name="attn",
        kv_cache=torch.zeros(1),
        topk_indices_buffer=torch.empty(2, 8, dtype=torch.int32),
        indexer=Indexer(),
        impl=SimpleNamespace(
            forward=lambda *args, **kwargs: calls.append("sparse"),
            forward_dense=lambda *args, **kwargs: calls.append("dense"),
        ),
    )
    metadata = {
        "attn": Qwen4ExpQSAMetadata(
            num_actual_tokens=2,
            max_query_len=2,
            block_table=torch.zeros(1, 1, dtype=torch.int32),
            slot_mapping=torch.zeros(2, dtype=torch.int64),
            use_dense_attention=dense,
        ),
        "indexer": SimpleNamespace(
            query_start_loc=None, seq_lens=None, max_seq_len=2, token_to_req=None
        ),
    }
    monkeypatch.setattr(
        qsa, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata)
    )
    hidden_states = torch.zeros(2, 8)
    qsa.Qwen4ExpQSAAttention._run_qsa(
        layer,
        hidden_states,
        torch.arange(2),
        None,
        None,
        None,
        torch.zeros(2, 1, 8),
        gate=torch.ones(2),
    )
    assert calls == [("skip_scoring", dense), "dense" if dense else "sparse"]


@requires_qsa_kernels
# Qwen3.8-Flash-Next's 24 query and 2 KV heads per rank at TP 1, 2, 4 and 8.
@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads"),
    [(24, 2), (12, 1), (6, 1), (3, 1)],
    ids=["tp1", "tp2", "tp4", "tp8"],
)
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "float16", "fp8"])
@pytest.mark.parametrize(
    ("seq_lens", "query_lens"),
    [
        pytest.param([1024], [1024], id="short-prefill"),
        # A chunk ending at the last dense position, a whole prefill and a
        # decode row.
        pytest.param([2051, 700, 900], [300, 700, 1], id="mixed"),
    ],
)
def test_qsa_dense_attention_matches_sparse_on_steps_that_select_every_token(
    seq_lens: list[int],
    query_lens: list[int],
    kv_cache_dtype: str,
    num_heads: int,
    num_kv_heads: int,
) -> None:
    pytest.importorskip("aiter.ops.triton.unified_attention")
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAImpl
    from vllm.models.qwen4_exp.common.qsa import Qwen4ExpQSAMetadata

    torch.manual_seed(0)
    num_rows, num_reqs = sum(query_lens), len(seq_lens)
    token_to_req = torch.cat(
        [torch.full((n,), r, dtype=torch.int32) for r, n in enumerate(query_lens)]
    ).cuda()
    positions = torch.cat(
        [torch.arange(s - n, s) for s, n in zip(seq_lens, query_lens)]
    ).cuda()
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    compressed_page, compressed_pages = 64, 9
    selection = qsa_ops.qsa_select_paged_tokens(
        torch.randn(num_rows, 4, 128, device="cuda", dtype=torch.bfloat16),
        torch.randn(
            num_reqs * compressed_pages,
            compressed_page,
            1,
            128,
            device="cuda",
            dtype=torch.bfloat16,
        ),
        torch.randperm(num_reqs * compressed_pages, device="cuda")
        .to(torch.int32)
        .view(num_reqs, compressed_pages),
        token_to_req,
        positions,
        seq_lens_t,
        2048,
        4,
    )
    # Every row selects exactly its causal prefix, the premise of the dense path.
    width = selection.shape[1]
    columns = torch.arange(width, device="cuda", dtype=torch.int32)
    selected = torch.where(selection >= 0, selection, width).sort(dim=1).values
    assert torch.equal(
        selected, torch.where(columns <= positions[:, None], columns, width)
    )

    # Qwen3.8-Flash-Next's head size and its block size at TP2.
    head_dim, page_size, pages = 256, 1600, 2
    impl = Qwen4ExpQSAImpl(
        num_heads, head_dim, head_dim**-0.5, num_kv_heads, kv_cache_dtype
    )
    dtype = torch.float16 if kv_cache_dtype == "float16" else torch.bfloat16
    kv_cache = torch.randn(
        num_reqs * pages, num_kv_heads, page_size, 2 * head_dim, device="cuda"
    ).to(dtype)
    # FP8 scales other than one; powers of two keep the folded reference exact.
    k_scale, v_scale = (0.25, 4.0) if kv_cache_dtype == "fp8" else (1.0, 1.0)
    if kv_cache_dtype == "fp8":
        kv_cache = kv_cache.to(current_platform.fp8_dtype()).view(torch.uint8)
    query = torch.randn(num_rows, num_heads, head_dim, device="cuda", dtype=dtype)
    metadata = Qwen4ExpQSAMetadata(
        num_actual_tokens=num_rows,
        max_query_len=max(query_lens),
        block_table=torch.randperm(num_reqs * pages, device="cuda")
        .to(torch.int32)
        .view(num_reqs, pages),
        slot_mapping=torch.empty(0, device="cuda"),
    )

    def layer(k: float, v: float) -> SimpleNamespace:
        return SimpleNamespace(
            topk_indices_buffer=selection,
            _k_scale=torch.tensor(k, device="cuda"),
            _v_scale=torch.tensor(v, device="cuda"),
            _k_scale_float=k,
            _v_scale_float=v,
        )

    dense = impl.forward_dense(
        layer(k_scale, v_scale),
        query,
        kv_cache,
        metadata,
        torch.empty_like(query),
        query_start_loc=torch.tensor(
            [0, *itertools.accumulate(query_lens)], dtype=torch.int32, device="cuda"
        ),
        seq_lens=seq_lens_t,
        max_seq_len=max(seq_lens),
    )
    # The AMD sparse path takes unit FP8 scales only; fold the scales into its
    # query and output instead.
    sparse = (
        impl.forward(
            layer(1.0, 1.0),
            query * k_scale,
            kv_cache,
            metadata,
            torch.empty_like(query),
            token_to_req=token_to_req,
        )
        * v_scale
    )

    torch.testing.assert_close(dense, sparse, rtol=2e-2, atol=2e-2)
