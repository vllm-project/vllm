# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark drafters' Rubin fast path (`drafter.fast_path`), the specialized
drafter classes' capabilities and the K3 target's verification / output-sink glue
under the specialized decode.

CPU (pytest, no kernel launch): the GQA tables' tactics, the coverage of every
drafter batch the chosen deployments capture (the decode roles' capture lists,
max_num_seqs and k) by the strict pieces' tables, the strict-coverage drafter
refusal, the fused-Markov bypass rules of the speculator hook, the eager context
step's row sharding, the K3 `SpecDecodeVerifier` opt-in and the captured steps'
output sinks.

GPU tests: `test_dspark_gqa_fastpath_gpu.py`, `test_dspark_gqa_attention_int.py`,
`test_specialized_decode_sampled_verify_gpu.py`.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("cutlass")

import torch  # noqa: E402

from vllm.models.kimi_k3.nvidia.specialized_decode import runtime  # noqa: E402
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import (  # noqa: E402
    fast_path as draft,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import (  # noqa: E402
    model as drafter_model,
)

K7_SIZES = sorted({7 * b for b in range(1, 33)} | {8 * b for b in range(1, 65)})
K3_SIZES = [
    6, 8, 15, 16, 18, 20, 21, 24, 30, 32, 39, 40, 45, 48, 54, 56, 63, 64, 66, 68, 69,
    72, 75, 76, 78, 80, 81, 84, 87, 88, 90, 92, 93, 96, 100, 102, 104, 108, 112, 114,
    116, 120, 124, 126, 128, 132, 136, 138, 144, 150, 152, 156, 160, 162, 168, 174,
    176, 180, 184, 186, 192, 200, 204, 208, 216, 224, 228, 232, 240, 248, 252, 256,
    264, 272, 276, 288, 300, 304, 312, 320, 324, 336, 348, 352, 360, 368, 372, 384,
    400, 416, 432, 448, 464, 480, 496, 512, 528, 544, 560, 576, 592, 608, 624, 640,
]  # fmt: skip
# K3_SIZES at draft length 5 (the served release draft config:
# --k-override C128-1P1D=5,C160-1P1D-llh=5): its verify batches x 6, its drafter
# batches x 5, cap 160 x 6.
K5_SIZES = [
    10, 12, 24, 25, 30, 35, 36, 40, 48, 50, 60, 65, 72, 75, 80, 84, 90, 96, 102, 105,
    108, 110, 114, 115, 120, 125, 126, 130, 132, 135, 138, 140, 144, 145, 150, 155, 156,
    160, 162, 168, 170, 174, 180, 186, 190, 192, 198, 200, 204, 210, 216, 220, 228, 230,
    234, 240, 250, 252, 260, 264, 270, 276, 280, 288, 290, 300, 306, 310, 312, 320, 324,
    336, 340, 342, 348, 360, 372, 378, 380, 384, 396, 400, 408, 414, 420, 432, 440, 450,
    456, 460, 468, 480, 486, 500, 504, 520, 522, 528, 540, 552, 558, 560, 576, 580, 600,
    620, 624, 640, 648, 672, 696, 720, 744, 768, 792, 800, 816, 840, 864, 888, 912, 936,
    960,
]  # fmt: skip
# The decode roles of the chosen points (the served configs'
# recipes): (TP, k, max_num_seqs, max capture size, capture sizes);
# "-k5": the k5 variants of C128 / C160.
POINTS = {
    "C1": (16, 7, 32, 256, [s for s in K7_SIZES if s <= 256]),
    "C16-1P2D": (16, 7, 64, 512, K7_SIZES),
    "C72-1P3D": (16, 7, 64, 512, K7_SIZES),
    "C48-1P1D": (16, 7, 48, 384, [s for s in K7_SIZES if s <= 384]),
    "C64": (16, 7, 64, 512, K7_SIZES),
    "C128-1P1D": (16, 3, 160, 640, K3_SIZES),
    "C160-1P1D-llh": (16, 3, 160, 640, K3_SIZES),
    "C128-1P1D-k5": (16, 5, 160, 960, K5_SIZES),
    "C160-1P1D-llh-k5": (16, 5, 160, 960, K5_SIZES),
    "C512": (4, 3, 128, 512, [4 * b for b in range(1, 129)]),
}


def _config(tp, k, seqs, cap, sizes):
    return SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_capture_sizes=sizes, max_cudagraph_capture_size=cap
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=seqs),
    )


def _batches(point):
    tp, k, seqs, cap, sizes = POINTS[point]
    return tp, k, draft.draft_batches(_config(tp, k, seqs, cap, sizes), k)


def test_chosen_points_drafter_batches():
    """The drafter batches the chosen deployments capture (draft_batches on their
    decode capture lists): every request count up to max_num_seqs at k7 (but the ones
    no k7 / k8 multiple rounds to), B2-B160 at k3 TP16, B2-B128 at C512."""
    tp, k, batches = _batches("C1")
    assert batches == list(range(1, 33))
    tp, k, batches = _batches("C64")
    assert batches[0] == 1 and batches[-1] == 64 and 33 not in batches
    tp, k, batches = _batches("C128-1P1D")
    assert (k, batches[0], batches[-1]) == (3, 2, 160) and 1 not in batches
    tp, k, batches = _batches("C128-1P1D-k5")
    assert (k, batches[0], batches[-1], len(batches)) == (5, 2, 160, 90)
    assert 1 not in batches
    tp, k, batches = _batches("C512")
    assert (tp, k, batches[0], batches[-1]) == (4, 3, 2, 128)


@pytest.mark.parametrize("point", [p for p, v in POINTS.items() if v[0] == 16])
def test_tp16_points_strict_tables_cover_every_batch(point):
    """At TP16 = DCP16 every captured drafter batch of the point has fused Markov
    sampling, the sharded context step at its context rows and Lamport all-reduce
    sites at its query rows (under strict coverage the build refuses otherwise)."""
    tp, k, batches = _batches(point)
    top = max(batches)
    markov = draft.batch_table(draft.closed(draft.GQA_FUSED_MARKOV[tp], top))
    context = draft.closed(draft.GQA_FAST_CONTEXT[tp], top * (k + 1))
    sites = draft.closed(draft.GQA_FAST_AR[tp], top * k)
    for b in batches:
        assert markov.get(b), (point, b)
        assert draft.covered(context, b * (k + 1), k), (point, b)
        assert draft.covered(sites, b * k, k), (point, b)


def test_c512_strict_tables_cover_every_batch():
    """At C512's TP4 drafter (k3 B2-B128 per DP rank) every captured drafter batch
    has the vocabulary-parallel Markov sampling (the fused kernels cannot hold TP4
    at Markov rank 512), the sharded context step and Lamport all-reduce sites."""
    tp, k, batches = _batches("C512")
    top = max(batches)
    markov = draft.batch_table(draft.closed(draft.GQA_VP_MARKOV[tp], top))
    context = draft.closed(draft.GQA_FAST_CONTEXT[tp], top * (k + 1))
    sites = draft.closed(draft.GQA_FAST_AR[tp], top * k)
    assert tp not in draft.GQA_FUSED_MARKOV
    for b in batches:
        assert markov.get(b), b
        assert draft.covered(context, b * (k + 1), k), b
        assert draft.covered(sites, b * k, k), b
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.cutedsl import markov

    rank512 = (163840, 512)
    limits = (212, 232448, 233472)  # VR200
    assert markov.supports(rank512, rank512, 16, limits)
    assert not markov.supports(rank512, rank512, 4, limits)


def test_gqa_shapes():
    assert draft.gqa_shapes(16) == {
        "qkv": (512, 7168),
        "o_proj": (7168, 384),
        "gate_up": (1792, 7168),
        "down": (7168, 896),
        "ctx_shard": (448, 35840),
        "ctx_kv": (640, 7168),
    }
    assert draft.gqa_shapes(4) == {
        "qkv": (2048, 7168),
        "o_proj": (7168, 1536),
        "gate_up": (7168, 7168),
        "down": (7168, 3584),
        "ctx_shard": (1792, 35840),
        "ctx_kv": (2560, 7168),
    }


def _tactics(tp):
    tables = [draft.GQA_PROJECTIONS.get(tp, {})]
    tables += [t for _, t in draft.GQA_PROJECTIONS_WIDE.get(tp, ())]
    tables.append(draft.GQA_RING_PROJECTIONS.get(tp, {}))
    return [(shape, t) for table in tables for shape, t in table.items()]


@pytest.mark.parametrize("tp", [4, 8, 16])
def test_gqa_tactics_valid(tp):
    """Every GQA split-K tactic is one of the drafter's shapes at its TP and splits
    its K in whole 128-column tiles (the kernel drops a remainder silently); the
    tensor-memory tactics only for K 7168."""
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.splitk import (
        CTA_K,
    )

    shapes = set(draft.gqa_shapes(tp).values())
    for shape, tactic in _tactics(tp):
        assert shape in shapes, (tp, shape)
        if len(tactic) == 4:
            assert shape[1] % (CTA_K * tactic[2]) == 0, (shape, tactic)
        else:
            assert shape[1] == 7168, (shape, tactic)


def test_gqa_projection_tactic_bins():
    """The <= 8-row table, then the wide bins by row count, cuBLAS above them."""
    shape = (1792, 7168)
    assert draft.gqa_projection_tactic(shape, 16, 7) == draft.PROJECTIONS[16][shape]
    assert draft.gqa_projection_tactic(shape, 16, 14) == (64, 16, 4, 8)
    assert draft.gqa_projection_tactic(shape, 16, 448) is None
    assert draft.gqa_projection_tactic((1, 1), 16, 7) is None


def test_closed_and_covered():
    """Open table ranges end at the deployment's largest count."""
    assert draft.closed("1-7:1,8-64:2,65-:3", 100) == "1-7:1,8-64:2,65-100:3"
    assert draft.closed("1-7:1,65-:3", 32) == "1-7:1"
    assert draft.covered("1-7:1,8-64:2", 14, 7) == 2
    assert draft.covered("1-7:1", 14, 7) is None


def test_output_rows_of_a_column_parallel_projection():
    """The context step's divisibility check reads the full output rows of the
    specialized drafters' gathered (column-parallel) projections."""
    sharded = SimpleNamespace(output_size=7168, weight=torch.empty(448, 1))
    replicated = SimpleNamespace(weight=torch.empty(7168, 1))
    assert draft.output_rows(sharded) == 7168
    assert draft.output_rows(replicated) == 7168


def _spec_config(architectures, strict, method="dspark"):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            method=method,
            draft_model_config=SimpleNamespace(architectures=architectures),
        ),
        additional_config={runtime.STRICT_COVERAGE_KEY: strict},
    )


@pytest.mark.parametrize(
    "architectures, strict, refused",
    [
        (["Qwen3DSparkModel"], True, False),
        (["K3DSparkModel"], True, False),
        (["LlamaForCausalLM"], True, True),
        (["LlamaForCausalLM"], False, False),
    ],
)
def test_drafter_unsupported(architectures, strict, refused):
    """Under strict coverage a DSpark draft must be one the specialized decode
    builds a drafter for (`drafter.model.register`)."""
    reason = runtime.drafter_unsupported(_spec_config(architectures, strict))
    assert (reason is not None) == refused
    assert runtime.drafter_unsupported(_spec_config(["X"], True, "mtp")) is None


def _speculator(bypass=None, sampled=True, steps=3):
    cache = SimpleNamespace(
        values=torch.zeros(4, steps, 8),
        row_mapping=object() if bypass == "row_mapping" else None,
    )
    return SimpleNamespace(
        _draft_topk=None,
        use_confidence_head=bypass == "use_confidence_head",
        acceptance_estimator=object() if bypass == "acceptance_estimator" else None,
        draft_watermarker=None,
        sample_from_anchor=bypass != "anchor",
        num_query_per_req=steps,
        num_speculative_steps=steps,
        use_fp64_gumbel=bypass == "fp64",
        _d2t_scatter_index=object() if bypass == "d2t" else None,
        draft_logits=cache if sampled else None,
        input_buffers=SimpleNamespace(input_ids=torch.arange(64, dtype=torch.int32)),
        draft_tokens=torch.zeros((8, steps), dtype=torch.int64),
        temperature=torch.ones(8),
        seeds=torch.zeros(8, dtype=torch.int64),
        sample_idx_mapping=torch.zeros(64, dtype=torch.int64),
        sample_pos=torch.zeros(64, dtype=torch.int64),
    )


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "bypass",
    [
        "acceptance_estimator",
        "use_confidence_head",
        "row_mapping",
        "d2t",
        "fp64",
        "anchor",
    ],
)
def test_fast_markov_bypass(strict, bypass):
    """A speculator state the fused Markov drafting does not implement keeps the
    other paths (nothing launched), or refuses under strict coverage."""
    fast = SimpleNamespace(
        strict=strict,
        greedy_markov=lambda *a: pytest.fail("fused path must not run"),
    )
    model = SimpleNamespace(_fast_path=fast)
    spec = _speculator(bypass)
    if strict:
        with pytest.raises(RuntimeError, match="requires fused Markov"):
            drafter_model.fast_markov(model, spec, 2, torch.zeros(6, 4))
    else:
        assert drafter_model.fast_markov(model, spec, 2, torch.zeros(6, 4)) is False


@pytest.mark.parametrize("sampled", [False, True])
def test_fast_markov_arguments(sampled):
    """Anchor-as-first drafting: the anchors are each request's first query token,
    the hidden rows the first requests x steps rows; probabilistic drafting hands
    the stock loop's sampling state and the draft-logits cache."""
    calls = []
    fast = SimpleNamespace(
        strict=False, greedy_markov=lambda *a: calls.append(a) or True
    )
    model = SimpleNamespace(_fast_path=fast)
    spec = _speculator(sampled=sampled)
    hidden = torch.arange(10.0).view(10, 1)
    assert drafter_model.fast_markov(model, spec, 2, hidden)
    (args,) = calls
    assert args[0] is model
    assert torch.equal(args[1], hidden[:6])
    assert args[2].tolist() == [0, 3]
    assert args[3].shape == (2, 3)
    if sampled:
        temperature, seeds, slots, positions, cache = args[4]
        assert slots.shape == positions.shape == (6,)
        assert cache is spec.draft_logits.values
    else:
        assert len(args) == 4
    assert drafter_model.fast_markov(SimpleNamespace(), spec, 2, hidden) is False


def test_shards_draft_logits():
    """Only probabilistic drafting on the fast path's prepared batches leaves rows
    by vocabulary columns."""
    none = SimpleNamespace(_fast_path=None)
    assert not drafter_model.shards_draft_logits(none)
    fast = SimpleNamespace(sampled=True, batches=frozenset({1}))
    assert drafter_model.shards_draft_logits(SimpleNamespace(_fast_path=fast))
    fast = SimpleNamespace(sampled=False, batches=frozenset({1}))
    assert not drafter_model.shards_draft_logits(SimpleNamespace(_fast_path=fast))


def test_aux_rows_reads_adjacent_blocks_in_place():
    """Aux states that are adjacent column blocks of one buffer are read as one
    strided view; others are concatenated."""
    packed = torch.arange(6 * 12.0).view(6, 12)
    aux = [packed[:, i * 4 : (i + 1) * 4] for i in range(3)]
    rows = drafter_model.aux_rows(aux, 1, 4)
    assert rows.data_ptr() == packed[1].data_ptr()
    assert torch.equal(rows, packed[1:4])
    loose = [a.clone() for a in aux]
    assert torch.equal(drafter_model.aux_rows(loose, 1, 4), packed[1:4])


@pytest.mark.parametrize("tp", [1, 2])
def test_sharded_combine_every_row(monkeypatch, tp):
    """At TP1, or with a column-parallel projection (whose forward all-gathers the
    columns: every rank must run it on the same rows), every rank combines every
    row, at any row count."""
    import vllm.distributed as distributed

    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(
        distributed,
        "tensor_model_parallel_all_gather",
        lambda *a, **k: pytest.fail("no row gather"),
    )
    column = SimpleNamespace(output_size=8, weight=torch.empty(8 // tp, 4))
    rows = 2 * drafter_model.CONTEXT_ROW_SHARD_MIN_ROWS * tp
    aux = [torch.randn(rows + 4, 4) for _ in range(2)]
    out = torch.empty(rows, 8)
    drafter_model.sharded_combine(aux, 2, rows + 2, out, lambda r: r * 2, column)
    assert torch.equal(out, torch.cat(aux, dim=-1)[2 : rows + 2] * 2)


def test_sharded_combine_replicated_rows(monkeypatch):
    """With a replicated projection from the row threshold each rank combines its
    contiguous 1/tp of the rows (the last one padded) and the group gathers them."""
    import vllm.distributed as distributed

    tp, rank = 2, 1
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_world_size", lambda: tp)
    monkeypatch.setattr(distributed, "get_tensor_model_parallel_rank", lambda: rank)
    rows = tp * drafter_model.CONTEXT_ROW_SHARD_MIN_ROWS + 3
    aux = [torch.randn(rows, 4) for _ in range(2)]
    full = torch.cat(aux, dim=-1) * 2
    chunk = -(-rows // tp)
    seen = []

    def gather(local, dim=0):
        seen.append(local.shape[0])
        # Every rank's shard: rank 0's from the full rows, this rank's as combined.
        return torch.cat([full[:chunk], local], dim=dim)

    monkeypatch.setattr(distributed, "tensor_model_parallel_all_gather", gather)
    replicated = SimpleNamespace(weight=torch.empty(8, 4))
    out = torch.empty(rows, 8)
    drafter_model.sharded_combine(aux, 0, rows, out, lambda r: r * 2, replicated)
    assert seen == [chunk]
    assert torch.equal(out, full)


def test_specialized_drafters_opt_in():
    """Both specialized drafters let the speculator trim unread context rows and
    take `out` in their combine (in-place context rows)."""
    import inspect

    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.gqa import (
        SpecializedQwen3DSparkForCausalLM,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter.model import (
        SpecializedK3DSparkForCausalLM,
    )

    for cls in (SpecializedQwen3DSparkForCausalLM, SpecializedK3DSparkForCausalLM):
        assert cls.trims_unread_context_rows is True
        assert "out" in inspect.signature(cls.combine_hidden_states).parameters
        assert hasattr(cls, "combine_aux_rows")
        assert hasattr(cls, "gather_draft_logits")


def test_k3_target_is_a_verifier():
    """The K3 target opts in to `SpecDecodeVerifier` and returns None (the stock
    sampler) until the specialized decode builds its verification."""
    from vllm.models.kimi_k3.nvidia.model import (
        KimiK3ForConditionalGeneration,
        KimiLinearForCausalLM,
    )
    from vllm.v1.worker.gpu.spec_decode.verifier import get_spec_decode_verifier

    for cls in (KimiLinearForCausalLM, KimiK3ForConditionalGeneration):
        model = object.__new__(cls)
        assert get_spec_decode_verifier(model) is model
    stub = SimpleNamespace(verify_logits=None, sampled_verify=None)
    hidden = torch.zeros(4, 8)
    assert KimiLinearForCausalLM.verify_greedy(stub, hidden) is None
    assert KimiLinearForCausalLM.verify_sampled(stub, hidden, 3) is None


def _decode(aux_layers=(4, 8)):
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime.decode import (
        SpecializedDecode,
    )

    decode = object.__new__(SpecializedDecode)
    decode.aux_layers = aux_layers
    return decode


def test_decode_output_sinks(monkeypatch):
    """A captured step of b rows writes its hidden rows and aux column blocks into
    the bound sinks; eager steps and wider steps allocate their own."""
    decode = _decode()
    aux = torch.zeros(16, 2 * 7168, dtype=torch.bfloat16)
    assert not decode.bind_output_sinks(torch.zeros(16, 7168), aux)  # dtype
    assert not decode.bind_output_sinks(
        torch.zeros(16, 7168, dtype=torch.bfloat16), aux[:, :7168]
    )
    hidden = torch.zeros(16, 7168, dtype=torch.bfloat16)
    assert decode.bind_output_sinks(hidden, aux)
    assert decode.sink_buffers(4) is None  # not capturing
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    out, streams = decode.sink_buffers(4)
    assert out.data_ptr() == hidden.data_ptr() and out.shape == (4, 7168)
    assert [s.data_ptr() for s in streams] == [
        aux.data_ptr(),
        aux.data_ptr() + 7168 * aux.element_size(),
    ]
    assert decode.sink_buffers(17) is None


def test_model_state_graph_output_sinks():
    """The K3 model state takes the drafter's staged rows only with the specialized
    decode, and reports the hidden and per-stream column blocks once bound."""
    from vllm.models.kimi_k3.nvidia.model_state import KimiK3ModelState

    state = object.__new__(KimiK3ModelState)
    state.language_model = SimpleNamespace(specialized_decode=None)
    state._aux_sink = None
    aux = torch.zeros(8, 2 * 7168, dtype=torch.bfloat16)
    assert not state.set_graph_output_sinks({"aux_hidden_states": aux})
    assert state.graph_output_buffers() == {}
    decode = _decode()
    state.language_model = SimpleNamespace(specialized_decode=decode)
    assert not state.set_graph_output_sinks({"aux_hidden_states": aux[:, :7168]})
    assert state.set_graph_output_sinks({"aux_hidden_states": aux})
    buffers = state.graph_output_buffers()
    assert set(buffers) == {
        "hidden_states",
        "aux_hidden_states.0",
        "aux_hidden_states.1",
    }
    assert buffers["hidden_states"].shape == (8, 7168)
    assert buffers["aux_hidden_states.1"].data_ptr() == (
        aux.data_ptr() + 7168 * aux.element_size()
    )
