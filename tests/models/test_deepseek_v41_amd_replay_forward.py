# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What the AMD replay forward does with a prefill longer than the window.

The cut in this fixture is layer 1, so replay starts at layer 1. That is the
same boundary as production layer 20, on a 4-layer stand-in. The final
`mhc_post` and the aux capture at that cut both run on the window rows.

With --monokernel on gfx942 the window rows run as parts, each a decode-only
step: the second half covers the forward by parts, how
`DeepseekV41RocmModelState` splits a replay batch and builds each part, the
graph that runs a part of one request's rows, and the deployments and batches
it leaves whole.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import torch.nn as nn

from vllm.compilation.cuda_graph import CUDAGraphWrapper
from vllm.config import CUDAGraphMode
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    override_forward_context,
)
from vllm.models.deepseek_v41.amd.model_state import (
    DeepseekV41RocmModelState,
    split_replay_rows,
)
from vllm.models.deepseek_v41.decoder_replay_layers import (
    DecoderReplayLayers,
    ReplayBatch,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

WINDOW = 128
FULL = 300
# Trailing window of a 300-token prefill.
ROWS = list(range(FULL - WINDOW, FULL))
HC, HIDDEN = 4, 8
DEVICE = torch.device("cuda")
# gfx942 writes the V4 record (584 B). Family-100 writes the V4.1 record (528 B).
# The SWA layer uses block size 32, which is the size the KV-only insert checks.
_BLOCK = 32
_HEAD_DIM = 512


class _RocmKvInsert:
    """SWA cache from `forward_kv`, checked against the KV-only insert."""

    def __init__(self, num_tokens: int):
        from vllm.models.deepseek_v41.attention import _use_v41_mxfp8_kv_record

        if not hasattr(torch.ops._C, "fused_deepseek_v4_kv_rope_insert"):
            pytest.skip("fused DeepseekV4 KV insert op is not built")

        self.num_tokens = num_tokens
        self.kv_mxfp8 = _use_v41_mxfp8_kv_record()
        bytes_per = 528 if self.kv_mxfp8 else 584
        num_blocks = (num_tokens + _BLOCK - 1) // _BLOCK + 1
        cache = torch.full(
            (num_blocks, _BLOCK, bytes_per),
            0xA5,
            dtype=torch.uint8,
            device=DEVICE,
        )
        self.poison = cache.clone()
        self.kv = torch.randn(
            num_tokens, _HEAD_DIM, dtype=torch.bfloat16, device=DEVICE
        )
        prefix = "replay.swa"
        slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=DEVICE)
        self.metadata = {
            prefix: SimpleNamespace(
                slot_mapping=slot_mapping, block_size=_BLOCK, pcp_partitioned=False
            )
        }
        self.context = ForwardContext({}, self.metadata, {})
        inv_freq = 1.0 / (
            10000 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=DEVICE) / 64)
        )
        freqs = torch.outer(
            torch.arange(num_tokens + 8, dtype=torch.float32, device=DEVICE), inv_freq
        )
        self.attn = SimpleNamespace(
            use_pcp=False,
            kv_mxfp8=self.kv_mxfp8,
            compressor=None,
            indexer=None,
            rotary_emb=SimpleNamespace(
                cos_sin_cache=torch.cat((freqs.cos(), freqs.sin()), dim=-1)
            ),
            swa_cache_layer=SimpleNamespace(
                prefix=prefix, kv_cache=cache, block_size=_BLOCK
            ),
            _run_parallel_input_projections=lambda hidden: (hidden, None, None),
            _split_qkv_and_norm=lambda qr_kv: (None, None, self.kv[: qr_kv.shape[0]]),
        )
        self.last_rows: int | None = None
        self.last_positions: torch.Tensor | None = None

    def write(
        self,
        x,
        positions,
        input_ids,
        pre_mix,
        post_mix,
        res_mix,
        residual,
    ):
        from vllm.models.deepseek_v41.amd.rocm import (
            DeepseekV41ROCMAiterMLAAttention,
        )
        from vllm.models.deepseek_v41.attention import DeepseekV4Attention

        assert (
            DeepseekV41ROCMAiterMLAAttention.forward_kv
            is DeepseekV4Attention.forward_kv
        )
        self.last_rows = x.shape[0]
        self.last_positions = positions
        DeepseekV41ROCMAiterMLAAttention.forward_kv(self.attn, positions, x)

    def assert_matches_forward(self):
        assert self.last_rows == self.num_tokens
        assert self.last_positions is not None
        written = self.attn.swa_cache_layer.kv_cache
        assert not torch.equal(written, self.poison)
        ref = self.poison.clone()
        meta = self.metadata[self.attn.swa_cache_layer.prefix]
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            self.kv,
            ref,
            meta.slot_mapping,
            self.last_positions,
            self.attn.rotary_emb.cos_sin_cache,
            _BLOCK,
            None,
            self.kv_mxfp8,
        )
        assert torch.equal(written, ref)
        assert torch.equal(written[-1], self.poison[-1])


class _Layer(nn.Module):
    def __init__(
        self,
        idx: int,
        compressed: str | None = None,
        indexer: str | None = None,
    ):
        super().__init__()
        self.idx = idx
        self.seen: list[torch.Tensor] = []
        self.attn = SimpleNamespace(
            swa_cache_layer=SimpleNamespace(prefix=f"layers.{idx}.swa"),
            compressed_cache_prefix=compressed,
            indexer=(
                None
                if indexer is None
                else SimpleNamespace(k_cache=SimpleNamespace(prefix=indexer))
            ),
            compress_ratio=1,
        )

    def forward(
        self,
        hidden_states,
        positions,
        input_ids,
        pre_mix,
        post_mix,
        res_mix,
        residual,
        engram_hashes,
        engram_mask,
    ):
        self.seen.append(hidden_states[:, 0, 0].detach().clone())
        if residual is None:
            residual = hidden_states
        if pre_mix is None:
            pre_mix = hidden_states[:, :, 0]
        if post_mix is None:
            post_mix = pre_mix
        if res_mix is None:
            res_mix = pre_mix
        return hidden_states, residual, post_mix, res_mix, pre_mix


def _model(monkeypatch):
    import vllm.models.deepseek_v41.amd.model as amd

    monkeypatch.setattr(
        amd,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=False),
    )
    monkeypatch.setattr(amd.EngramLayout, "from_config", lambda config: None)
    monkeypatch.setattr(amd, "MHCPostOp", lambda: SimpleNamespace())

    # Layer 0 sits before the cut, so its keys are not collected. Layer 2
    # shares layer 1's compressed cache. Layer 3 has neither.
    layers = [
        _Layer(0, "layers.0.compressed", "layers.0.indexer"),
        _Layer(1, "layers.1.compressed", "layers.1.indexer"),
        _Layer(2, "layers.1.compressed", "layers.2.indexer"),
        _Layer(3),
    ]
    # Layer 1 is the KV source, so the replay callback is this layer's write.
    insert = _RocmKvInsert(FULL)
    layers[1].write_kv = insert.write
    monkeypatch.setattr(amd, "make_layers", lambda n, factory, prefix: (0, n, layers))

    config = SimpleNamespace(
        vocab_size=32,
        hc_eps=1e-6,
        hc_mult=HC,
        hidden_size=HIDDEN,
        rms_norm_eps=1e-6,
        index_topk=4,
        kv_source_layer_ids=[1],
        num_hidden_layers=4,
        sliding_window=WINDOW,
        engram_layer_ids=(),
        candidate_source_layer_id=-1,
        candidate_topk_blocks=0,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=config, dtype=torch.bfloat16),
        quant_config=None,
        kernel_config=SimpleNamespace(moe_backend="auto"),
        cache_config=SimpleNamespace(swa_bounded_replay=True),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            use_ubatching=False,
            enable_expert_parallel=False,
        ),
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=FULL),
    )
    model = amd.DeepseekV4Model(vllm_config=vllm_config)
    # Production requests aux at the first replay layer. Here that id is the cut.
    model.aux_hidden_state_layers = (model.decoder_replay_start,)
    model.topk_indices_buffer = model.topk_indices_buffer.to(DEVICE)

    calls: list[torch.Tensor] = []

    def mhc_post(hidden, residual, post_mix, res_mix):
        calls.append(hidden[:, 0, 0].detach().clone())
        return hidden

    model.mhc_post = mhc_post
    saved_aux: list[list[torch.Tensor]] = []
    run_layers = model._run_layers

    def wrapped(*args, **kwargs):
        result = run_layers(*args, **kwargs)
        # Snapshot: forward() extends the early list with the scattered aux.
        saved_aux.append(list(result[5]))
        return result

    monkeypatch.setattr(model, "_run_layers", wrapped)
    scattered: list[tuple[torch.Tensor, ...]] = []
    replay = model.decoder_replay_layers
    assert replay is not None
    run = replay._run

    def wrapped_run(*args, **kwargs):
        result = run(*args, **kwargs)
        scattered.append(result)
        return result

    monkeypatch.setattr(replay, "_run", wrapped_run)
    return model, layers, calls, saved_aux, scattered, insert


def _context(**kwargs) -> ForwardContext:
    return ForwardContext(
        no_compile_layers={}, attn_metadata={}, slot_mapping={}, **kwargs
    )


def _forward(model, insert: _RocmKvInsert, parts=None):
    token_ids = torch.arange(FULL, device=DEVICE, dtype=torch.float32)
    hidden = token_ids[:, None, None].expand(FULL, HC, HIDDEN).contiguous()
    pre_mix = torch.ones(FULL, HC, device=DEVICE)
    rows = torch.tensor(ROWS, device=DEVICE)
    model.decoder_replay_layers.replay_batch = ReplayBatch(
        rows, _context(), parts=parts
    )
    positions = torch.arange(FULL, device=DEVICE)
    with override_forward_context(insert.context):
        out = model(
            input_ids=positions.to(torch.int32),
            positions=positions,
            intermediate_tensors=IntermediateTensors(
                {"hidden_states": hidden, "pre_mix": pre_mix}
            ),
        )
    return out


def test_amd_replay_forward_trims_to_the_window(monkeypatch):
    model, layers, calls, saved_aux, scattered, insert = _model(monkeypatch)
    replay_layers = model.decoder_replay_layers
    assert model.decoder_replay_start == 1
    assert replay_layers.first_swa_prefix == "layers.1.swa"
    assert replay_layers.metadata_prefixes == {
        "layers.1.swa",
        "layers.1.compressed",
        "layers.1.indexer",
        "layers.2.swa",
        "layers.2.indexer",
        "layers.3.swa",
    }
    assert replay_layers.replay_batch is None
    out = _forward(model, insert)
    insert.assert_matches_forward()
    replay = model.decoder_replay_layers.replay_batch
    assert replay is not None and replay.rows.tolist() == ROWS

    early = [layer.seen[0] for layer in layers[: model.decoder_replay_start]]
    late = [layer.seen[0] for layer in layers[model.decoder_replay_start :]]
    full_ids = torch.arange(FULL, device=DEVICE, dtype=torch.float32)
    window_ids = full_ids[ROWS]
    assert [t.tolist() for t in early] == [full_ids.tolist()]
    assert [t.tolist() for t in late] == [
        window_ids.tolist(),
        window_ids.tolist(),
        window_ids.tolist(),
    ]

    # Scatter writes the replay rows back and leaves the trimmed rows at zero.
    hidden = out["hidden_states"][:, 0, 0]
    assert torch.equal(hidden[ROWS], window_ids)
    assert hidden[: FULL - WINDOW].eq(0).all()

    # calls[0] is the cut-aux capture. calls[1] is the final mhc_post.
    # Both run inside the replay batch, before the scatter back to FULL.
    assert len(calls) == 2
    assert [t.shape[0] for t in calls] == [WINDOW, WINDOW]
    assert torch.equal(calls[0], window_ids)
    assert torch.equal(calls[1], window_ids)

    # The early loop skips this id. The replay loop does not see it either.
    assert saved_aux[0] == []
    assert saved_aux[1] == []
    _hidden, _pre_mix, aux = scattered[0]
    assert aux.shape[0] == FULL
    assert torch.equal(aux[ROWS, 0], window_ids)
    assert aux[: FULL - WINDOW].eq(0).all()


# -- with --monokernel on gfx942 a prefill's replay batch runs by parts ------

# a part's rows on gfx942 (the one-launch SWA decode metadata's), a decode's
PART, DECODE = 32, 6


def test_amd_replay_forward_runs_the_parts_in_order(monkeypatch):
    """Each part goes through every replay layer before the next one, under its
    own forward context, and the batch's outputs are those of the whole run."""
    model, layers, calls, _, scattered, insert = _model(monkeypatch)
    # the window's 128 rows, the last part over rows the one before it ran
    spans = [(0, 48), (48, 96), (80, 128)]
    contexts = [_context(additional_kwargs={"part": i}) for i in range(len(spans))]
    seen: list[int] = []
    mhc_post = model.mhc_post

    def recording_mhc_post(*args):
        seen.append(get_forward_context().additional_kwargs["part"])
        return mhc_post(*args)

    model.mhc_post = recording_mhc_post
    out = _forward(
        model,
        insert,
        lambda: ((lo, hi, c, None) for (lo, hi), c in zip(spans, contexts)),
    )
    insert.assert_matches_forward()

    window_ids = torch.arange(FULL, device=DEVICE, dtype=torch.float32)[ROWS]
    part_ids = [window_ids[lo:hi].tolist() for lo, hi in spans]
    for layer in layers[model.decoder_replay_start :]:
        assert [t.tolist() for t in layer.seen] == part_ids
    # The cut-aux capture and the final mhc_post of a part, then the next part's.
    assert [t.tolist() for t in calls] == [ids for ids in part_ids for _ in range(2)]
    assert seen == [0, 0, 1, 1, 2, 2]

    hidden = out["hidden_states"][:, 0, 0]
    assert torch.equal(hidden[ROWS], window_ids)
    assert hidden[: FULL - WINDOW].eq(0).all()
    _hidden, _pre_mix, aux = scattered[0]
    assert torch.equal(aux[ROWS, 0], window_ids)


@pytest.mark.parametrize(
    ("kept", "parts"),
    [
        ([128], [(0, 32), (32, 64), (64, 96), (96, 128)]),
        # the decodes before it go whole into the first part; the last part
        # starts earlier, over rows already run
        ([6, 128], [(0, 26), (26, 58), (58, 90), (90, 122), (96, 128)]),
        ([6, 3, 40], [(0, 23), (8, 40)]),
        ([32], [(0, 32)]),
        # fewer rows than a part or more than the window (a request that keeps
        # all its rows), two requests to split, decodes that fill a part, a
        # request without rows: the batch runs whole
        ([31], None),
        ([300], None),
        ([128, 128], None),
        ([6, 6, 6, 6, 6, 6, 128], None),
        ([0, 128], None),
        ([6, 6], None),
    ],
)
def test_split_replay_rows(kept, parts):
    assert split_replay_rows(np.array(kept), PART, DECODE, WINDOW) == parts
    if parts is None:
        return
    whole, covered = sum(kept[:-1]), set()
    for i, (lo, hi) in enumerate(parts):
        # a part's rows follow rows that already ran, and fill the part
        assert set(range(lo)) <= covered
        assert hi - lo == PART - (whole if i == 0 else 0)
        covered |= set(range(lo, hi))
    assert covered == set(range(kept[-1]))


@pytest.fixture
def cold_state(monkeypatch):
    """A DeepseekV41RocmModelState on gfx942 with --monokernel, its replay
    layers (1 and 2 of 3) with mono decode layers, before its start-up run; the
    attention builds are recorded, not run, as are the inputs the replay layers
    are called with. The layers give each of their inputs plus one, so a graph
    of them is seen to read the part it replays on."""
    from vllm.models.deepseek_v41.amd import model_state as amd_model_state
    from vllm.models.deepseek_v41.amd import ops

    cfg = MagicMock()
    cfg.model_config.enable_prompt_embeds = False
    cfg.model_config.uses_mrope = False
    cfg.model_config.is_multimodal_model = False
    cfg.model_config.supports_multimodal_inputs = False
    cfg.scheduler_config.max_num_seqs = 16
    cfg.scheduler_config.max_num_batched_tokens = 1024
    cfg.scheduler_config.max_num_scheduled_tokens = None
    cfg.scheduler_config.long_prefill_token_threshold = 0
    cfg.speculative_config = None
    cfg.parallel_config.data_parallel_size = 1
    cfg.parallel_config.enable_expert_parallel = False
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.aux_output_config.enable_return_routed_experts = False
    cfg.compilation_config.fast_moe_cold_start = False
    cfg.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    cfg.kernel_config.enable_jit_warmup = True
    cfg.model_config.hf_config.hc_mult = 4
    cfg.model_config.hf_config.hidden_size = 8
    cfg.model_config.dtype = torch.bfloat16
    cfg.use_cumem_cudagraph_pool = False
    runs: list = []

    def run_layers(*inputs):
        runs.append(inputs)
        return tuple(t + 1 for t in inputs)

    replay_layers = DecoderReplayLayers(
        WINDOW, run_layers, MagicMock(), set(), "swa_first"
    )
    mono = SimpleNamespace(ffn_only=False)
    model = SimpleNamespace(
        token_lookback_depth=0,
        decoder_replay_layers=replay_layers,
        model=SimpleNamespace(
            layers=[SimpleNamespace(mono=m) for m in (None, mono, mono)],
            decoder_replay_start=1,
            end_layer=3,
        ),
    )
    # two builders whose decodes differ in rows, like the SWA and the indexer's
    builders = [SimpleNamespace(decode_threshold=DECODE + i) for i in range(2)]
    builds: list = []

    def prepare_attn(self, input_batch, cg_mode, block_tables, slot_mappings, *a, **kw):
        replay_start = kw["model_specific_attn_metadata"].replay_start
        handed = (input_batch.positions, slot_mappings, replay_start, *block_tables)
        build = SimpleNamespace(
            batch=input_batch,
            block_tables=block_tables,
            slot_mappings=slot_mappings.clone(),
            replay_start=replay_start,
            handed=[t.data_ptr() for t in handed],
            thresholds=[b.decode_threshold for b in builders],
            # Triton specializes a kernel on its pointers' 16-byte alignment
            aligned=all(t.data_ptr() % 16 == 0 for t in handed),
            attn_metadata=object(),
        )
        builds.append(build)
        return {"swa": build.attn_metadata, "swa_first": build.attn_metadata}

    def init_groups(self, attn_groups, kv_cache_config):
        self._replay_attn_groups = ([], [])
        self._replay_split_builders = builders

    monkeypatch.setattr(ops, "enabled", lambda: True)
    # no TP group here, whose communicators the capture does not use: only the
    # stream of vllm's graph_capture, as a graph is not captured on the default
    monkeypatch.setattr(
        amd_model_state,
        "graph_capture",
        lambda device, stream: torch.cuda.stream(torch.cuda.Stream(device)),
    )
    monkeypatch.setattr(DefaultModelState, "prepare_attn", prepare_attn)
    monkeypatch.setattr(
        DeepseekV41RocmModelState, "_init_replay_attn_groups", init_groups
    )
    state = DeepseekV41RocmModelState(cfg, model, None, DEVICE)
    return SimpleNamespace(
        state=state, model=model.model, builds=builds, builders=builders, runs=runs
    )


def _start_up(cold_state, warmup_step: bool = True) -> None:
    """A warmup step, then what follows the capture of the graphs: with the JIT
    warmup, the replay batch of a dummy prefill on padded slots."""
    if warmup_step:
        _prepare_parts(cold_state.state, [6], [500], [False])
    tables = (torch.arange(16, device=DEVICE).reshape(4, 4),) * 2
    dummy_tables = SimpleNamespace(
        get_dummy_block_tables=lambda n: tuple(t[:n] for t in tables),
        get_dummy_slot_mappings=lambda n: torch.full((2, n), -1, device=DEVICE),
    )
    cold_state.state.capture_inner_cudagraphs(
        InputBuffers(16, 1024, DEVICE),
        dummy_tables,
        [],
        _replay_batch_helpers().GROUPS,
    )


@pytest.fixture
def parts_state(cold_state):
    """`cold_state` after its start-up run."""
    _start_up(cold_state)
    cold_state.builds.clear()
    cold_state.runs.clear()
    return cold_state


def _replay_batch_helpers():
    """The replay batch tests' helpers; their module builds CUDA tensors as it
    is imported, so it is imported by the tests that run."""
    from tests.models import test_deepseek_v41_replay_batch as helpers

    return helpers


def _prepare_parts(state, query_lens, seq_lens, prefilling, cg_mode=CUDAGraphMode.NONE):
    """Runs prepare_attn; returns the batch, its inputs and the replay batch."""
    helpers = _replay_batch_helpers()
    batch = helpers._input_batch(query_lens, seq_lens, prefilling)
    slots = helpers._slot_mappings(batch.num_tokens)
    tables = (torch.arange(16, device=DEVICE).reshape(4, 4),) * 2
    state.prepare_attn(batch, cg_mode, tables, slots, [], helpers.GROUPS)
    return batch, slots, tables, state.decoder_replay_layers.replay_batch


def test_parts_are_decode_steps_over_the_window(parts_state):
    """A decode (6 rows) and a prefill of 300 rows: the prefill's last 128 rows
    run as five parts of 32 rows, the decode's rows in the first. The parts of
    the prefill's rows alone run in the graph, which reads what a part's
    metadata is built from at the same addresses for every part."""
    state, builds, builders = (
        parts_state.state,
        parts_state.builds,
        parts_state.builders,
    )
    state._replay_start_np[1] = 100  # the prefill's encoder-side replay start
    batch, slots, tables, replay = _prepare_parts(
        state, [6, 300], [500, 400], [False, True]
    )
    # the parts bring the attention metadata: none is built for the whole batch
    step_builds = len(builds)
    assert replay.forward_context.attn_metadata == {}

    # each part's rows of the replay batch
    spans = [(0, 32), (32, 64), (64, 96), (96, 128), (102, 134)]
    graph, handed = state._replay_part_graph, set()
    for p, (lo, hi, context, run) in enumerate(replay.parts()):
        assert (lo, hi) == spans[p]
        rows = replay.rows[lo:hi]
        build, first = builds[-2:]
        sub = build.batch
        assert first.batch is sub
        assert build.aligned and first.aligned
        if p == 0:
            assert run is None
            assert context.cudagraph_runtime_mode == CUDAGraphMode.NONE
        else:
            assert run == graph.run
            assert context.cudagraph_runtime_mode == CUDAGraphMode.FULL
            assert context.batch_descriptor.num_tokens == PART
            starts = sub.query_start_loc.data_ptr()
            handed.add((*build.handed, *first.handed, sub.seq_lens.data_ptr(), starts))
        assert sub.num_tokens == sub.num_tokens_after_padding == PART
        # the rows count as decodes while the part's metadata is built
        assert build.thresholds == first.thresholds == [PART, PART]
        assert [b.decode_threshold for b in builders] == [DECODE, DECODE + 1]
        # the prefill's rows are the last of a sequence that ends with them
        end = 400 - (6 + WINDOW - hi)
        reqs = slice(0, 2) if p == 0 else slice(1, 2)
        assert sub.num_reqs == reqs.stop - reqs.start
        assert sub.query_start_loc.tolist() == ([0, 6, PART] if p == 0 else [0, PART])
        assert sub.query_start_loc_np.tolist() == sub.query_start_loc.tolist()
        assert sub.seq_lens.tolist() == [500, end][reqs]
        assert sub.seq_lens_cpu_upper_bound.tolist() == sub.seq_lens.tolist()
        assert sub.is_prefilling_np.tolist() == [False, True][reqs]
        # the replay layers' window starts, and the first one's (the step's)
        assert build.replay_start.tolist() == [0, 400 - WINDOW][reqs]
        assert first.replay_start.tolist() == [0, 100][reqs]
        assert torch.equal(build.block_tables[0], tables[0][reqs])
        assert torch.equal(sub.positions, batch.positions[rows])
        assert sub.positions[-1].item() == end - 1
        assert torch.equal(build.slot_mappings, slots[:, rows])
        assert torch.equal(context.slot_mapping["mla"], slots[1, rows])
        assert context.attn_metadata == {
            "swa": build.attn_metadata,
            "swa_first": first.attn_metadata,
        }
    assert len(builds) == step_builds + 2 * len(spans)
    assert len(handed) == 1


def _rows(num_rows, base=0):
    """The seven layer inputs, each telling the rows apart: hidden states,
    positions, input ids, the three mixes and the residual."""
    n = torch.arange(base, base + num_rows, device=DEVICE)
    f32 = n.to(torch.float32)
    return [
        n.to(torch.bfloat16)[:, None].expand(num_rows, 8).contiguous(),
        n + 1000,
        (n + 2000).to(torch.int32),
        f32[:, None].expand(num_rows, HC).contiguous(),
        f32[:, None, None].expand(num_rows, HC, 1).contiguous(),
        f32[:, None, None].expand(num_rows, HC, HC).contiguous(),
        n.to(torch.bfloat16)[:, None, None].expand(num_rows, HC, 8).contiguous(),
    ]


def _assert_layers_ran(outputs, inputs):
    """Every row of every input went through the stand-in layers."""
    assert len(outputs) == len(inputs)
    for out, t in zip(outputs, inputs):
        assert torch.equal(out, t + 1)


def test_parts_hand_over_aligned_tensors(parts_state):
    """A decode of one row before the prefill: the first part holds both
    requests and runs eagerly, and the last part starts at an odd row of the
    replay batch, off a 16-byte boundary in its tensors. What a part hands to
    the metadata builds and to the layers is aligned, as the tensors of a
    decode step are, so no kernel compiles a second variant."""
    state, builds, runs = parts_state.state, parts_state.builds, parts_state.runs
    *_, replay = _prepare_parts(state, [1, 300], [500, 400], [False, True])
    before = len(builds)
    rows = replay.rows.numel()
    assert rows == 1 + WINDOW
    inputs = _rows(rows)
    layers = state.decoder_replay_layers
    outputs = layers.run_parts(replay.parts(), inputs)
    spans = [(0, 32), (32, 64), (64, 96), (96, 128), (97, 129)]
    assert len(builds) == before + 2 * len(spans)
    assert all(build.aligned for build in builds[before:])
    # the layers ran on every part's rows; in Python on the first part's only
    _assert_layers_ran(outputs, inputs)
    (first,) = runs
    assert all(t.data_ptr() % 16 == 0 for t in first)
    for got, t in zip(first, inputs):
        assert torch.equal(got, t[:32])


def test_a_part_of_one_request_runs_in_the_graph(parts_state):
    """A prefill alone in its step: each of its four parts replays the graph
    that the start-up run captured, on that part's layer inputs. What a part's
    metadata is built from sits at the same addresses for every part and step.
    Once the graph is dropped, the parts run eagerly again."""
    state, builds, runs = parts_state.state, parts_state.builds, parts_state.runs
    layers, graph = state.decoder_replay_layers, state._replay_part_graph
    assert graph.captured
    addresses = set()
    for step, new in enumerate((300, 200)):
        *_, replay = _prepare_parts(state, [new], [400 + new], [True])
        before = len(builds)
        inputs = _rows(WINDOW, base=10 * step)
        _assert_layers_ran(layers.run_parts(replay.parts(), inputs), inputs)
        assert not runs  # no part ran the layers in Python
        assert len(builds) == before + 2 * 4
        # a part's two builds: the replay layers' and the first one's
        for build, first in zip(builds[before::2], builds[before + 1 :: 2]):
            assert build.aligned and first.aligned
            sub = build.batch
            starts, seq_lens = sub.query_start_loc.data_ptr(), sub.seq_lens.data_ptr()
            addresses.add((*build.handed, *first.handed, seq_lens, starts))
    assert len(addresses) == 1

    CUDAGraphWrapper.clear_all_graphs()
    assert not graph.captured
    *_, replay = _prepare_parts(state, [300], [700], [True])
    inputs = _rows(WINDOW)
    _assert_layers_ran(layers.run_parts(replay.parts(), inputs), inputs)
    assert len(runs) == 4


def test_fixed_verification_keeps_the_parts(cold_state):
    """DSpark with fixed verification, the deployment this path is for."""
    state = cold_state.state
    spec = SimpleNamespace(enable_adaptive_verification=False)
    state.vllm_config.speculative_config = spec
    _start_up(cold_state)
    *_, replay = _prepare_parts(state, [6, 300], [500, 400], [False, True])
    assert state._replay_part_rows == PART and replay.parts is not None


def _other_gpu(cold_state, monkeypatch):
    from vllm.models.deepseek_v41.amd import ops

    monkeypatch.setattr(ops, "enabled", lambda: False)


def _multimodal(cold_state, monkeypatch):
    cold_state.state.vllm_config.model_config.supports_multimodal_inputs = True


def _adaptive_verification(cold_state, monkeypatch):
    spec = SimpleNamespace(enable_adaptive_verification=True)
    cold_state.state.vllm_config.speculative_config = spec


def _layer_without_mono(cold_state, monkeypatch):
    cold_state.model.layers[2].mono = None


def _ffn_only_layer(cold_state, monkeypatch):
    cold_state.model.layers[1].mono = SimpleNamespace(ffn_only=True)


def _few_decode_rows(cold_state, monkeypatch):
    # 5 requests of 6 decode rows each: fewer than a part's 32 rows
    cold_state.state.max_num_reqs = 5


@pytest.mark.parametrize(
    "change",
    [
        _other_gpu,
        _multimodal,
        _adaptive_verification,
        _layer_without_mono,
        _ffn_only_layer,
        _few_decode_rows,
    ],
)
def test_deployments_that_keep_the_batch_whole(cold_state, monkeypatch, change):
    """Their start-up run compiles nothing and their prefills run whole."""
    change(cold_state, monkeypatch)
    state = cold_state.state
    _start_up(cold_state)
    assert state._replay_part_rows == 0 and not cold_state.runs
    *_, replay = _prepare_parts(state, [6, 300], [500, 400], [False, True])
    assert replay.parts is None and replay.forward_context.attn_metadata


def test_a_step_in_a_graph_keeps_the_batch_whole(parts_state):
    """The parts are for eager steps. A step in a PIECEWISE graph runs the
    whole batch in the graph, or breaks out to a replay batch that stays
    whole."""
    state = parts_state.state
    step = ([6, 300], [500, 400], [False, True], CUDAGraphMode.PIECEWISE)
    *_, replay = _prepare_parts(state, *step)
    assert state._replay_part_rows == PART and replay is None
    state.decoder_replay_layers.trim_threshold = 1  # the graph breaks out
    *_, replay = _prepare_parts(state, *step)
    assert replay.parts is None and replay.forward_context.attn_metadata


def test_two_requests_keeping_a_window_run_whole(parts_state):
    state = parts_state.state
    *_, replay = _prepare_parts(state, [300, 300], [300, 300], [True, True])
    assert state._replay_part_rows == PART and replay.parts is None


@pytest.mark.parametrize(
    ("jit_warmup", "dummy_parts"), [(True, True), (False, True), (True, False)]
)
def test_start_up_runs_the_parts_of_a_dummy_prefill(
    cold_state, jit_warmup, dummy_parts
):
    """After the graphs are captured, the JIT warmup runs the replay layers once
    on the parts of a dummy prefill's replay batch on padded slots, which
    compiles their kernels. Prefills take the parts from then on: never
    without the warmup, nor when the dummy's batch did not run by parts."""
    state, builds, runs = cold_state.state, cold_state.builds, cold_state.runs
    state.vllm_config.kernel_config.enable_jit_warmup = jit_warmup
    step = ([6, 300], [500, 400], [False, True])
    assert _prepare_parts(state, *step)[-1].parts is None  # not before it
    before = len(builds)
    thresholds = [b.decode_threshold for b in cold_state.builders]
    if not dummy_parts:
        # a decode holds the window's rows: the dummy's batch stays whole
        for b in cold_state.builders:
            b.decode_threshold = WINDOW
    _start_up(cold_state, warmup_step=False)  # a step has run above
    for b, threshold in zip(cold_state.builders, thresholds):
        b.decode_threshold = threshold
    if not (jit_warmup and dummy_parts):
        assert not runs and (jit_warmup or len(builds) == before)
        assert state._replay_part_graph is None
        assert _prepare_parts(state, *step)[-1].parts is None
        return
    # the window's 128 rows as four parts, each with its two metadata builds,
    # and the dummy's replay batch is not left behind; then the first part
    # again, built on the buffers of the graph of a part of one request's rows,
    # which it captures (a capture runs the layers in Python once)
    assert state.decoder_replay_layers.replay_batch is None
    assert len(runs) == 4 + 1 and len(builds) == before + 2 * (4 + 1)
    for hidden_states, positions, *_, residual in runs:
        assert hidden_states.shape == (PART, 8) and positions.shape == (PART,)
        assert residual.shape == (PART, 4, 8) and not residual.any()
    for build in builds[-10:]:
        assert build.batch.num_tokens == PART and (build.slot_mappings == -1).all()
    assert state._replay_part_graph.captured
    assert _prepare_parts(state, *step)[-1].parts is not None
