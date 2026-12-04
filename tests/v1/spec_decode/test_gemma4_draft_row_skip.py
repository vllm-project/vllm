# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Q-only Gemma 4 MTP drafting with prompt lookup in steps that mix decoding
requests with rows whose drafts nobody reads (a zero-output warm-up, a
one-token request, non-final prefill chunks), on a tiny random-weight target
and drafter, with `VLLM_GEMMA4_DRAFT_ROW_SKIP` switched on.

Each proposal with marked rows runs three times from the same state: with the
switch off, drafting every row; as served; and as served again with the marked
rows' target hidden states set to NaN. Decoding rows must get the same drafts,
lookup flags and verified-draft statistics from the first two, the served run
must launch no more kernels or copies than the first, the NaN run must match
the served run exactly, and marked rows must keep finite hidden states and
leave their lookup flags alone. The engine continues from the NaN run.
"""

import contextlib
import gc
import json
import time

import pytest
import torch

from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.engine.llm_engine import LLMEngine

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

VOCAB = 1024
ROPE = {
    "full_attention": {
        "partial_rotary_factor": 0.25,
        "rope_theta": 1000000.0,
        "rope_type": "proportional",
    },
    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
}
LAUNCH_API = {
    "cudaLaunchKernel",
    "cudaLaunchKernelExC",
    "cuLaunchKernel",
    "cuLaunchKernelEx",
    "cudaMemcpyAsync",
    "cudaMemsetAsync",
    "cudaGraphLaunch",
}
# Verified drafts, their accepted tokens, extended drafts and their extra
# accepted tokens; the lookup and match counters (4, 5) count drafted rows.
VERIFIED_STATS = slice(0, 4)


def _text_config(**overrides) -> dict:
    return {
        "model_type": "gemma4_text",
        "vocab_size": VOCAB,
        "vocab_size_per_layer_input": 0,
        "hidden_size_per_layer_input": 0,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_global_key_value_heads": 1,
        "global_head_dim": 128,
        "attention_k_eq_v": True,
        "sliding_window": 64,
        "max_position_embeddings": 4096,
        "final_logit_softcapping": 30.0,
        "rope_parameters": ROPE,
        "rms_norm_eps": 1e-6,
        "eos_token_id": 1,
        "bos_token_id": 2,
        "pad_token_id": 0,
        "tie_word_embeddings": True,
        "dtype": "bfloat16",
        **overrides,
    }


def write_models(root) -> tuple[str, str]:
    target = root / "target"
    draft = root / "draft"
    target.mkdir()
    draft.mkdir()
    target_config = _text_config(
        architectures=["Gemma4ForCausalLM"],
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=6,
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
    )
    draft_config = {
        "architectures": ["Gemma4AssistantForCausalLM"],
        "model_type": "gemma4_assistant",
        "backbone_hidden_size": 256,
        "use_ordered_embeddings": False,
        "tie_word_embeddings": True,
        "dtype": "bfloat16",
        "text_config": _text_config(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_kv_shared_layers=2,
            layer_types=["sliding_attention", "full_attention"],
        ),
    }
    (target / "config.json").write_text(json.dumps(target_config))
    (draft / "config.json").write_text(json.dumps(draft_config))
    return str(target), str(draft)


@torch.no_grad()
def randomize(worker) -> None:
    """Replace the dummy loader's near-zero weights so drafts differ by row."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    runner = worker.model_runner
    seen = set()
    for model in (runner.model, runner.speculator.model):
        tensors = list(model.named_parameters()) + [
            (name, buffer)
            for name, buffer in model.named_buffers()
            if name.endswith("layer_scalar")
        ]
        for _, tensor in tensors:
            if not tensor.is_floating_point() or tensor.data_ptr() in seen:
                continue
            seen.add(tensor.data_ptr())
            if tensor.dim() < 2:
                tensor.fill_(1.0)
            else:
                values = torch.randn(
                    tensor.shape, generator=generator, device=tensor.device
                )
                tensor.copy_(values * tensor.shape[-1] ** -0.5)


def _poison(speculator, num_reqs: int) -> None:
    """Fill the buffers a Q-only proposal rewrites with values it does not
    leave there, so the served run cannot pass on the first run's. The batch's
    hidden-state rows get NaN: a row the proposal failed to write stays NaN."""
    buffers = speculator.input_buffers
    for tensor, value in (
        (buffers.input_ids, 5),
        (buffers.positions, 7),
        (buffers.seq_lens, 9),
        (speculator.hidden_states, 3.0),
        (speculator.sample_src_positions, 7),
        (speculator.draft_tokens, 13),
        (speculator.lookup_drafts, 13),
    ):
        tensor.fill_(value)
    speculator.hidden_states[:num_reqs].fill_(float("nan"))


def _launches(fn):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        out = fn()
    names = [event.name for event in prof.events()]
    return (
        out,
        sum(name in LAUNCH_API for name in names),
        names.count("cudaGraphLaunch"),
    )


def record_marked_steps(worker, records: list) -> None:
    """Run each proposal with marked rows three times, as the module docstring
    says. Only the first two are profiled, and neither runs any test code
    inside `propose`, so their launch counts compare like for like."""
    speculator = worker.model_runner.speculator
    assert speculator.q_only_draft and speculator.lookup_enabled
    propose = speculator.propose
    prepare = speculator._prepare_decode_inputs

    def recording_propose(input_batch, *args, **kwargs):
        if (
            kwargs.get("dummy_run")
            or kwargs.get("is_profile")
            or not speculator.draft_row_skip
        ):
            return propose(input_batch, *args, **kwargs)
        marked = []

        def poisoning_prepare(*prepare_args, **prepare_kwargs):
            mapping = speculator.q_only_row_idx_mapping
            if mapping is not None:
                marked_row_ids = mapping.tolist()
                marked.append(marked_row_ids)
                # Poison target hidden states for marked rows (mimicking
                # VLLM_GEMMA4_LAST_LAYER_SKIP=1) so any read of unread rows
                # surfaces immediately as NaN.
                if speculator._q_only_inputs is not None:
                    hs, *rest = speculator._q_only_inputs
                    poisoned_hs = hs.clone()
                    qsl = input_batch.query_start_loc[: num_reqs + 1].tolist()
                    for row_i, req_idx in enumerate(marked_row_ids[:num_reqs]):
                        if req_idx < 0:
                            poisoned_hs[qsl[row_i] : qsl[row_i + 1]] = float("nan")
                    speculator._q_only_inputs = (poisoned_hs, *rest)
            return prepare(*prepare_args, **prepare_kwargs)

        num_reqs = input_batch.num_reqs
        rows = input_batch.idx_mapping[:num_reqs]
        # Tokens sampled this step per row: 0 for a non-final prefill chunk.
        num_sampled = args[4][:num_reqs].tolist()
        extended = speculator.lookup_extended.clone()
        stats = speculator.lookup_stats.clone()
        steps = speculator.steps

        def restore() -> None:
            speculator.lookup_extended.copy_(extended)
            speculator.lookup_stats.copy_(stats)
            speculator.steps = steps

        def lookup_state() -> tuple[torch.Tensor, torch.Tensor]:
            return (
                speculator.lookup_extended[rows].cpu(),
                (speculator.lookup_stats - stats).cpu(),
            )

        # `propose` returns a view of a speculator buffer the next run
        # rewrites, so each run's drafts are copied after profiling stops.
        speculator.draft_row_skip = False
        try:
            every_row, every_row_launches, every_row_graphs = _launches(
                lambda: propose(input_batch, *args, **kwargs)
            )
        finally:
            speculator.draft_row_skip = True
        every_row = every_row.cpu()
        every_row_extended, every_row_stats = lookup_state()

        restore()
        _poison(speculator, num_reqs)
        served, served_launches, served_graphs = _launches(
            lambda: propose(input_batch, *args, **kwargs)
        )
        served = served.cpu()
        served_extended, served_stats = lookup_state()

        restore()
        _poison(speculator, num_reqs)
        speculator._prepare_decode_inputs = poisoning_prepare
        try:
            poisoned = propose(input_batch, *args, **kwargs)
        finally:
            speculator._prepare_decode_inputs = prepare
        if not marked:
            return poisoned
        poisoned_extended, poisoned_stats = lookup_state()
        records.append(
            {
                "req_ids": list(input_batch.req_ids[:num_reqs]),
                "mapping": marked[0][:num_reqs],
                "num_sampled": num_sampled,
                "every_row": every_row,
                "served": served,
                "poisoned": poisoned.cpu(),
                "every_row_extended": every_row_extended,
                "served_extended": served_extended,
                "poisoned_extended": poisoned_extended,
                "extended_before": extended[rows].cpu(),
                "every_row_stats": every_row_stats,
                "served_stats": served_stats,
                "poisoned_stats": poisoned_stats,
                "hidden_finite": bool(
                    torch.isfinite(speculator.hidden_states[:num_reqs]).all()
                ),
                "launches": (every_row_launches, served_launches),
                "graphs": (every_row_graphs, served_graphs),
            }
        )
        return poisoned

    speculator.propose = recording_propose


def prompt(seed: int, length: int) -> dict:
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(3, VOCAB, (length,), generator=generator)
    return {"prompt_token_ids": tokens.tolist()}


def serve(engine, suffix: str) -> dict[str, list[int]]:
    """Decoding requests, joined by a warm-up, a one-token request and a
    decoding request whose long prompt prefills in chunks."""
    decode = SamplingParams(
        temperature=0.0, max_tokens=40, ignore_eos=True, detokenize=False
    )
    for i in range(3):
        engine.add_request(f"decode{i}#{suffix}", prompt(i, 48 + 8 * i), decode)
    for _ in range(2):
        engine.step()
    engine.add_request(
        f"warmup#{suffix}",
        prompt(10, 80),
        SamplingParams(max_tokens=1, prefill_only=True, detokenize=False),
    )
    engine.add_request(
        f"single#{suffix}",
        prompt(11, 72),
        SamplingParams(temperature=0.0, max_tokens=1, detokenize=False),
    )
    engine.add_request(f"chunked#{suffix}", prompt(12, 400), decode)
    # Reply-first scheduling holds a warm-up back while replies run.
    time.sleep(1.1)
    outputs = {}
    while engine.has_unfinished_requests():
        for output in engine.step():
            if output.finished:
                outputs[output.request_id.split("#")[0]] = list(
                    output.outputs[0].token_ids
                )
    return outputs


@contextlib.contextmanager
def tiny_engine(root, **engine_args):
    """An in-process engine over the tiny models, shut down on exit."""
    target, draft = write_models(root)
    # Free an earlier test's engine now: memory it returns while this engine
    # profiles fails vLLM's memory-profiling check.
    gc.collect()
    torch.cuda.empty_cache()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        mp.setenv("VLLM_SERVER_DEV_MODE", "1")
        mp.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        engine = LLMEngine.from_engine_args(
            EngineArgs(
                model=target,
                load_format="dummy",
                skip_tokenizer_init=True,
                dtype="bfloat16",
                max_model_len=1024,
                max_num_seqs=8,
                max_num_batched_tokens=128,
                gpu_memory_utilization=0.5,
                enable_prefix_caching=True,
                speculative_config={
                    "method": "mtp",
                    "model": draft,
                    "num_speculative_tokens": 15,
                    "draft_sample_method": "greedy",
                    "enable_adaptive_verification": False,
                },
                **engine_args,
            )
        )
        try:
            yield engine
        finally:
            # Releases the worker's GPU memory and the distributed state, which
            # an in-process engine otherwise keeps until interpreter exit.
            engine.engine_core.shutdown()


@pytest.fixture
def engine(tmp_path):
    with tiny_engine(tmp_path) as engine:
        yield engine


def test_switch_needs_dev_mode(monkeypatch):
    import vllm.envs as envs
    from vllm.v1.worker.gpu_worker import Worker

    monkeypatch.setattr(envs, "VLLM_SERVER_DEV_MODE", False, raising=False)
    with pytest.raises(RuntimeError, match="VLLM_SERVER_DEV_MODE"):
        Worker.set_draft_row_skip(None, True)


def test_marked_rows_change_no_decoding_draft(engine):
    engine.collective_rpc(randomize)
    engine.reset_prefix_cache()
    assert engine.collective_rpc("set_draft_row_skip", args=(True,))[0]["supported"]
    records: list[dict] = []
    engine.collective_rpc(record_marked_steps, args=(records,))
    marked_outputs = serve(engine, "a")

    marked_kinds = set()
    for record in records:
        marked = [m < 0 for m in record["mapping"]]
        assert record["hidden_finite"], record["req_ids"]
        assert record["launches"][1] <= record["launches"][0], record["launches"]
        assert record["graphs"][0] == record["graphs"][1], record["graphs"]
        # NaN in the marked rows' target hidden states changes nothing.
        assert torch.equal(record["poisoned"], record["served"]), record["req_ids"]
        assert torch.equal(record["poisoned_extended"], record["served_extended"])
        assert torch.equal(record["poisoned_stats"], record["served_stats"])
        assert torch.equal(
            record["served_stats"][VERIFIED_STATS],
            record["every_row_stats"][VERIFIED_STATS],
        )
        assert record["served_stats"][4] == len(marked) - sum(marked)
        for i, row in enumerate(record["req_ids"]):
            if marked[i]:
                kind = row.split("#")[0]
                # Only rows whose drafts nobody reads: zero-output and
                # one-token requests, and chunks that sample nothing.
                assert kind in ("warmup", "single") or not record["num_sampled"][i]
                marked_kinds.add(kind if kind in ("warmup", "single") else "chunk")
                assert record["served_extended"][i] == record["extended_before"][i]
                continue
            assert torch.equal(record["served"][i], record["every_row"][i]), row
            assert record["served_extended"][i] == record["every_row_extended"][i]
    assert {"warmup", "single", "chunk"} <= marked_kinds, [
        r["req_ids"] for r in records
    ]

    # Drafting every row gives the same outputs end to end.
    engine.collective_rpc("set_draft_row_skip", args=(False,))
    num_records = len(records)
    engine.reset_prefix_cache()
    every_row_outputs = serve(engine, "b")
    assert len(records) == num_records
    assert marked_outputs == every_row_outputs
    assert len(marked_outputs) == 6


def test_marked_rows_match_under_async_scheduling(tmp_path):
    """Under async_scheduling=True without per-step host syncs, back-to-back
    multi-chunk mixed steps keep the UVA row-mapping ring isolated and match
    every-row outputs."""
    with tiny_engine(tmp_path, async_scheduling=True) as async_engine:
        async_engine.collective_rpc(randomize)
        pool_depth = async_engine.collective_rpc(
            lambda w: w.model_runner.speculator.row_idx_mapping_pool.max_concurrency
        )[0]
        assert pool_depth >= 3
        async_engine.collective_rpc("set_draft_row_skip", args=(True,))
        async_engine.reset_prefix_cache()
        marked_outputs = serve(async_engine, "async_on")
        async_engine.collective_rpc("set_draft_row_skip", args=(False,))
        async_engine.reset_prefix_cache()
        every_row_outputs = serve(async_engine, "async_off")
        assert marked_outputs == every_row_outputs
        assert len(marked_outputs) == 6
