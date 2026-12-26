# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The scheduler keeps each step's prefill context within the DCP ShardQ
gathered-context workspace (vllm.v1.attention.ops.dcp_shardq)."""

from types import SimpleNamespace

from transformers import OPTConfig

from vllm.v1.attention.ops.dcp_shardq import scheduler_workspace_pages
from vllm.v1.outputs import ModelRunnerOutput

from .utils import create_requests, create_scheduler


def _scheduler(tmp_path, **kwargs):
    OPTConfig(architectures=["OPTForCausalLM"]).save_pretrained(tmp_path)
    return create_scheduler(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        max_num_batched_tokens=1024,
        **kwargs,
    )


def _requests(lengths: dict[str, int]):
    return [
        create_requests(1, num_tokens=n, req_ids=[req_id])[0]
        for req_id, n in lengths.items()
    ]


def _advance(scheduler, output, prefill_done: set[str]) -> None:
    req_ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[0] if r in prefill_done else [] for r in req_ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )


def test_prefill_stops_at_first_overflow(tmp_path):
    """Strict FCFS: the request that overflows the workspace ends the step's
    prefills; the shorter one behind it does not jump ahead."""
    scheduler = _scheduler(tmp_path)
    scheduler.shardq_workspace_pages = 4
    for request in _requests({"a": 200, "b": 100, "c": 50}):
        scheduler.add_request(request)

    # a: 4 pages; b: 2 more would overflow; c (1 page) waits behind b.
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"a": 200}
    _advance(scheduler, output, {"a"})

    # a decodes (no workspace pages); b and c take 2 + 1 pages.
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"a": 1, "b": 100, "c": 50}


def test_first_prefill_always_scheduled(tmp_path):
    """A request that overflows the workspace alone still runs (on the DCP
    path), and nothing joins it."""
    scheduler = _scheduler(tmp_path)
    scheduler.shardq_workspace_pages = 4
    for request in _requests({"a": 300, "b": 10}):
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"a": 300}


def test_running_chunk_counts_its_context(tmp_path):
    """A running prefill chunk takes its whole context so far, not just the
    chunk's tokens; decodes do not count."""
    scheduler = _scheduler(tmp_path, long_prefill_token_threshold=128)
    scheduler.shardq_workspace_pages = 4
    for request in _requests({"a": 400, "b": 100}):
        scheduler.add_request(request)

    # a: 128 tokens (2 pages), b: 100 tokens (2 pages).
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"a": 128, "b": 100}
    _advance(scheduler, output, {"b"})

    # a's next chunk runs over 256 tokens of context (4 pages): c waits.
    (c,) = _requests({"c": 64})
    scheduler.add_request(c)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"a": 128, "b": 1}


def test_no_cap_without_dcp_shardq(tmp_path):
    scheduler = _scheduler(tmp_path)
    assert scheduler.shardq_workspace_pages is None


def test_scheduler_workspace_pages():
    def config(dcp: int, shard_q: bool = True, index_topk: int | None = 2048):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
            attention_config=SimpleNamespace(sparse_mla_shard_q=shard_q),
            model_config=SimpleNamespace(
                use_mla=True,
                max_model_len=1 << 20,
                hf_text_config=SimpleNamespace(index_topk=index_topk),
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=32),
        )

    assert scheduler_workspace_pages(config(8)) == (1 << 20) // 64 + 32
    assert scheduler_workspace_pages(config(1)) is None
    assert scheduler_workspace_pages(config(8, shard_q=False)) is None
    assert scheduler_workspace_pages(config(8, index_topk=None)) is None
