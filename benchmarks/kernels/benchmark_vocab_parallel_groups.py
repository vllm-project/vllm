# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure vocabulary latency and memory, including unequal and idle DP ranks.

    torchrun --nproc-per-node 8 benchmarks/kernels/benchmark_vocab_parallel_groups.py \
        --dp 2 --pcp 2 --tp 2 --embed-tp 8 --lmhead-tp 8 \
        --tokens-per-dp 4 16 --requests-per-dp 1 3

Repeat with `--static-capacity` to pad the same inputs to the configured
`--tokens` and `--requests` limits. Timings exclude the DP control exchange.
"""

import argparse
import json
import os

import torch

from vllm.config import (
    ParallelConfig,
    ParallelGroup,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.v1.worker.gpu.vocab_parallel import vocab_capacity_context


def _capacity(rows: list[int], rank: int, size: int) -> int:
    start = rank // size * size
    return max(1, max(rows[start : start + size]))


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dp", type=int, default=2)
    parser.add_argument("--pcp", type=int, default=1)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--embed-tp", type=int, default=None)
    parser.add_argument("--lmhead-tp", type=int, default=None)
    parser.add_argument("--vocab", type=int, default=154880)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--tokens-per-dp", type=int, nargs="+", metavar="N")
    parser.add_argument("--requests-per-dp", type=int, nargs="+", metavar="N")
    parser.add_argument("--static-capacity", action="store_true")
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()

    if min(args.dp, args.tp, args.pcp, args.iterations, args.requests, args.tokens) < 1:
        parser.error("Sizes and iterations must be positive")
    tokens = args.tokens_per_dp or [args.tokens] * args.dp
    requests = args.requests_per_dp or [args.requests] * args.dp
    for name, rows, limit in (
        ("tokens", tokens, args.tokens),
        ("requests", requests, args.requests),
    ):
        if len(rows) != args.dp or min(rows) < 0 or max(rows) > limit:
            parser.error(f"--{name}-per-dp needs {args.dp} values in [0, {limit}]")

    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    dp_rank = rank // (args.pcp * args.tp)
    world = int(os.environ["WORLD_SIZE"])
    assert world == args.dp * args.pcp * args.tp
    torch.accelerator.set_device_index(local_rank)
    init_distributed_environment(world, rank, "env://", local_rank)

    group_sizes = {}
    if args.embed_tp is not None:
        group_sizes[ParallelGroup.EMBED_TOKENS] = args.embed_tp
    if args.lmhead_tp is not None:
        group_sizes[ParallelGroup.LM_HEAD] = args.lmhead_tp

    config = VllmConfig(
        parallel_config=ParallelConfig(
            data_parallel_size=args.dp,
            data_parallel_rank=dp_rank,
            prefill_context_parallel_size=args.pcp,
            tensor_parallel_size=args.tp,
            distributed_executor_backend="mp",
            enable_expert_parallel=True,
            tensor_parallel_group_sizes=group_sizes,
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=args.tokens,
            is_encoder_decoder=False,
            max_num_batched_tokens=args.tokens,
            max_num_seqs=args.requests,
        ),
    )
    with set_current_vllm_config(config), torch.device(f"cuda:{local_rank}"):
        initialize_model_parallel(
            tensor_model_parallel_size=args.tp,
            prefill_context_model_parallel_size=args.pcp,
        )
        embedding = VocabParallelEmbedding(
            args.vocab,
            args.hidden,
            params_dtype=torch.bfloat16,
            prefix="model.embed_tokens",
        )
        head = ParallelLMHead(
            args.vocab,
            args.hidden,
            params_dtype=torch.bfloat16,
            prefix="lm_head",
        )
        torch.manual_seed(7)
        embedding.weight.normal_(std=0.01)
        head.weight.normal_(std=0.01)
        processor = LogitsProcessor(args.vocab)

        embed_owner = rank // args.tp
        ids = (torch.arange(tokens[dp_rank]) + embed_owner * 13) % args.vocab
        states = torch.randn(requests[dp_rank], args.hidden, dtype=torch.bfloat16)
        pc = config.parallel_config
        embed_rows = _capacity(tokens, dp_rank, pc.embedding_dp_size)
        head_rows = _capacity(requests, dp_rank, pc.lm_head_dp_size)
        if args.static_capacity:
            embed_rows, head_rows = args.tokens, args.requests
        weight_bytes = sum(
            layer.weight.numel() * layer.weight.element_size()
            for layer in (embedding, head)
        )
        results = {}
        with vocab_capacity_context(embed_rows, head_rows):
            for name, fn in (
                ("embedding", lambda: embedding(ids)),
                ("lm_head", lambda: processor(head, states)),
            ):
                for _ in range(10):
                    fn()
                torch.accelerator.synchronize()
                torch.distributed.barrier()
                torch.accelerator.reset_peak_memory_stats()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(args.iterations):
                    fn()
                end.record()
                end.synchronize()
                free, total = torch.accelerator.get_memory_info()
                local_ms = start.elapsed_time(end) / args.iterations
                results[name] = {
                    "ms": local_ms,
                    "peak_allocated_bytes": torch.accelerator.max_memory_allocated(),
                    "peak_reserved_bytes": torch.accelerator.max_memory_reserved(),
                    "device_used_bytes": total - free,
                }
                elapsed = torch.tensor(local_ms)
                torch.distributed.all_reduce(elapsed, op=torch.distributed.ReduceOp.MAX)
                results[name]["max_rank_ms"] = elapsed.item()
                del elapsed
        if rank == 0:
            print(
                json.dumps(
                    {
                        "rank": rank,
                        "args": vars(args),
                        "embed_shards": embedding.tp_size,
                        "lmhead_shards": head.tp_size,
                        "rank0_embedding_capacity": embed_rows,
                        "rank0_lm_head_capacity": head_rows,
                        "weight_bytes": weight_bytes,
                        "results": results,
                    }
                ),
                flush=True,
            )
    cleanup_dist_env_and_memory()


if __name__ == "__main__":
    main()
