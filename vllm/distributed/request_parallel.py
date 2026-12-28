# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-node prefill routing for GLM models."""

from dataclasses import dataclass

import torch
import torch.distributed as dist

MIN_MLA_PREFILL = 256


@dataclass
class RequestPlan:
    send: list[int]
    receive: list[int]
    offset: int
    counts: list[int]
    mla: bool = False
    pages: tuple[tuple[int, int, int], ...] = ()

    @classmethod
    def build(cls, batches: list[list[int]], rank: int) -> "RequestPlan | None":
        """Each rank offers a contiguous prefill span (rows, start, length)."""
        size = len(batches)
        counts = [rows for rows, _, _ in batches]
        target = (sum(counts) + size - 1) // size
        send = [0] * size
        receive = [0] * size
        helper = 0
        moved = 0
        for owner, (rows, _, length) in enumerate(batches):
            excess = min(length, rows - target)
            while excess > 0:
                while counts[helper] >= target:
                    helper += 1
                n = min(excess, target - counts[helper])
                counts[owner] -= n
                counts[helper] += n
                if owner == rank:
                    send[helper] = n
                if helper == rank:
                    receive[owner] = n
                moved += n
                excess -= n
        if not moved:
            return None
        rows, start, length = batches[rank]
        offset = start + length - sum(send)
        send[rank] = receive[rank] = rows - sum(send)
        return cls(send, receive, offset, counts)

    def exchange(self, x: torch.Tensor, group: dist.ProcessGroup, *, restore: bool):
        """Pack the donated suffix in peer order and invert it after compute."""
        rank = dist.get_rank(group)
        send, receive = self.send, self.receive
        donated = sum(send) - send[rank]
        if restore:
            send, receive = receive, send
        elif donated:
            start = self.offset
            end = start + donated
            local = torch.cat((x[:start], x[end:]))
            pieces = list(x[start:end].split(self.send[:rank] + self.send[rank + 1 :]))
            pieces.insert(rank, local)
            x = torch.cat(pieces)
        out = x.new_empty((sum(receive), *x.shape[1:]))
        dist.all_to_all_single(out, x.contiguous(), receive, send, group=group)
        if restore and donated:
            pieces = list(out.split(receive))
            local = pieces.pop(rank)
            return torch.cat((local[: self.offset], *pieces, local[self.offset :]))
        return out


def plan_batch(batch, *, mla=False) -> RequestPlan | None:
    from vllm.distributed import get_dp_group

    # Only a cross-rank bound is safe here. An eager helper with one
    # decode token still has to participate in a peer's prefill.
    if (
        mla
        and batch.dp_graph_num_tokens is not None
        and batch.dp_graph_num_tokens < MIN_MLA_PREFILL
    ):
        return None
    dp = get_dp_group()
    # Offer only the largest prefill. Decode, padding and other requests stay put.
    length, start, request = max(
        (
            (int(n), int(batch.query_start_loc_np[i]), i)
            for i, n in enumerate(batch.num_scheduled_tokens)
            if batch.is_prefilling_np[i] and n >= (MIN_MLA_PREFILL if mla else 2)
        ),
        default=(0, 0, 0),
    )
    context = int(batch.num_computed_prefill_tokens_np[request]) if length else 0
    rows = batch.num_tokens_after_padding
    if mla:
        # A synchronized dummy batch is built at the largest peer's graph
        # size. None of its placeholders represent scheduled requests.
        rows = 0 if batch.dp_graph_dummy else batch.num_tokens
    local = torch.tensor(
        [
            rows,
            start,
            length,
            request,
            context,
        ],
        device="cpu",
    )
    peers = [torch.empty_like(local) for _ in range(dp.world_size)]
    dist.all_gather(peers, local, group=dp.cpu_group)
    batches = [p.tolist() for p in peers]
    plan = RequestPlan.build([b[:3] for b in batches], dp.rank_in_group)
    if plan is not None and mla:
        plan.mla = True
        plan.pages = tuple(
            (owner, req, context + length)
            for owner, (rows, _, length, req, context) in enumerate(batches)
            if rows > plan.counts[owner]
        )
    if plan is not None and dp.rank_in_group == 0:
        from vllm.logger import init_logger

        init_logger(__name__).info_once(
            "Request parallelism active: DP rows %s -> %s",
            tuple(batch[0] for batch in batches),
            tuple(plan.counts),
        )
    return plan


def request_parallel_mode(additional_config, *, supports_mla: bool):
    if not isinstance(additional_config, dict):
        return False
    mode = additional_config.get("request_parallel", False)
    if isinstance(mode, bool):
        return mode
    if mode == "mla" and supports_mla:
        return mode
    choices = 'true, false or "mla"' if supports_mla else "true or false"
    raise ValueError(f"request_parallel must be {choices} for this model")


def validate_config(config, model):
    from vllm import envs
    from vllm.config import CUDAGraphMode
    from vllm.distributed.parallel_state import get_node_count

    p = config.parallel_config
    graphs = (
        not config.model_config.enforce_eager
        and config.additional_config.get("request_parallel") == "mla"
        and config.compilation_config.use_breakable_cudagraph
        and config.compilation_config.cudagraph_mode.mixed_mode()
        == CUDAGraphMode.PIECEWISE
    )
    # Only target prefills move. The owner receives the final hidden states
    # before MTP proposes tokens, so auxiliary layer outputs cannot be used.
    spec = config.speculative_config
    if not (
        (config.model_config.enforce_eager or graphs)
        and not envs.VLLM_MOE_SKIP_PADDING
        and p.data_parallel_size > 1
        # The multi-port supervisor sets local size to one per child even
        # when all DP ranks are on the same physical node.
        and (
            p.data_parallel_size == p.data_parallel_size_local
            or (p.data_parallel_external_lb and get_node_count() == 1)
        )
        and p.enable_expert_parallel
        and p.tensor_parallel_size == p.pipeline_parallel_size == 1
        and p.prefill_context_parallel_size == p.decode_context_parallel_size == 1
        and not p.use_ubatching
        and not config.lora_config
        and (
            spec is None
            or (graphs and spec.method == "mtp" and not spec.uses_aux_hidden_states)
        )
        and getattr(model, "specialized_decode_config", None) is None
        and model.specialized_decode is None
    ):
        raise ValueError(
            "Request parallelism requires VLLM_MOE_SKIP_PADDING=0, "
            "eager mode or breakable PIECEWISE or FULL_AND_PIECEWISE graphs for MLA, "
            "single-node DP+EP, "
            "TP=PP=PCP=DCP=1 and no DBO, LoRA or specialized decode. "
            "Only MLA graphs support "
            "MTP without auxiliary hidden states."
        )


def run_sharded_mlp(mlp, hidden_states, plan):
    from vllm.distributed import get_dp_group
    from vllm.forward_context import DPMetadata, get_forward_context

    group = get_dp_group().device_group
    work = plan.exchange(hidden_states, group, restore=False)
    ctx = get_forward_context()
    original = ctx.dp_metadata
    ctx.dp_metadata = DPMetadata(
        torch.tensor(plan.counts, dtype=torch.int32, device="cpu")
    )
    try:
        output = mlp(work)
    finally:
        ctx.dp_metadata = original
    return plan.exchange(output, group, restore=True)
