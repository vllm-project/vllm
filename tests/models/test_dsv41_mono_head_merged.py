# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 mono merged LM-head tail at TP4 on CDNA4 against the tail
it replaces.

The stock tail is `kernels.local_pick` on each rank, an all-gather of the
packed words, `kernels.verify`, the runner's draft counts and
`input_batch.post_update`. `MergedHead` does the same in two launches
(`pick_push`, then `final`), exchanging the words through peer mailboxes. Every
output has to be bit for bit the stock one, over random greedy, temperature and
mixed batches, stop ids, synthetic acceptance rates, chunked-prefill rows and
planted ties (across ranks, and inside one rank), with drafts that match the
picks part of the time so that accepted runs occur. A pure-greedy batch is also
checked against `torch.argmax` of the gathered logits, whose tie-break is the
lowest token id."""

import pytest
import ray
import torch
import torch.distributed as dist

from vllm.platforms import current_platform

from ..utils import (
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)

TP = 4
LOCAL = 32320  # the DSv4.1 vocabulary 129280 over TP4
VOCAB = LOCAL * TP
NUM_DRAFT = 5
WIDTH = NUM_DRAFT + 1
MAX_LEN = 256
# One pass over every (sampling, stop ids, synthetic rates) combination.
ITERATIONS = 12
# The largest delay of a rank before a launch, in torch.cuda._sleep cycles.
MAX_SKEW_CYCLES = 200_000


def _max_reqs() -> int:
    from vllm.models.deepseek_v41.amd.mono.lm_head.merged import ROWCAP

    return ROWCAP // WIDTH


def _on_cdna4() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() == 4


def _make_batch(g: torch.Generator, device, sampling: str, stop_ids: bool, rates: bool):
    """A random decode batch, the same on every rank (same generator)."""
    num_reqs = int(torch.randint(1, _max_reqs() + 1, (1,), generator=g))
    n_per = [
        int(torch.randint(1, WIDTH + 1, (1,), generator=g)) for _ in range(num_reqs)
    ]
    rows = sum(n_per)
    cu = torch.tensor([0, *torch.tensor(n_per).cumsum(0).tolist()], dtype=torch.int32)
    perm = torch.randperm(_max_reqs(), generator=g)[:num_reqs]
    seq_lens = torch.randint(20, 200, (num_reqs,), generator=g).to(torch.int32)
    prefill_len = torch.randint(5, 20, (_max_reqs(),), generator=g).to(torch.int32)
    if num_reqs > 2:  # a chunked-prefill request: nothing sampled
        seq_lens[1] = prefill_len[perm[1]] - 1
    temp = torch.zeros(_max_reqs())
    if sampling == "all":
        temp[:] = torch.rand(_max_reqs(), generator=g) * 1.5 + 0.3
    elif sampling == "mixed":
        temp[::2] = torch.rand(_max_reqs() // 2, generator=g) * 1.5 + 0.3
    stop = None
    if stop_ids:
        stop = (
            torch.randint(0, VOCAB, (_max_reqs(), 128), generator=g).to(torch.int32),
            torch.randint(0, 4, (_max_reqs(),), generator=g).to(torch.int32),
            torch.randint(100, 260, (_max_reqs(),), generator=g).to(torch.int32),
        )
    batch = dict(
        n_per=n_per,
        rows=rows,
        cu=cu,
        idx_mapping=perm.to(torch.int64),
        expanded_idx=torch.cat(
            [torch.full((n,), int(p)) for n, p in zip(n_per, perm)]
        ).to(torch.int64),
        local_pos=torch.cat([torch.arange(n) for n in n_per]).to(torch.int32),
        logits_indices=torch.arange(rows, dtype=torch.int32),
        positions=torch.randint(10, 200, (rows + 3,), generator=g).to(torch.int64),
        seq_lens=seq_lens,
        prefill_len=prefill_len,
        temp=temp,
        top_p=torch.ones(_max_reqs()),
        seeds=torch.randint(1, 2**40, (_max_reqs(),), generator=g).to(torch.int64),
        rates=torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5]) if rates else None,
    )
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    if stop is not None:
        batch["stop"] = [t.to(device) for t in stop]
    return batch


def _local_logits(it: int, rank: int, rows: int, ties: bool) -> torch.Tensor:
    """This rank's bf16 logits, with a tied maximum on a few ranks and columns
    of each row, and on some rows a tie inside one split of rank 2."""
    lg = torch.Generator().manual_seed(100 + it * 7 + rank)
    local = (torch.randn(rows, LOCAL, generator=lg) * 2).to(torch.bfloat16)
    if ties:
        tg = torch.Generator().manual_seed(999 + it)  # the same on every rank
        for r in range(rows):
            peak = 20.0 + float(torch.rand(1, generator=tg))
            for _ in range(int(torch.randint(2, 6, (1,), generator=tg))):
                tie_rank = int(torch.randint(0, TP, (1,), generator=tg))
                col = int(torch.randint(0, LOCAL, (1,), generator=tg))
                if tie_rank == rank:
                    local[r, col] = peak
            if r % 3 == 0 and rank == 2:
                local[r, 5] = peak
                local[r, 7] = peak
    return local


def _stock_verify(c, gathered, sample, input_ids, device):
    from vllm.models.deepseek_v41.amd.mono.lm_head import kernels as K

    num_reqs = len(c["n_per"])
    smp = torch.empty(num_reqs, WIDTH, dtype=torch.int64, device=device)
    ns = torch.empty(num_reqs, dtype=torch.int32, device=device)
    nr = torch.empty_like(ns)
    K.verify(
        smp, ns, nr, gathered, None, TP, LOCAL, c["cu"], c["idx_mapping"],
        c["local_pos"], c["logits_indices"], input_ids, c["positions"],
        c["seq_lens"], c["prefill_len"], c["temp"], c["top_p"], c["seeds"],
        c["rates"], sample, False,
    )  # fmt: skip
    return smp, ns, nr


def _state(it: int, device) -> dict[str, torch.Tensor]:
    """The request state `post_update` advances: the same for the same `it`."""

    def rand(low, high, shape, offset):
        g = torch.Generator().manual_seed(it + offset)
        return torch.randint(low, high, shape, generator=g)

    state = dict(
        num_computed=rand(0, 100, (_max_reqs(),), 0),
        bins=rand(0, 3, (_max_reqs(), VOCAB), 1),
        all_ids=torch.zeros(_max_reqs(), MAX_LEN),
        total_len=rand(20, 100, (_max_reqs(),), 2),
    )
    state = {k: v.to(device, torch.int32) for k, v in state.items()}
    state["last_sampled"] = torch.full((_max_reqs(),), -7, device=device)
    return state


def _check_head(rank: int, tp_group, device) -> None:
    from vllm.models.deepseek_v41.amd.mono.lm_head import kernels as K
    from vllm.models.deepseek_v41.amd.mono.lm_head import merged
    from vllm.v1.worker.gpu.input_batch import post_update

    head = merged.MergedHead(tp_group.cpu_group, rank, TP, device, LOCAL)
    vocab_start = rank * LOCAL
    g = torch.Generator().manual_seed(1234)
    mismatches: list[str] = []
    accepted = 0  # requests of the whole run that took more than one token
    for it in range(ITERATIONS):
        sampling = ["none", "all", "mixed"][it % 3]
        has_stop = (it // 3) % 2 == 1
        rates = (it // 6) % 2 == 1
        ties = (it // 2) % 2 == 0
        tag_name = f"it{it} {sampling} stop={has_stop} rates={rates} ties={ties}"
        c = _make_batch(g, device, sampling, has_stop, rates)
        rows, n_per, cu = c["rows"], c["n_per"], c["cu"]
        local = _local_logits(it, rank, rows, ties).to(device)
        stop = K.StopIds(*c["stop"], 4) if has_stop else None
        sample = sampling != "none"

        # the stock tail
        words = torch.empty(
            rows, K.num_splits(LOCAL), K.pack_words(1), dtype=torch.int32, device=device
        )
        K.local_pick(
            local, words, c["expanded_idx"], c["temp"], c["top_p"], c["seeds"],
            c["logits_indices"], c["positions"], vocab_start, LOCAL, sample, False,
            stop,
        )  # fmt: skip
        gathered = torch.empty(TP, *words.shape, dtype=torch.int32, device=device)
        dist.all_gather_into_tensor(gathered, words, group=tp_group.device_group)

        # Drafts that equal the picks with probability 0.7 until the first
        # miss, so that runs of accepted drafts occur.
        input_ids = torch.zeros(rows + 3, dtype=torch.int32, device=device)
        gp = torch.Generator().manual_seed(5555 + it)
        alive = [True] * len(n_per)
        for pos in range(WIDTH - 1):
            smp0, ns0, _ = _stock_verify(c, gathered, sample, input_ids, device)
            for qi, n in enumerate(n_per):
                if pos + 1 >= n:
                    continue
                match = float(torch.rand(1, generator=gp)) < 0.7
                if alive[qi] and match and int(ns0[qi]) > pos:
                    input_ids[int(cu[qi]) + pos + 1] = int(smp0[qi, pos])
                else:
                    alive[qi] = False
                    input_ids[int(cu[qi]) + pos + 1] = int(
                        torch.randint(0, VOCAB, (1,), generator=gp)
                    )
        smp_r, ns_r, nr_r = _stock_verify(c, gathered, sample, input_ids, device)
        accepted += int((ns_r > 1).sum())

        if sampling == "none" and not has_stop and not rates:
            full = torch.empty(TP, rows, LOCAL, dtype=torch.bfloat16, device=device)
            dist.all_gather_into_tensor(full, local, group=tp_group.device_group)
            argmax = full.permute(1, 0, 2).reshape(rows, VOCAB).float().argmax(dim=1)
            for qi in range(len(n_per)):
                if int(ns_r[qi]) > 0 and int(smp_r[qi, 0]) != int(argmax[int(cu[qi])]):
                    mismatches.append(f"{tag_name}: req{qi} pick vs torch.argmax")

        draft_tokens = torch.randint(
            -1,
            VOCAB,
            (_max_reqs(), NUM_DRAFT),
            generator=torch.Generator().manual_seed(it + 3),
        ).to(device)
        qsl = cu.clone()
        st_ref = _state(it, device)
        post_update(
            c["idx_mapping"], st_ref["num_computed"], st_ref["last_sampled"],
            st_ref["bins"], smp_r, ns_r, nr_r, qsl, st_ref["all_ids"],
            st_ref["total_len"],
        )  # fmt: skip
        drafted_r = (draft_tokens[c["idx_mapping"]] != -1).sum(dim=-1)
        verified_r = torch.minimum(cu.diff() - 1, drafted_r)

        # The merged tail. The ranks are put in step first (in the model the
        # next forward's collectives do), then skewed, since the poll of a
        # peer's words must wait for a late rank.
        st = _state(it, device)
        torch.accelerator.synchronize()
        dist.barrier(group=tp_group.cpu_group)
        head.error.zero_()
        torch.cuda._sleep((rank + it) % TP * MAX_SKEW_CYCLES // TP)
        tag = head.next_tag()
        head.pick_push(
            local, c["expanded_idx"], c["temp"], c["seeds"], c["logits_indices"],
            c["positions"], vocab_start, LOCAL, sample, stop, tag,
        )  # fmt: skip
        smp = torch.full_like(smp_r, -1)
        ns, nr = torch.empty_like(ns_r), torch.empty_like(nr_r)
        drafted, verified = torch.empty_like(drafted_r), torch.empty_like(verified_r)
        post = (st["num_computed"], st["last_sampled"], st["bins"], qsl,
                st["all_ids"], st["total_len"])  # fmt: skip
        head.final(
            tag, local.shape[0], smp, ns, nr, cu, c["idx_mapping"], c["local_pos"],
            c["logits_indices"], input_ids, c["positions"], c["seq_lens"],
            c["prefill_len"], c["seeds"], c["rates"], post,
            (draft_tokens, drafted, verified, 1),
        )  # fmt: skip
        torch.accelerator.synchronize()

        if int(head.error.item()):
            mismatches.append(f"{tag_name}: poll error, words never arrived")
        # Only the columns a request sampled are written (a chunked-prefill
        # request samples none).
        written = torch.arange(WIDTH, device=device) < ns_r[:, None]
        pairs = {
            "sampled": (smp_r[written], smp[written]),
            "num_sampled": (ns_r, ns),
            "num_rejected": (nr_r, nr),
            "drafted": (drafted_r, drafted),
            "verified": (verified_r, verified),
            **{f"post_update.{k}": (st_ref[k], st[k]) for k in st_ref},
        }
        mismatches += [
            f"{tag_name}: {name}"
            for name, (want, got) in pairs.items()
            if not torch.equal(want, got)
        ]

    # Every rank must reach the collectives below, so assert only after them.
    failed = torch.tensor([len(mismatches)], dtype=torch.int64, device=device)
    dist.all_reduce(failed, group=tp_group.device_group)
    dist.barrier(group=tp_group.cpu_group)
    head.close()
    assert not mismatches, mismatches
    assert not int(failed), "a peer rank differs from the stock tail"
    # a run without accepted drafts would not have reached the verify's loop
    assert accepted > 0


def _head_worker(monkeypatch, tp_size, pp_size, rank, port):
    from vllm.distributed.parallel_state import get_tp_group

    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        _check_head(rank, get_tp_group(), device)


@ray.remote(num_gpus=1, max_calls=1)
def _merged_head(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    _head_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port)


@pytest.mark.skipif(not _on_cdna4(), reason="the mono kernels target CDNA4")
def test_merged_head_tail_matches_stock_tail(monkeypatch: pytest.MonkeyPatch):
    if torch.accelerator.device_count() < TP:
        pytest.skip(f"needs {TP} GPUs")
    multi_process_parallel(monkeypatch, TP, 1, _merged_head)
