# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Record greedy chain drafts for offline tree-acceptance analysis.

In eager mode, set Q38_TREE_LOG to an output prefix and use the dense draft head.
Each draft step saves eight candidates. Each verify step appends one record per
request with these fields:

- req, root_pos: request-state index and position of the last sampled token.
- num_sampled: number of accepted drafts plus one.
- sampled [K+1]: accepted draft tokens followed by the target's bonus token.
- drafts [K]: the verified chain, with the top candidate at each draft step.
- topk, topp [K, 8]: candidate IDs and softmax probabilities at each step.
  Row d predicts the token at root_pos + d + 1.

The drafts at each depth depend only on the preceding tokens. A K=7 run exposes
acceptance for chains and spine-with-sibling-leaves trees up to depth seven.
The logger writes a NumPy object array every 256 records and again at process
exit, and appends the process ID to the filename. Load it with
np.load(..., allow_pickle=True).
"""

import atexit
import os

import numpy as np
import torch

TREE_LOG = os.environ.get("Q38_TREE_LOG", "")
TOPK = 8
_records: list = []


def log_draft_topk(
    spec, logits: torch.Tensor, idx_mapping: torch.Tensor, draft_step
) -> None:
    if torch.cuda.is_current_stream_capturing():
        return
    buf = getattr(spec, "_q38_topk", None)
    if buf is None:
        buf = spec._q38_topk = torch.full(
            (spec.max_num_reqs, spec.num_speculative_steps, TOPK),
            -1,
            dtype=torch.int64,
            device=logits.device,
        )
        spec._q38_topp = torch.zeros(
            (spec.max_num_reqs, spec.num_speculative_steps, TOPK),
            dtype=torch.float32,
            device=logits.device,
        )
    rows = idx_mapping[: logits.shape[0]]
    keep = rows >= 0
    lg = logits[keep].float()
    top = lg.topk(TOPK, dim=-1)
    step = int(draft_step)
    buf[rows[keep], step] = top.indices
    spec._q38_topp[rows[keep], step] = (
        top.values - torch.logsumexp(lg, dim=-1, keepdim=True)
    ).exp()


def log_verify(runner, input_batch, out) -> None:
    topk = getattr(runner.speculator, "_q38_topk", None)
    if topk is None or out is None or torch.cuda.is_current_stream_capturing():
        return
    n = input_batch.num_reqs
    idx = input_batch.idx_mapping[:n]
    _records.append(
        dict(
            req=idx.cpu(),
            root_pos=input_batch.positions[
                input_batch.query_start_loc[:n].long()
            ].cpu(),
            num_sampled=out.num_sampled[:n].cpu(),
            sampled=out.sampled_token_ids[:n].cpu(),
            drafts=runner.req_states.draft_tokens[idx].cpu(),
            topk=topk[idx].cpu(),
            topp=runner.speculator._q38_topp[idx].cpu(),
        )
    )
    if len(_records) % 256 == 0:  # the engine core may not exit cleanly
        _save()


def _save() -> None:
    if TREE_LOG and _records:
        recs = np.array(
            [{k: v.numpy() for k, v in rec.items()} for rec in _records], dtype=object
        )
        np.save(f"{TREE_LOG}.{os.getpid()}.npy", recs, allow_pickle=True)


if TREE_LOG:
    atexit.register(_save)
