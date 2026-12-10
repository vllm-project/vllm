# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Process settings and optional draft hidden-state capture for Qwen4Exp MTP."""

import atexit
import os

import torch

_Q38_MTP_NORM = os.environ.get("Q38_MTP_NORM", "0") == "1"
# The sparse draft head uses local argmax. Calibration captures its input states.
_Q38_SPH = os.environ.get("Q38_SPH", "0") == "1"
_Q38_DUMP_DRAFT_H = os.environ.get("Q38_DUMP_DRAFT_H", "")
_q38_dump = {"buf": [], "rows": 0, "part": 0}


def _q38_dump_flush():
    if not _q38_dump["buf"]:
        return
    h = torch.cat([x for x, _ in _q38_dump["buf"]]).cpu()
    tok = torch.cat([t for _, t in _q38_dump["buf"]]).cpu()
    os.makedirs(_Q38_DUMP_DRAFT_H, exist_ok=True)
    torch.save(
        {"h": h, "tok": tok},
        os.path.join(
            _Q38_DUMP_DRAFT_H, f"part_{os.getpid()}_{_q38_dump['part']:05d}.pt"
        ),
    )
    _q38_dump.update(buf=[], rows=0, part=_q38_dump["part"] + 1)


def _q38_dump_draft(hidden_states, logits):
    _q38_dump["buf"].append(
        (
            hidden_states.detach().to(torch.bfloat16).clone(),
            logits.argmax(dim=-1).to(torch.int32),
        )
    )
    _q38_dump["rows"] += hidden_states.shape[0]
    if _q38_dump["rows"] >= 4096:
        _q38_dump_flush()


if _Q38_DUMP_DRAFT_H:
    atexit.register(_q38_dump_flush)

# Megabytes of leading LM-head rows to prefetch during a single-request MTP step.
_Q38_LMH_MB = float(os.environ.get("Q38_LMH_WARM_MB", "0"))
