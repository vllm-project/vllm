# SPDX-License-Identifier: Apache-2.0
"""Flags of the SOL FSS / MLA-T served forms and their exactness check.

Each flag is read from the environment, else from ``DEFAULTS`` (bench overlays edit DEFAULTS so
that an A/B needs no environment plumbing; served renders set the environment).
  K31DSC_FSS_SCORE  "1": MXFP4 DCP scorer = fss.FssScore served form (bitwise logits).
  K31DSC_MLAT       "sdb" (bitwise) | "sdb,lazy" (NOT bitwise): sparse_mla_ts_mlat knobs.
  K31DSC_FM_CHECK   a path prefix: every flagged call also runs the stock kernel into scratch and
                    accumulates mismatches on device (eager and CUDA-graph replays counted
                    separately); written as JSON to <prefix>.<pid>.json at exit.
"""

import atexit
import json
import os

import torch

DEFAULTS = {"K31DSC_FSS_SCORE": "0", "K31DSC_MLAT": "", "K31DSC_FM_CHECK": ""}


def flag(name: str) -> str:
    return os.environ.get(name, DEFAULTS[name])


CHECK = flag("K31DSC_FM_CHECK")
_ACC: dict = {}


def _acc(name, device):
    mode = "graph" if torch.cuda.is_current_stream_capturing() else "eager"
    key = f"{name}.{mode}.dev{torch.device(device).index}"
    if key not in _ACC:
        # calls, mismatching elements, compared elements | max abs diff, sum sq diff, sum sq ref
        _ACC[key] = (torch.zeros(3, dtype=torch.int64, device=device),
                     torch.zeros(3, dtype=torch.float64, device=device))
    return _ACC[key]


def compare(name, got, ref, as_float=None):
    """Accumulate ``got`` vs ``ref`` (same shape) on device; capturable. ``as_float``: a dtype to
    view both as for the error statistics (bit compare always on the raw elements)."""
    ints, flts = _acc(name, got.device)
    ints[0] += 1
    ints[1] += (got != ref).sum()
    ints[2] += got.numel()
    if as_float is not None:
        g = got.view(as_float).double() if got.dtype != as_float else got.double()
        r = ref.view(as_float).double() if ref.dtype != as_float else ref.double()
        d = (g - r).nan_to_num(0.0, 0.0, 0.0)
        flts[0] = torch.maximum(flts[0], d.abs().max())
        flts[1] += (d * d).sum()
        flts[2] += (r.nan_to_num(0.0, 0.0, 0.0) ** 2).sum()


def _dump():
    if not CHECK or not _ACC:
        return
    try:
        torch.cuda.synchronize()
        out = {}
        for k, (ints, flts) in _ACC.items():
            i, f = ints.tolist(), flts.tolist()
            out[k] = dict(calls=i[0], mismatch=i[1], compared=i[2], max_abs=f[0],
                          rel_rms=(f[1] / f[2]) ** 0.5 if f[2] > 0 else None)
        with open(f"{CHECK}.{os.getpid()}.json", "w") as fh:
            json.dump(out, fh, indent=1)
    except Exception as e:  # noqa: BLE001 - diagnostics only
        print(f"fm_check dump failed: {e}", flush=True)


if CHECK:
    atexit.register(_dump)
