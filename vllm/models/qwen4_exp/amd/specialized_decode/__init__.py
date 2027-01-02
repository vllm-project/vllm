# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp specialized decode on MI355X and MI350P (`--monokernel`).

Two implementations live here:
- `wide` (Qwen3.8-Flash-Next): `hooks` holds the model's entry points,
  `runtime` the refusals, step plan, and executor, and `wide` the persistent
  kernels for decode steps of 1 to 192 rows at TP2 and 1 to 64 at TP1
  (MI350P: TP1, 1 to 128).
- `mono` (TP1, Qwen4-35B-A3B): GDN decoder layers (and optional full mode /
  MTP drafter) as persistent FlyDSL launches, bound to vLLM by `runtime.mono`.

See `README.md`."""
