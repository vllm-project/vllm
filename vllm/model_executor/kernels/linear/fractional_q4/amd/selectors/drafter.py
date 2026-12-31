# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from ..rdna3.types import OnePassW4A16Config
from ..types import GROUP


def _pick_kw(n: int, k: int) -> int:
    """Fixed K-split wave count depending ONLY on `(N, K)` — never on `M`.

    Keeping `KW` strictly independent of `M` guarantees identical FP32 group
    accumulation and reduction order across `M = 1, 2, 4, 8, 16, 32`.
    """
    groups = k // GROUP
    if groups == 130:  # fc K=33280
        return 5
    if groups == 78:  # down TP1 K=19968
        return 6
    if groups == 39:  # down TP2 K=9984
        return 3
    if groups == 26:  # qkv, ctx_kv, gate_up K=6656
        return 1 if n >= 19968 else 2
    if groups in (16, 8):  # o TP1 K=4096, o TP2 K=2048
        return 4
    for cand in (6, 5, 4, 3, 2):
        if groups % cand == 0 and n < 19968:
            return cand
    return 1


def pick_w4a16_config(m: int, n: int, k: int) -> OnePassW4A16Config:
    """Choose `(waves_m, waves_n, kw, w_hint)` for 1-pass W4A16 linear."""
    kw = _pick_kw(n, k)
    strips = n // 32
    waves_m = 2 if m > 16 else 1
    if waves_m == 1:
        if kw == 1 and strips % 4 == 0:
            waves_n = 4
        elif kw <= 4 and strips % 2 == 0 and strips >= 128:
            waves_n = 2
        else:
            waves_n = 1
    else:
        if kw == 1 and strips % 2 == 0 or kw <= 2 and strips % 2 == 0 and strips >= 128:
            waves_n = 2
        else:
            waves_n = 1
    return OnePassW4A16Config(waves_m=waves_m, waves_n=waves_n, kw=kw, w_hint=0)
