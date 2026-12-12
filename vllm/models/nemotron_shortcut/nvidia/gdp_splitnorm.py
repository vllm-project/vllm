# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP split-norm: the GDP prefill's head split in one
launch. `NemotronShortcutGDPMixer._split_heads(mixed_vkq, l2norm_qk=True)` makes
`value.contiguous()`, `l2norm_fwd(key.contiguous())` and
`l2norm_fwd(query.contiguous())`: three copies and two l2norm launches per GDP
layer and mixed step (host-bound). This kernel reads the conv output rows in
place and writes the same three contiguous tensors.

Bit-identity: each normalised row is computed with `l2norm_fwd_kernel2`'s
expression DAG (fp32 square, masked `where`, row `sum`, `rsqrt(sum + eps)`,
`x * rsqrt`, bf16 store) on a [32, 128] tile in the same register layout
(4 warps, 8 contiguous bf16 per thread, 16 lanes along the row), so every row
has the same reduction tree; which rows share a tile does not change a row's
result. The value rows are plain copies.
"""

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl

    @gluon.jit
    def _splitnorm_kernel(
        src,
        s_t,
        k_off,
        v_out,
        k_out,
        q_out,
        T,
        eps,
        NK: gl.constexpr,
        NQ: gl.constexpr,
        NV: gl.constexpr,
        L: gl.constexpr,
        LV: gl.constexpr,
        PDL: gl.constexpr = False,
    ):
        if PDL:
            # GDP prefill PDL (gdp_pdl.py): launched as a programmatic
            # dependent launch; wait for the producer before any access.
            gl.inline_asm_elementwise(
                "griddepcontrol.wait; // $0",
                "=r",
                [],
                dtype=gl.int32,
                is_pure=False,
                pack=1,
            )
            gl.inline_asm_elementwise(
                "griddepcontrol.launch_dependents; // $0",
                "=r",
                [],
                dtype=gl.int32,
                is_pure=False,
                pack=1,
            )
        pid = gl.program_id(0)
        sub = gl.program_id(1)
        if sub < NK + NQ:
            rows = pid * 32 + gl.arange(0, 32, layout=gl.SliceLayout(1, L))
            d = gl.arange(0, 128, layout=gl.SliceLayout(0, L))
            r2 = gl.expand_dims(rows, 1)
            d2 = gl.expand_dims(d, 0)
            xmask = r2 < T
            mask = xmask & (d2 < 128)
            xs = gl.load(
                src + r2.to(gl.int64) * s_t + (k_off + sub * 128) + d2,
                mask=mask,
                other=0.0,
            ).to(gl.float32)
            square = xs * xs
            square_sum = gl.expand_dims(gl.sum(gl.where(xmask, square, 0.0), 1), 1)
            y = xs * gl.rsqrt(square_sum + eps)
            if sub < NK:
                gl.store(
                    k_out + (r2.to(gl.int64) * NK + sub) * 128 + d2,
                    y.to(k_out.dtype.element_ty),
                    mask=mask,
                )
            else:
                gl.store(
                    q_out + (r2.to(gl.int64) * NQ + (sub - NK)) * 128 + d2,
                    y.to(q_out.dtype.element_ty),
                    mask=mask,
                )
        else:
            j = sub - NK - NQ
            vrows = pid * 32 + gl.arange(0, 32, layout=gl.SliceLayout(1, LV))
            vd = gl.arange(0, 64, layout=gl.SliceLayout(0, LV))
            vr2 = gl.expand_dims(vrows, 1)
            vd2 = gl.expand_dims(vd, 0)
            vmask = (vr2 < T) & (vd2 < 64)
            vx = gl.load(src + vr2.to(gl.int64) * s_t + j * 64 + vd2, mask=vmask)
            gl.store(v_out + (vr2.to(gl.int64) * NV + j) * 64 + vd2, vx, mask=vmask)

    # l2norm_fwd_kernel2's [32, 128] bf16 tile layout with 4 warps.
    L_NORM = gl.BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])
    L_COPY = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    HAVE_SPLITNORM = True
except Exception:  # noqa: BLE001
    HAVE_SPLITNORM = False
# Whether the kernel builds here: None until its first launch.
_BUILDS: list = [None]


def split_heads_l2norm(
    mixed_vkq: torch.Tensor,
    nv: int,
    nk: int,
    nq: int,
    eps: float = 1e-6,
    layout=None,
    pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """(value [T, nv, 64], key [T, nk, 128], query [T, nq, 128]) contiguous, key and
    query L2-normalised as l2norm_fwd does; None when the input does not qualify
    (the caller then takes the original path). `pdl`: launched as a PDL launch
    (gdp_pdl.py; the same arithmetic)."""
    T = mixed_vkq.size(0)
    width = nv * 64 + (nk + nq) * 128
    if not (
        HAVE_SPLITNORM
        and _BUILDS[0] is not False
        and T > 0
        and mixed_vkq.dim() == 2
        and mixed_vkq.size(1) == width
        and mixed_vkq.stride(1) == 1
        and mixed_vkq.stride(0) % 8 == 0
        and mixed_vkq.data_ptr() % 16 == 0
        and mixed_vkq.dtype in (torch.bfloat16, torch.float16)
    ):
        return None
    v = mixed_vkq.new_empty((T, nv, 64))
    k = mixed_vkq.new_empty((T, nk, 128))
    q = mixed_vkq.new_empty((T, nq, 128))
    # PDL is passed either way (a Gluon kernel; its default is not relied on).
    extra = {"PDL": True, "launch_pdl": True} if pdl else {"PDL": False}
    try:
        _splitnorm_kernel[(triton_cdiv(T, 32), nk + nq + nv)](
            mixed_vkq,
            mixed_vkq.stride(0),
            nv * 64,
            v,
            k,
            q,
            T,
            eps,
            NK=nk,
            NQ=nq,
            NV=nv,
            L=layout or L_NORM,
            LV=L_COPY,
            num_warps=4,
            **extra,
        )
    except Exception as e:
        # A Triton without the Gluon features the kernel uses fails to build it,
        # before anything is launched: keep the original path from now on.
        if _BUILDS[0]:
            raise
        _BUILDS[0] = False
        logger.warning("GDP split-norm unavailable: %r", e)
        return None
    _BUILDS[0] = True
    return v, k, q


def triton_cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b
