# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from .types import (
    DotConfig,
    DrafterM16Config,
    DrafterM32Config,
    DrafterMidMConfig,
    Gfx11V3AbIu4Config,
    Gfx11V3StreamConfig,
    Iu8KSplitConfig,
    PrefetchActivationLdsConfig,
    PrefillConfig,
    PrefillWeightLdsConfig,
    StrixDrafterM16Config,
    StrixDrafterM32Config,
    W4A16Schedule,
    WmmaConfig,
    XtxIu4Config,
    XtxRegSplitConfig,
    XtxUnpackedLdsConfig,
)


def run(config, x, prepared, peak, *, is_strix):
    from .act_quant import act_quant, group_sums

    if type(config) in (StrixDrafterM16Config, StrixDrafterM32Config):
        from .w4a16_drafter import w4a16_drafter_v2

        return w4a16_drafter_v2(x, *prepared, config=config)

    if type(config) is W4A16Schedule:
        from .w4a16_onepass import w4a16_onepass

        return w4a16_onepass(
            x,
            *prepared,
            is_strix=is_strix,
            config=config,
        )
    if type(config) in (DrafterM16Config, DrafterM32Config, DrafterMidMConfig):
        from .w4a16_v3 import w4a16_drafter_v3

        return w4a16_drafter_v3(
            x,
            *prepared,
            is_strix=is_strix,
            config=config,
        )

    if type(config) is WmmaConfig and config.bits == 16:
        x = x.as_strided(x.shape, (x.shape[1], 1))
        sums = group_sums(x)
        acts = (x, sums, sums)
    else:
        acts = act_quant(x, peak=peak)
    if type(config) is DotConfig:
        from .w4a8_dot import dot

        return dot(*acts, *prepared, config.rows, config.split, config.lds_cap_kb)
    if type(config) is WmmaConfig:
        from .wmma import wmma

        return wmma(
            *acts,
            *prepared,
            config.tiles_m,
            config.split,
            config.waves_n,
            config.stage_k,
            config.lds_cap_kb,
        )

    if type(config) in (Iu8KSplitConfig, PrefillWeightLdsConfig):
        from .w4a8_iu8 import iu8_w4a8

        return iu8_w4a8(*acts, *prepared, config=config)
    if type(config) is Gfx11V3StreamConfig:
        from .w4a8_npanel import gfx11_v3_w4a8

        return gfx11_v3_w4a8(*acts, *prepared, config=config)
    if type(config) is Gfx11V3AbIu4Config:
        from .xtx_ab_iu4 import launch

        return launch(*acts, *prepared, config)
    if type(config) is PrefillConfig:
        from .w4a8_prefill import w4a8

        return w4a8(
            *acts,
            *prepared,
            tiles_m=config.tiles_m,
            waves_n=config.waves_n,
            lead=config.lead,
            ends=(x.shape[1] // 256 - 1,) if config.single_segment else None,
            extra_smem=config.extra_smem,
        )
    if type(config) is PrefetchActivationLdsConfig:
        from .w4a8_prefetch import launch
    elif type(config) is XtxRegSplitConfig:
        from .xtx_reg_split import launch
    elif type(config) is XtxUnpackedLdsConfig:
        from .xtx_unpacked_lds import launch
    elif type(config) is XtxIu4Config:
        from .xtx_iu4 import launch
    else:
        raise TypeError(type(config))
    return launch(*acts, *prepared, config)
