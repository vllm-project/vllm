# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from .types import (
    BurstM16Config,
    BurstM32Config,
    DotConfig,
    Iu4Config,
    Iu4LdsConfig,
    Iu8KSplitConfig,
    MultiWaveConfig,
    OnePassW4A16Config,
    PersistentPanelConfig,
    PrefetchActivationLdsConfig,
    PrefillConfig,
    PrefillWeightLdsConfig,
    RegisterSplitConfig,
    TiledM16Config,
    TiledM32Config,
    UnpackedLdsConfig,
    WmmaConfig,
)


def run(config, x, prepared, peak, *, is_strix):
    if type(config) in (BurstM16Config, BurstM32Config):
        from .w4a16.burst import launch_burst

        return launch_burst(x, *prepared, config=config)

    if type(config) is OnePassW4A16Config:
        from .w4a16.one_pass import w4a16_onepass

        return w4a16_onepass(
            x,
            *prepared,
            is_strix=is_strix,
            config=config,
        )
    if type(config) in (TiledM16Config, TiledM32Config, MultiWaveConfig):
        from .w4a16.tiled import launch_tiled

        return launch_tiled(
            x,
            *prepared,
            is_strix=is_strix,
            config=config,
        )

    if type(config) is WmmaConfig and config.bits == 16:
        from .w4a16.group_sums import group_sums

        x = x.as_strided(x.shape, (x.shape[1], 1))
        sums = group_sums(x)
        acts = (x, sums, sums)
    else:
        from .w4a8.quantize import act_quant

        acts = act_quant(x, peak=peak)
    if type(config) is DotConfig:
        from .w4a8.dot import dot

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
        from .w4a8.iu8 import iu8_w4a8

        return iu8_w4a8(*acts, *prepared, config=config)
    if type(config) is PersistentPanelConfig:
        from .w4a8.persistent_panel import launch_persistent_panel

        return launch_persistent_panel(*acts, *prepared, config=config)
    if type(config) is Iu4LdsConfig:
        from .w4a8.iu4_lds import launch

        return launch(*acts, *prepared, config)
    if type(config) is PrefillConfig:
        from .w4a8.prefill import w4a8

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
        from .w4a8.prefetch import launch
    elif type(config) is RegisterSplitConfig:
        from .w4a8.register_split import launch
    elif type(config) is UnpackedLdsConfig:
        from .w4a8.unpacked_lds import launch
    elif type(config) is Iu4Config:
        from .w4a8.iu4 import launch
    else:
        raise TypeError(type(config))
    return launch(*acts, *prepared, config)
