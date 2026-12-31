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
    if type(config) is BurstM16Config:
        from .w4a16.burst_m16_k256 import w4a16_burst_m16_k256

        return w4a16_burst_m16_k256(x, *prepared, config=config)
    if type(config) is BurstM32Config:
        from .w4a16.burst_m32_k128 import w4a16_burst_m32_k128

        return w4a16_burst_m32_k128(x, *prepared, config=config)
    if type(config) is TiledM16Config:
        from .w4a16.weight_fifo_m16_k256 import w4a16_weight_fifo_m16_k256

        return w4a16_weight_fifo_m16_k256(
            x, *prepared, config=config, is_strix=is_strix
        )
    if type(config) is TiledM32Config:
        from .w4a16.weight_fifo_m32_k128 import w4a16_weight_fifo_m32_k128

        return w4a16_weight_fifo_m32_k128(
            x, *prepared, config=config, is_strix=is_strix
        )
    if type(config) is MultiWaveConfig:
        from .w4a16.weight_fifo_multi_wave_k64 import w4a16_weight_fifo_multi_wave_k64

        return w4a16_weight_fifo_multi_wave_k64(
            x, *prepared, config=config, is_strix=is_strix
        )
    if type(config) is OnePassW4A16Config:
        from .w4a16.one_pass import w4a16_one_pass

        return w4a16_one_pass(x, *prepared, config=config, is_strix=is_strix)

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

    if type(config) is Iu8KSplitConfig:
        from .w4a8.split_k import w4a8_split_k

        return w4a8_split_k(*acts, *prepared, config=config)
    if type(config) is PrefillWeightLdsConfig:
        from .w4a8.weight_lds import w4a8_weight_lds

        return w4a8_weight_lds(*acts, *prepared, config=config)
    if type(config) is PersistentPanelConfig:
        from .w4a8.persistent_panel import w4a8_persistent_panel

        return w4a8_persistent_panel(*acts, *prepared, config=config)
    if type(config) is PrefillConfig:
        from .w4a8.prefill import w4a8_prefill

        return w4a8_prefill(
            *acts,
            *prepared,
            tiles_m=config.tiles_m,
            waves_n=config.waves_n,
            lead=config.lead,
            ends=(x.shape[1] // 256 - 1,) if config.single_segment else None,
            extra_smem=config.extra_smem,
        )
    if type(config) is Iu4LdsConfig:
        from .w4a8.iu4_lds import w4a8_iu4_lds as launch
    elif type(config) is PrefetchActivationLdsConfig:
        from .w4a8.prefetch import w4a8_prefetch as launch
    elif type(config) is RegisterSplitConfig:
        from .w4a8.register_split import w4a8_register_split as launch
    elif type(config) is UnpackedLdsConfig:
        from .w4a8.unpacked_lds import w4a8_unpacked_lds as launch
    elif type(config) is Iu4Config:
        from .w4a8.iu4 import w4a8_iu4 as launch
    else:
        raise TypeError(type(config))
    return launch(*acts, *prepared, config)
