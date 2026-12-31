# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from .types import (
    DotConfig,
    Iu4Config,
    Iu4LdsConfig,
    Iu8KSplitConfig,
    Iu8WeightLdsConfig,
    OnePassW4A16Config,
    PersistentPanelConfig,
    PrefetchActivationLdsConfig,
    RegisterSplitConfig,
    W4A16WmmaConfig,
    WmmaConfig,
)


def run(config, x, prepared, peak, *, is_strix):
    if type(config) is W4A16WmmaConfig:
        from .w4a16.wmma import w4a16_wmma

        return w4a16_wmma(x, *prepared, config=config, is_strix=is_strix)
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
    if type(config) is PersistentPanelConfig:
        from .w4a8.persistent_panel import w4a8_persistent_panel

        return w4a8_persistent_panel(*acts, *prepared, config=config)
    if type(config) is Iu4LdsConfig:
        from .w4a8.iu4_lds import w4a8_iu4_lds as launch
    elif type(config) is PrefetchActivationLdsConfig:
        from .w4a8.prefetch import w4a8_prefetch as launch
    elif type(config) is RegisterSplitConfig:
        from .w4a8.register_split import w4a8_register_split as launch
    elif type(config) is Iu8WeightLdsConfig:
        from .w4a8.weight_lds import w4a8_weight_lds as launch
    elif type(config) is Iu4Config:
        from .w4a8.iu4 import w4a8_iu4 as launch
    else:
        raise TypeError(type(config))
    return launch(*acts, *prepared, config)
