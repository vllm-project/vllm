# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from .types import (
    DecodeDotConfig,
    DecodeWmmaConfig,
    StagedConfig,
    StreamConfig,
    W4A16Config,
    WeightLdsConfig,
)


def run(config, x, prepared, peak=None):
    qw, ws, off = prepared
    if type(config) is W4A16Config:
        from .w4a16.wmma import w4a16

        return w4a16(x, qw, ws, off)
    from .w4a8.quantize import act_quant

    if peak is None:
        qx, xs, sx = act_quant(x)
    else:
        from ..rdna3.w4a8.quantize import act_quant as quant_from_peak

        qx, xs, sx = quant_from_peak(x, peak=peak)

    if type(config) is DecodeDotConfig:
        from .w4a8.decode_dot import w4a8_decode_dot as launch
    elif type(config) is DecodeWmmaConfig:
        from .w4a8.decode_wmma import w4a8_decode_wmma as launch
    elif type(config) is WeightLdsConfig:
        from .w4a8.weight_lds import w4a8_weight_lds as launch
    elif type(config) is StagedConfig:
        from .w4a8.staged import w4a8_staged as launch
    elif type(config) is StreamConfig:
        from .w4a8.stream import w4a8_stream as launch
    else:
        raise ValueError(f"Unsupported RDNA4 schedule {config}")

    out = x.new_empty((x.shape[0], ws.shape[0]))
    launch(qx, xs, sx, qw, ws, off, out, config)
    return out
