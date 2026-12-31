# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from .types import (
    DecodeDotConfig,
    DecodeLdsConfig,
    DecodeRegConfig,
    StagedConfig,
    StagedV2Config,
    StreamConfig,
    W4A16Config,
)


def run(config, x, prepared, peak=None):
    import torch

    qw, ws, off = prepared
    if type(config) is W4A16Config:
        from .w4a16 import w4a16

        return w4a16(x, qw, ws, off)
    from .act_quant import act_quant

    if peak is None:
        qx, xs, sx = act_quant(x)
    else:
        from ..rdna3.act_quant import act_quant as quant_from_peak

        qx, xs, sx = quant_from_peak(x, peak=peak)
    m, k = x.shape
    n = ws.shape[0]
    out = x.new_empty((m, n))
    stream = torch.cuda.current_stream()
    flat = out.view(-1)
    if type(config) in (StagedV2Config, DecodeRegConfig, DecodeLdsConfig):
        flat = flat.view(torch.int32)
    args = (
        qx.view(-1).view(torch.int32),
        xs,
        sx.view(-1),
        qw.view(-1).view(torch.int32),
        ws.view(-1),
        off.view(-1),
        flat,
        m,
        n,
    )
    if type(config) in (DecodeDotConfig, DecodeLdsConfig, DecodeRegConfig):
        if type(config) is DecodeDotConfig:
            from .decode_dot import _build_m1_dot4 as build
        elif type(config) is DecodeLdsConfig:
            from .decode_lds import _build_m16_lds_x as build
        else:
            from .decode_reg import _build_m16_reg as build
        build(x.device, k, config)(*args, -(-n // config.bn), stream)
    elif type(config) is StagedV2Config:
        from .staged_v2 import _build_staged_v2

        _build_staged_v2(x.device, k, config)(
            *args, -(-m // config.bm), -(-n // config.bn), stream
        )
    elif type(config) is StagedConfig:
        from .staged import _build_staged

        columns = 16 * config.tiles
        _build_staged(
            x.device,
            k,
            config.tiles,
            config.rows,
            config.bands,
            config.wave_tiles,
            config.hint,
            config.double_buffer,
            n % columns != 0,
        )(*args, -(-m // config.rows), -(-n // columns), stream)
    elif type(config) is StreamConfig:
        from .stream import _build_stream

        _build_stream(
            x.device, k, config.rows, config.tiles, config.waves, config.hint
        )(*args, n // (16 * config.tiles), -(-m // config.rows), stream)
    else:
        raise ValueError(f"Unsupported RDNA4 schedule {config}")
    return out
