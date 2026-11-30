# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frames the engine sends to the activation monitor scorer.

Each frame is a two-part ZeroMQ message: a msgpack header and a payload, which
is empty except for `Rows`. Frames of one request arrive in order on one
socket. `request_id` is the engine's unique ID; `rid` is the ID the client
sees, which the children of a parallel-sampling request share.
"""

import msgspec

FRAME_VERSION = 1


class Start(msgspec.Struct, tag="start", tag_field="kind", kw_only=True):
    request_id: str
    rid: str
    engine_id: str
    probe_digest: str
    prompt_len: int
    v: int = FRAME_VERSION


class Rows(msgspec.Struct, tag="rows", tag_field="kind", kw_only=True):
    """`n` rows of `width` features for positions `token_start` onward; the
    payload holds `n * width` values of `dtype`."""

    request_id: str
    probe: str
    token_start: int
    n: int
    width: int
    dtype: str
    v: int = FRAME_VERSION


class Finish(msgspec.Struct, tag="finish", tag_field="kind", kw_only=True):
    request_id: str
    status: str
    num_positions: int
    output_len: int
    v: int = FRAME_VERSION


class Trim(msgspec.Struct, tag="trim", tag_field="kind", kw_only=True):
    """The frontend returned only `output_len` output tokens of a finished
    request: it matched a stop string before the tokens the engine finished
    on."""

    request_id: str
    output_len: int
    v: int = FRAME_VERSION


class Gap(msgspec.Struct, tag="gap", tag_field="kind", kw_only=True):
    """Rows from `start` on were dropped; the request cannot be scored past
    it."""

    request_id: str
    start: int = msgspec.field(name="from")
    v: int = FRAME_VERSION


Frame = Start | Rows | Finish | Trim | Gap

encode = msgspec.msgpack.Encoder().encode
decode = msgspec.msgpack.Decoder(Frame).decode
