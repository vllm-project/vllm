# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 specialized decode on MI355X (gfx950), enabled by `--monokernel` or
`--additional-config '{"decode_backend": "latency_specialized"}'`."""

from .spec import DecodeConfig, specialized_decode_config

__all__ = ["DecodeConfig", "specialized_decode_config"]
