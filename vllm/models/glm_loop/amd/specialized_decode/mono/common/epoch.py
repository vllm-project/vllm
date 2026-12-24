# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The wait of a launch on its own mailboxes."""

from vllm.models.glm_loop.amd.specialized_decode.mono.common.sync import _spin


def spin_until(load, pending):
    """Poll `load()`, sleeping between, until `pending` clears; return the value."""
    return _spin(load, pending)
