# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Order the current compute stream after an offload transfer event."""

import torch


def wait_for_event_on_compute_stream(event: torch.Event) -> None:
    """Make the current compute stream wait until `event` completes."""
    torch.accelerator.current_stream().wait_event(event)
