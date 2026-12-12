# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configure peer sharing."""

from typing import Any


def validate_options(options: dict[str, Any]) -> None:
    if options:
        raise ValueError(
            "PeerL1Connector does not support the following options: "
            f"{', '.join(sorted(options))}."
        )
