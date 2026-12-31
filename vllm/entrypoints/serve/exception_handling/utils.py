# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from http.client import responses

import regex as re


def status_phrase(status_code: int) -> str:
    """Return the HTTP reason phrase for status_code.

    Unlike HTTPStatus(status_code).phrase, this tolerates non-standard codes
    accepted by Starlette HTTPException and GracefulHTTPError.
    """
    return responses.get(status_code, "Error")


def sanitize_message(message: str) -> str:
    """Strip memory addresses, tracebacks, and file paths from error messages."""
    message = re.sub(r" at 0x[0-9a-fA-F]+>", ">", message)
    message = re.sub(r'\n?\s*File "[^"]+", line \d+, in \S+(\n\s+.*)?', "", message)
    message = re.sub(
        r"/(?:home|usr|opt|var|tmp|root|lib|mnt|srv)(?:/[\w.\-]+)+", "<path>", message
    )
    if "." in message:
        message = re.sub(r"(?>/[\w\-]+)+/[\w\-]+\.\w+", "<path>", message)
    return message.strip()
