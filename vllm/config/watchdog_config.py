# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pydantic import Field

from vllm.config.utils import config

_DEFAULT_TIMEOUT = 300
_DEFAULT_CHECK_INTERVAL = 10


@config
class WatchdogConfig:
    """Configuration for the stack-dump watchdog.

    The watchdog runs a background thread that periodically checks whether the
    main thread has fed it in time. On timeout, it dumps all thread stacks to a
    file if a dump directory is configured. Fatal timeouts write to stderr when
    no dump directory is configured.
    """

    timeout: int = Field(default=_DEFAULT_TIMEOUT, gt=0)
    """Timeout in seconds after which the watchdog considers the process to be
    stuck and dumps stack traces. Must be greater than 0."""

    check_interval: int = Field(default=_DEFAULT_CHECK_INTERVAL, gt=0)
    """Interval in seconds at which the watchdog checks for feed timeouts."""

    dump_dir: str = ""
    """Directory to save stack dump files. If empty, fatal timeout diagnostics
    go to stderr."""

    abort_on_timeout: bool = False
    """If True, terminate the stalled process after dumping its stacks. The
    watchdog is disabled only when `dump_dir` is empty and this flag is False."""
