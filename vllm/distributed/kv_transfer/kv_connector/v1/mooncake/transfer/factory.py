# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import EngineKind
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
    TransferBackend,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.te import (
    TransferEngineBackend,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.tent import (
    DEFAULT_TRANSFER_TIMEOUT_S,
    TentTransferBackend,
)
from vllm.logger import init_logger

logger = init_logger(__name__)

# Mooncake reads these inside the Transfer Engine constructor.
_TENT_ENV_VARS = ("MC_USE_TENT", "MC_USE_TEV1")
_DISABLED_VALUES = ("0", "false", "off", "no")

TE: Final = "te"
TENT: Final = "tent"
_TRANSFER_ENGINES = (TE, TENT)


@dataclass(frozen=True, slots=True)
class EngineSelection:
    sources: tuple[tuple[str, EngineKind], ...]

    @property
    def engine(self) -> EngineKind:
        return self.sources[-1][1]


def resolve_transfer_engine(
    extra_config: Mapping[str, Any],
    environ: Mapping[str, str] | None = None,
) -> str:
    return resolve_transfer_engine_with_sources(extra_config, environ).engine


def resolve_transfer_engine_with_sources(
    extra_config: Mapping[str, Any],
    environ: Mapping[str, str] | None = None,
) -> EngineSelection:
    """Picks the engine from the connector config.

    Mooncake's own environment switch is honoured, and a config that contradicts
    it is an error rather than a silent preference for one of them.
    """
    env = os.environ if environ is None else environ
    requested = extra_config.get("transfer_engine")
    enabled = [
        name
        for name in _TENT_ENV_VARS
        if (value := env.get(name)) is not None
        and value.lower() not in _DISABLED_VALUES
    ]
    if requested is not None and requested not in _TRANSFER_ENGINES:
        raise RuntimeError(
            f"transfer_engine must be one of {list(_TRANSFER_ENGINES)}, "
            f"got {requested!r}."
        )
    if enabled and requested == TE:
        raise RuntimeError(
            "MC_USE_TENT or MC_USE_TEV1 asks Mooncake for its TENT implementation "
            f"while transfer_engine is {requested!r}; unset the variable or set "
            "transfer_engine to 'tent'."
        )
    sources: list[tuple[str, EngineKind]] = [("connector_default", TE)]
    if requested is not None:
        sources.append(("kv_connector_extra_config", requested))
    sources.extend((name, TENT) for name in enabled)
    return EngineSelection(tuple(sources))


def _load_transfer_engine() -> type | None:
    """Import the classic engine only when the TE backend is selected.

    The TENT module and the engine bundled with older Mooncake releases link
    different asio builds, so loading the classic engine on a TENT worker can
    make `import tent` fail with an undefined symbol.
    """
    try:
        from mooncake.engine import TransferEngine
    except ImportError:
        logger.warning(
            "Please install mooncake by following the instructions at "
            "https://github.com/kvcache-ai/Mooncake/blob/main/doc/en/build.md "
            "to run VLLM with MooncakeTransferEngine."
        )
        return None
    return TransferEngine


def shared_engine_for(backend: TransferBackend) -> Any | None:
    """Return the underlying classic TransferEngine when shareable, else None."""
    return backend.engine if isinstance(backend, TransferEngineBackend) else None


def create_transfer_backend(
    kind: str,
    *,
    engine_cls: Callable[[], Any] | None,
    hostname: str,
    protocol: str,
    device_name: str,
    transfer_timeout_s: float | None = None,
    overrides: Mapping[str, Any] | None = None,
    protocol_explicit: bool = False,
) -> TransferBackend:
    if kind == TE:
        if engine_cls is None:
            raise RuntimeError(
                "Mooncake is not available on this worker, so transfer_engine="
                "'te' cannot run; install Mooncake or select "
                "transfer_engine='tent'."
            )
        return TransferEngineBackend(
            engine_cls=engine_cls,
            hostname=hostname,
            protocol=protocol,
            device_name=device_name,
        )
    return TentTransferBackend(
        hostname=hostname,
        protocol=protocol,
        device_name=device_name,
        transfer_timeout_s=DEFAULT_TRANSFER_TIMEOUT_S
        if transfer_timeout_s is None
        else transfer_timeout_s,
        overrides=overrides,
        protocol_explicit=protocol_explicit,
    )
