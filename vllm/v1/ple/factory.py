# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch

from vllm.utils.import_utils import resolve_obj_by_qualname

from .adapter import PLEModelAdapter
from .connector import PLEConnector
from .local import LocalPLEProvider
from .provider import PLEProvider
from .types import PLETableSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def create_provider(
    backend: str,
    *,
    table: PLETableSpec,
    load_table: Callable[[], torch.Tensor],
    options: dict[str, Any],
) -> PLEProvider:
    """Construct a built-in provider or an importable provider factory.

    Factories accept the same three keyword arguments. Remote backends need
    not call load_table, so table bytes are never materialized by common code.
    """
    if backend == "local":
        return LocalPLEProvider(load_table(), **options)
    factory = resolve_obj_by_qualname(backend)
    return factory(table=table, load_table=load_table, options=dict(options))


def create_ple_connector(config: "VllmConfig") -> PLEConnector:
    from vllm.model_executor.model_loader.utils import get_model_cls

    model = config.model_config
    engram = config.engram_config
    assert model is not None and engram is not None and engram.prefill_ple_enabled
    model_cls = get_model_cls(model)
    if not issubclass(model_cls, PLEModelAdapter):
        raise ValueError(f"{model_cls.__name__} does not implement PLEModelAdapter")
    lookup = model_cls.build_ple_lookup(config)
    backend = engram.prefill_ple_provider or "local"
    options = dict(engram.prefill_ple_provider_options)
    if backend == "local":
        options.setdefault("pool_bytes", engram.prefill_ple_pool_bytes or 512 * 1024**2)
    provider = create_provider(
        backend, table=lookup.table, load_table=lookup.load_table, options=options
    )
    try:
        return PLEConnector(
            provider,
            lookup.row_ids,
            rows_per_token=lookup.rows_per_token,
            row_bytes=lookup.table.row_bytes,
            dtype=lookup.table.dtype,
            row_format=lookup.table.row_format,
            max_preparations=engram.prefill_ple_max_preparations,
            num_workers=config.parallel_config.world_size,
            timeout=engram.prefill_ple_timeout,
        )
    except BaseException:
        provider.close()
        raise
