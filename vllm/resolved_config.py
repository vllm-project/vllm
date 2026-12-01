# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The fully resolved config as one JSON log line, built once the model is loaded.

Many settings are only resolved while the model is loaded (backends, fallbacks,
the draft model's config), so a dump of the arguments cannot show them."""

import dataclasses
import json
from enum import Enum
from typing import TYPE_CHECKING, Any

import regex as re
import torch.nn as nn

from vllm.entrypoints.common.startup import _SENSITIVE_ARG_FIELDS
from vllm.logger import init_logger
from vllm.model_inspection import LayerBackend, collect_layer_backends
from vllm.utils.func_utils import safely

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.worker_base import WorkerBase

logger = init_logger(__name__)

ModelBackends = list[dict[str, Any]]
# Keyed by "target" and "draft".
WorkerBackends = dict[str, ModelBackends]

# `hf_text_config` already covers `hf_config`, and `static_forward_context`
# holds the model's layers.
_HIDDEN_FIELDS = frozenset({"hf_config", "static_forward_context"})


def resolved_config_json(vllm_config: "VllmConfig", backends: WorkerBackends) -> str:
    """The config of one engine. A non-MoE DP rank runs as an independent
    engine, so it shows a DP size of 1."""
    model_config = vllm_config.model_config
    generation_config = {
        "source": model_config.get_generation_config_source(),
        "sampling_params": model_config.get_diff_sampling_param(),
    }
    config = {
        "vllm_config": vllm_config,
        "generation_config": generation_config,
        "backends": backends,
    }
    return json.dumps(config, default=_to_json, skipkeys=True)


def _to_json(value: Any) -> Any:
    """What `json.dumps()` writes for a value it cannot serialize itself."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = [f for f in dataclasses.fields(value) if _is_shown(f)]
        return {f.name: getattr(value, f.name) for f in fields}
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    if hasattr(value, "to_diff_dict"):  # transformers configs
        return value.to_diff_dict()
    # Memory addresses change on every start, which would add noise to diffs.
    return re.sub(r" at 0x[0-9a-f]+", "", repr(value))


def _is_shown(field: dataclasses.Field) -> bool:
    is_private = field.name.startswith("_")
    is_hidden = field.name in _HIDDEN_FIELDS | _SENSITIVE_ARG_FIELDS
    return field.repr and not is_private and not is_hidden


@safely(warning="Could not collect the backends of the model.", return_val={})
def worker_backends(worker: "WorkerBase") -> WorkerBackends:
    """What the loaded target and draft models resolved to. Runs in a worker.

    It must not raise: the executor stops reading the workers' responses at the
    first failure, and the next RPC would then read the ones left behind."""
    backends = {"target": model_backends(worker.get_model())}
    get_draft_model = getattr(worker, "get_draft_model", lambda: None)
    if (draft := get_draft_model()) is not None:
        backends["draft"] = model_backends(draft)
    return backends


def model_backends(model: nn.Module) -> ModelBackends:
    """The backends the layers of a loaded model selected, with the number of
    layers in place of their names."""
    backends = collect_layer_backends(model)
    return [_backend_with_layer_count(backend) for backend in backends]


def _backend_with_layer_count(backend: LayerBackend) -> dict[str, Any]:
    described = {"kind": backend.kind, "backend": backend.backend}
    return {**described, **dict(backend.details), "count": len(backend.modules)}
