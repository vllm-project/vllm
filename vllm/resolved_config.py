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

# `hf_text_config` already covers `hf_config`, `static_forward_context` holds
# the model's layers, and `hf_image_processor_config` copies a checkpoint file
# that can be large (e.g. Whisper's mel filters).
_HIDDEN_FIELDS = frozenset(
    {"hf_config", "static_forward_context", "hf_image_processor_config"}
)


def resolved_config_json(vllm_config: "VllmConfig", backends: WorkerBackends) -> str:
    """The config of one engine. A non-MoE DP rank runs as an independent
    engine, so it shows a DP size of 1."""
    generation_config, source = vllm_config.model_config.load_generation_config()
    config = {
        "vllm_config": vllm_config,
        "generation_config": generation_config,
        "generation_config_source": source,
        "backends": backends,
    }
    return json.dumps(config, default=_to_json, skipkeys=True)


def _to_json(value: Any) -> Any:
    """What `json.dumps()` writes for a value it cannot serialize itself."""
    if hasattr(value, "to_diff_dict"):  # transformers configs
        # Before the dataclass case: a config subclass can hold its settings
        # outside the dataclass fields (e.g. speculators). Not `to_diff_dict()`:
        # it leaves out values that equal the defaults.
        return value.to_dict()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        # All attributes, not only the fields: `__post_init__()` sets resolved
        # values such as `ModelConfig.runner_type` outside the fields.
        fields = {f.name: f for f in dataclasses.fields(value)}
        has_dict = hasattr(value, "__dict__")  # not with slots=True
        attrs = vars(value) if has_dict else {k: getattr(value, k) for k in fields}
        return {k: v for k, v in attrs.items() if _is_shown(k, v, fields.get(k))}
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    # The default repr only names the class (e.g. a quantization config).
    has_useless_repr = type(value).__repr__ is object.__repr__
    if has_useless_repr and hasattr(value, "__dict__"):
        public = {k: v for k, v in vars(value).items() if not k.startswith("_")}
        return {"type": type(value).__name__, **public}
    # Memory addresses change on every start, which would add noise to diffs.
    return re.sub(r" at 0x[0-9a-f]+", "", repr(value))


def _is_shown(name: str, value: Any, field: dataclasses.Field | None) -> bool:
    if name.startswith("_") or name in _HIDDEN_FIELDS | _SENSITIVE_ARG_FIELDS:
        return False
    if field is None:  # set outside the fields
        return not callable(value)
    return field.repr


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


def merge_pipeline_stages(
    per_worker: list[WorkerBackends], pp_size: int
) -> WorkerBackends:
    """Each pipeline stage holds some of the layers, and the draft model is on
    the last one: add up the backends of the first worker of each stage."""
    stage_workers = per_worker[:: len(per_worker) // pp_size]
    merged: dict[str, dict[str, dict[str, Any]]] = {}
    for backends in stage_workers:
        for model, rows in backends.items():
            for row in rows:
                _add_row(merged.setdefault(model, {}), row)
    return {model: list(rows.values()) for model, rows in merged.items()}


def _add_row(rows: dict[str, dict[str, Any]], row: dict[str, Any]) -> None:
    key = json.dumps({k: v for k, v in row.items() if k != "n_layers"})
    if key in rows:
        rows[key]["n_layers"] += row["n_layers"]
    else:
        rows[key] = dict(row)


def _backend_with_layer_count(backend: LayerBackend) -> dict[str, Any]:
    described = {"kind": backend.kind, "backend": backend.backend}
    # A LoRA layer wraps the original one as `base_layer`: count them once.
    layers = {name.removesuffix(".base_layer") for name in backend.modules}
    return {**described, **dict(backend.details), "n_layers": len(layers)}
