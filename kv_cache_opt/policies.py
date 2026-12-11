"""Path-based loader for the canonical eviction policy module.

Importing ``vllm.v1.core.eviction_policy`` normally executes ``vllm/__init__.py``,
which pulls in torch and compiled extensions. Loading the source file by path
keeps the CPU-only algorithm layer dependency-free while still testing the
exact code that BlockPool imports in the GPU runtime.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "vllm"
    / "v1"
    / "core"
    / "eviction_policy.py"
)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_vllm_eviction_policy", _SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load policy module from {_SOURCE}")
    module = importlib.util.module_from_spec(spec)
    # dataclass(slots=True) resolves annotations through sys.modules.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


_MODULE = _load()

Access = _MODULE.Access
as_access = _MODULE.as_access
EvictionPolicy = _MODULE.EvictionPolicy
LRUPolicy = _MODULE.LRUPolicy
TwoQPolicy = _MODULE.TwoQPolicy
ARCPolicy = _MODULE.ARCPolicy
PrefixCostAware2QPolicy = _MODULE.PrefixCostAware2QPolicy
POLICY_REGISTRY = _MODULE.POLICY_REGISTRY
make_policy = _MODULE.make_policy

SOURCE_PATH = str(_SOURCE)
