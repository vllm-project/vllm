"""Standalone CPU-only tooling for the vLLM prefix-cache eviction project.

The canonical policy implementation lives in
``vllm/v1/core/eviction_policy.py``. This package loads that exact file by
path so the simulator and tests can run without installing torch / vLLM.
"""

__version__ = "0.1.0"
