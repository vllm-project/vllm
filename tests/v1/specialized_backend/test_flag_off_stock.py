# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flag off => stock: with no specialized backend selected, the extension points
are no-ops.

- Generic code (everything under `vllm/` outside the model packages) imports no
  `vllm.models.kimi_k3` module, except the files that already did on upstream
  main; backends reach core through the hooks instead.
- Resolving and installing the (absent) selection imports no backend module and
  fills no registration slot.
- Every `ModelState` hook, `AttentionBackend.warmup`,
  the start-up hooks and the verifier capability keep stock behaviour.
"""

import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_test

REPO_ROOT = Path(__file__).resolve().parents[3]
VLLM = REPO_ROOT / "vllm"

# Generic files that import `vllm.models.kimi_k3` on upstream main (before the
# specialized-backend hooks). Do not add to this list: route new uses through
# `vllm/v1/specialized_backend` (slots, plugins, ModelState hooks).
UPSTREAM_KIMI_IMPORTERS = frozenset(
    {
        "vllm/model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py",
        "vllm/model_executor/models/alice_ai.py",
        "vllm/model_executor/models/config.py",
        "vllm/model_executor/warmup/deep_gemm_warmup.py",
        "vllm/model_executor/warmup/kimi_k3_triton_warmup.py",
    }
)

# Backend modules that must not load unless their backend is selected.
BACKEND_MODULE_PREFIXES = (
    "vllm.models.kimi_k3.nvidia.specialized_decode",
    "vllm.models.kimi_k3.nvidia.specialized_prefill",
    "vllm.models.kimi_k3.nvidia.megamoe_rubin",
    "vllm.models.kimi_k3.nvidia.dsa_kernels",
)


def _kimi_imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_bytes(), filename=str(path))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        else:
            continue
        found.extend(
            (node.lineno, n) for n in names if n.startswith("vllm.models.kimi_k3")
        )
    return found


def test_generic_code_imports_no_kimi_k3():
    offenders = {}
    for path in sorted(VLLM.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel.startswith("vllm/models/") or path.name.startswith("._"):
            continue
        if rel in UPSTREAM_KIMI_IMPORTERS:
            continue
        hits = _kimi_imports(path)
        if hits:
            offenders[rel] = hits
    assert not offenders, offenders


def test_upstream_importer_list_is_current():
    """Every allowlisted file still exists and still imports kimi_k3 (shrink the
    list when one stops)."""
    for rel in UPSTREAM_KIMI_IMPORTERS:
        path = REPO_ROOT / rel
        assert path.is_file(), rel
        assert _kimi_imports(path), f"{rel} no longer imports kimi_k3; drop it"


_PROBE = r"""
import json, sys
from types import SimpleNamespace

# The generic modules that carry the hooks.
import vllm.v1.specialized_backend.selection as selection
import vllm.v1.specialized_backend.slots as slots
import vllm.v1.specialized_backend.startup as startup
import vllm.v1.worker.gpu.spec_decode.verifier
import vllm.distributed.device_communicators.symm_rendezvous
import vllm.utils.jit_extension
import vllm.v1.attention.backends.mla.flashinfer_mla_sparse
import vllm.model_executor.layers.sparse_attn_indexer
import vllm.model_executor.layers.attention.mla_attention
import vllm.v1.worker.gpu.model_states.interface
import vllm.v1.core.sched.scheduler

cfg = SimpleNamespace(
    additional_config={}, kernel_config=SimpleNamespace(monokernel=False)
)
out = {
    "plugins": len(startup.install_worker_hooks(cfg)),
    "decode": selection.specialized_decode_backend(cfg),
    "prefill": selection.specialized_prefill_backend(cfg),
    "slots": slots.registered_slots(),
    "num_slots": len(slots.all_slots()),
}
startup.run_startup_complete_hooks(cfg)
out["backend_modules"] = sorted(
    m for m in sys.modules if m.startswith(tuple(json.loads(sys.argv[1])))
)
print("RESULT " + json.dumps(out))
"""


def test_no_selection_imports_and_registers_nothing():
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, json.dumps(BACKEND_MODULE_PREFIXES)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    line = next(x for x in proc.stdout.splitlines() if x.startswith("RESULT "))
    out = json.loads(line[len("RESULT ") :])
    assert out["plugins"] == 0
    assert out["decode"] is None and out["prefill"] is None
    assert out["slots"] == {}
    assert out["num_slots"] >= 5
    assert out["backend_modules"] == []


def test_model_state_hooks_are_stock():
    from vllm.v1.worker.gpu.model_states.interface import ModelState

    state = SimpleNamespace()
    assert ModelState.defers_step_prep(state, None, None) is False
    assert ModelState.defers_step_prep(state, None, None, None, None) is False
    assert ModelState.stage_step_inputs(state, object()) is None
    assert ModelState.prefetch_step_inputs(state) is False
    assert ModelState.identity_logits_gather is False
    assert ModelState.supports_trimmed_new_requests is False
    assert ModelState.graph_output_buffers(state) == {}
    assert ModelState.set_graph_output_sinks(state, {}) is False


def test_attention_backend_warmup_default():
    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseBackend

    assert AttentionBackend.warmup(object()) is None
    # Stock backends inherit the no-op. (FlashInfer sparse MLA overrides it to
    # load the trtllm-gen cubins its layers registered, none with the flag off.)
    assert FlashMLASparseBackend.warmup.__func__ is AttentionBackend.warmup.__func__


def test_kernel_warmup_calls_backend_warmup_once_per_class():
    from vllm.model_executor.warmup.kernel_warmup import _warmup_attention_backends

    calls = []

    class Backend:
        @classmethod
        def warmup(cls, worker):
            calls.append((cls, worker))

    class NoWarmup:
        pass

    group = SimpleNamespace(backend=Backend)
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            attn_groups=[[group, group], [SimpleNamespace(backend=NoWarmup)]]
        )
    )
    _warmup_attention_backends(worker)
    assert calls == [(Backend, worker)]
    _warmup_attention_backends(SimpleNamespace(model_runner=SimpleNamespace()))


def test_verifier_requires_explicit_opt_in():
    from vllm.v1.worker.gpu.spec_decode.verifier import (
        SpecDecodeVerifier,
        get_spec_decode_verifier,
    )

    class DrafterLike:
        # The methods alone (as on the MTP drafters) do not opt in.
        def get_top_tokens(self, hidden_states):
            return None

        def verify_sampled(self, *args, **kwargs):
            return None

    class Verifier(SpecDecodeVerifier):
        pass

    assert get_spec_decode_verifier(None) is None
    assert get_spec_decode_verifier(DrafterLike()) is None
    model = Verifier()
    assert get_spec_decode_verifier(model) is model
    assert model.verify_greedy(None) is None
    assert model.verify_sampled(None, 3) is None
