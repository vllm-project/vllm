# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import gc
import os
import subprocess
import sys
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import TypeAdapter, ValidationError

import vllm.config.utils as config_utils
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    FaultToleranceConfig,
    KernelConfig,
    LoRAConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    config,
)
from vllm.config.utils import (
    RuntimeDefault,
    assert_runtime_defaults_resolved,
    get_attr_docs,
    get_compile_factors,
    get_field,
    hash_config,
    hash_config_cached,
    hash_factors,
    is_runtime_default,
    normalize_value,
)
from vllm.engine.arg_utils import get_kwargs

# Helpers


def endswith_fqname(obj, suffix: str) -> bool:
    # normalize_value(type) returns fully-qualified name
    # Compare suffix to avoid brittle import paths.
    out = normalize_value(obj)
    return isinstance(out, str) and out.endswith(suffix)


def expected_path(p_str: str = ".") -> str:
    import pathlib

    p = pathlib.Path(p_str)
    return p.expanduser().resolve().as_posix()


# Minimal dataclass to test get_compile_factors.
# Avoid importing heavy vLLM configs.
@dataclass(slots=True)
class SimpleConfig:
    a: object
    b: object | None = None


class DummyLogprobsMode(Enum):
    RAW_LOGITS = "raw_logits"


def test_hash_factors_deterministic():
    """Test that hash_factors produces consistent SHA-256 hashes."""
    factors = {"a": 1, "b": "test"}
    hash1 = hash_factors(factors)
    hash2 = hash_factors(factors)

    assert hash1 == hash2
    # Dict key insertion order should not affect the hash.
    factors_reordered = {"b": "test", "a": 1}
    assert hash_factors(factors_reordered) == hash1
    assert len(hash1) == 64
    assert all(c in "0123456789abcdef" for c in hash1)


@pytest.mark.parametrize(
    "inp, expected",
    [
        (None, None),
        (True, True),
        (1, 1),
        (1.0, 1.0),
        ("x", "x"),
        (b"ab", "6162"),
        (bytearray(b"ab"), "6162"),
        ([1, 2], (1, 2)),
        ({"b": 2, "a": 1}, (("a", 1), ("b", 2))),
    ],
)
def test_normalize_value_matrix(inp, expected):
    """Parametric input→expected normalization table."""
    assert normalize_value(inp) == expected


def test_normalize_value_enum():
    # Enums normalize to (module.QualName, value).
    # DummyLogprobsMode uses a string payload.
    out = normalize_value(DummyLogprobsMode.RAW_LOGITS)
    assert isinstance(out, tuple)
    assert out[0].endswith("DummyLogprobsMode")
    # Expect string payload 'raw_logits'.
    assert out[1] == "raw_logits"


def test_normalize_value_set_order_insensitive():
    # Sets are unordered; normalize_value sorts elements for determinism.
    assert normalize_value({3, 1, 2}) == normalize_value({1, 2, 3})


def test_normalize_value_path_normalization():
    from pathlib import Path  # local import to avoid global dependency

    # Paths expand/resolve to absolute strings.
    # Stabilizes hashing across working dirs.
    assert normalize_value(Path(".")) == expected_path(".")


def test_normalize_value_uuid_and_to_json():
    # Objects may normalize via uuid() or to_json_string().
    class HasUUID:
        def uuid(self):
            return "test-uuid"

    class ToJson:
        def to_json_string(self):
            return '{"x":1}'

    assert normalize_value(HasUUID()) == "test-uuid"
    assert normalize_value(ToJson()) == '{"x":1}'


@pytest.mark.parametrize(
    "bad",
    [
        (lambda x: x),
        (type("CallableInstance", (), {"__call__": lambda self: 0}))(),
        (lambda: lambda: 0)(),  # nested function instance
    ],
)
def test_error_cases(bad):
    """Inputs expected to raise TypeError."""
    # Reject functions/lambdas/callable instances
    # to avoid under-hashing.
    with pytest.raises(TypeError):
        normalize_value(bad)


def test_enum_vs_int_disambiguation():
    # int stays primitive
    nf_int = normalize_value(1)
    assert nf_int == 1

    # enum becomes ("module.QualName", value)
    nf_enum = normalize_value(DummyLogprobsMode.RAW_LOGITS)
    assert isinstance(nf_enum, tuple) and len(nf_enum) == 2
    enum_type, enum_val = nf_enum
    assert enum_type.endswith(".DummyLogprobsMode")
    assert enum_val == "raw_logits"

    # Build factor dicts from configs with int vs enum
    f_int = get_compile_factors(SimpleConfig(1), set())
    f_enum = get_compile_factors(SimpleConfig(DummyLogprobsMode.RAW_LOGITS), set())
    # The int case remains a primitive value
    assert f_int["a"] == 1
    # The enum case becomes a tagged tuple ("module.QualName", "raw_logits")
    assert isinstance(f_enum["a"], tuple) and f_enum["a"][1] == "raw_logits"
    # Factor dicts must differ so we don't collide primitives with Enums.
    assert f_int != f_enum
    # Hash digests must differ correspondingly
    assert hash_factors(f_int) != hash_factors(f_enum)

    # Hash functions produce stable hex strings
    h_int = hash_factors(f_int)
    h_enum = hash_factors(f_enum)
    assert isinstance(h_int, str) and len(h_int) == 64
    assert isinstance(h_enum, str) and len(h_enum) == 64


@dataclass(slots=True)
class NestedConfig:
    graph_field: int = 0
    runtime_field: int = 0

    def compile_factors(self):
        return {"graph_field": self.graph_field}


def test_nested_config_uses_its_compile_factors():
    """Nested configs (directly or in containers) hash only their own factors,
    so parents need no special cases for them."""
    base = get_compile_factors(SimpleConfig(NestedConfig(), [NestedConfig()]), set())
    runtime = get_compile_factors(
        SimpleConfig(NestedConfig(runtime_field=1), [NestedConfig(runtime_field=1)]),
        set(),
    )
    graph = get_compile_factors(SimpleConfig(NestedConfig(graph_field=1)), set())
    assert base["a"] == {"graph_field": 0}
    assert hash_factors(base) == hash_factors(runtime)
    assert hash_factors(base) != hash_factors(graph)


def test_unknown_ignored_factor_raises():
    """A typo in ignored_factors must not silently hash the field it meant to
    exclude."""
    with pytest.raises(ValueError, match="unknown fields"):
        get_compile_factors(SimpleConfig(1), {"not_a_field"})


def test_classes_are_types():
    """Types normalize to FQNs; include real vLLM types."""
    # Only classes allowed; functions/lambdas are rejected.
    # Canonical form is the fully-qualified name.
    assert isinstance(normalize_value(str), str)

    class LocalDummy:
        pass

    assert endswith_fqname(LocalDummy, ".LocalDummy")


def test_ir_config_hash_initializes_provider_and_tracks_implementation(monkeypatch):
    from types import SimpleNamespace

    from vllm.config.kernel import IrOpPriorityConfig
    from vllm.ir.op import IrOp
    from vllm.platforms import current_platform

    op = IrOp.registry["rms_norm"]
    implementation = SimpleNamespace(uuid=lambda: "first-implementation")

    def import_ir_kernels():
        monkeypatch.setitem(op.impls, "test_lazy_provider", implementation)

    monkeypatch.setattr(current_platform, "import_ir_kernels", import_ir_kernels)
    config = IrOpPriorityConfig(rms_norm=["test_lazy_provider"])
    first_hash = hash_config(config)
    assert hash_config(config) == first_hash

    implementation.uuid = lambda: "changed-implementation"
    assert hash_config(config) != first_hash


def test_eager_fingerprint_avoids_compiler_source_reads():
    import subprocess
    import sys

    # Check the hashing step in isolation from config construction and from
    # kernels already registered by earlier tests in this process.
    code = """
import builtins
from pathlib import Path
from unittest.mock import patch

from vllm.config import CompilationConfig, CompilationMode, VllmConfig
from vllm.config.utils import hash_config
from vllm.platforms import current_platform

config = VllmConfig(compilation_config=CompilationConfig(mode=CompilationMode.NONE))
original_import = builtins.__import__
def guard_import(name, *args, **kwargs):
    assert not name.startswith("vllm.ir"), name
    return original_import(name, *args, **kwargs)

with (
    patch.object(current_platform, "import_ir_kernels", side_effect=AssertionError),
    patch("vllm.ir.op.hash_source", side_effect=AssertionError),
    patch("builtins.__import__", guard_import),
    patch.object(Path, "read_text", side_effect=AssertionError),
):
    class UnusedPass:
        def uuid(self):
            raise AssertionError("hashed an unused compiler pass")
    options = config.compilation_config.inductor_compile_config
    options["post_grad_custom_post_pass"] = UnusedPass()
    digest = hash_config(config)
    assert len(bytes.fromhex(digest)) == 32
    assert hash_config(config) == digest
    config.kernel_config.ir_op_priority.rms_norm = ["other"]
    assert hash_config(config) != digest
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_compiled_config_hash_tracks_ir_implementation(monkeypatch):
    from vllm.config import CompilationConfig, CompilationMode
    from vllm.ir.op import IrOp

    config = VllmConfig(
        compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE),
    )
    # CPU platform defaults may select DYNAMO_TRACE_ONCE at construction.
    config.compilation_config.mode = CompilationMode.VLLM_COMPILE
    config.kernel_config.ir_op_priority.rms_norm = ["native"]
    implementation = IrOp.registry["rms_norm"].impls["native"]
    first = hash_config(config)
    monkeypatch.setattr(implementation, "uuid", lambda: "changed")
    assert hash_config(config) != first


def test_get_attr_docs_includes_inherited_fields():
    """get_attr_docs must collect attribute docstrings inherited from base
    classes, not just those declared in the class's own body."""

    @dataclass(slots=True)
    class Base:
        inherited: object = None
        """doc for inherited (base)."""
        overridden: object = None
        """base version of overridden."""

    @dataclass(slots=True)
    class Derived(Base):
        own: object = None
        """doc for own (derived)."""
        overridden: object = None
        """derived override of overridden."""

    docs = get_attr_docs(Derived)

    assert docs["own"] == "doc for own (derived)."
    assert docs["inherited"] == "doc for inherited (base)."
    assert docs["overridden"] == "derived override of overridden."


def test_envs_compile_factors_stable():
    """Test that envs.compile_factors() hash is stable across fresh initializations.

    Uses subprocesses to ensure env vars with dynamic defaults (like UUIDs)
    are freshly generated each time, verifying they're properly ignored.
    """
    import subprocess
    import sys

    code = """
import sys
import logging
logging.disable(logging.CRITICAL)
from vllm import envs
from vllm.config.utils import hash_factors
print(hash_factors(envs.compile_factors()))
"""

    def get_hash_in_subprocess():
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={**dict(__import__("os").environ), "VLLM_LOGGING_LEVEL": "ERROR"},
        )
        return result.stdout.strip()

    hash1 = get_hash_in_subprocess()
    hash2 = get_hash_in_subprocess()

    assert hash1 == hash2, (
        "compile_factors hash differs between fresh initializations - "
        "dynamic env vars may not be properly ignored"
    )


def test_expert_lora_slot_rank_affects_compile_factors():
    default = LoRAConfig(max_lora_rank=16)
    same_shape = LoRAConfig(max_lora_rank=16, max_expert_lora_rank=16)
    compact = LoRAConfig(max_lora_rank=16, max_expert_lora_rank=4)

    assert same_shape.compile_factors() == default.compile_factors()
    assert compact.compile_factors() != default.compile_factors()
    assert compact.max_lora_rank == 16


@pytest.mark.parametrize("rank", [0, 17])
def test_expert_lora_slot_rank_must_fit_global_rank(rank):
    with pytest.raises(ValueError, match="max_expert_lora_rank"):
        LoRAConfig(max_lora_rank=16, max_expert_lora_rank=rank)


def test_cache_config_hash_ignores_kv_cache_sizing_knobs():
    """kv_cache_memory_bytes only sizes the KV cache allocation (like
    gpu_memory_utilization, which is already ignored); it does not affect
    the compiled computation graph. If it leaks into the hash, setting the
    documented fast-boot knob silently invalidates the torch.compile cache
    and forces a full recompile.
    """
    base_hash = hash_config(CacheConfig())
    assert hash_config(CacheConfig(kv_cache_memory_bytes=1 << 30)) == base_hash
    assert hash_config(CacheConfig(gpu_memory_utilization=0.5)) == base_hash
    config = CacheConfig()
    config.effective_attention_block_size = 64
    assert hash_config(config) == base_hash


def test_scheduler_config_hash_includes_max_num_seqs():
    """Per-request workspace sizes must invalidate compiled graphs."""
    base_hash = hash_config(
        SchedulerConfig(
            max_model_len=8192,
            is_encoder_decoder=False,
            max_num_batched_tokens=8192,
            max_num_seqs=128,
        )
    )
    larger_batch_hash = hash_config(
        SchedulerConfig(
            max_model_len=8192,
            is_encoder_decoder=False,
            max_num_batched_tokens=8192,
            max_num_seqs=1024,
        )
    )

    assert larger_batch_hash != base_hash


def test_cache_config_default_block_size():
    config = CacheConfig()
    assert config.block_size == CacheConfig.DEFAULT_BLOCK_SIZE
    assert config.user_specified_block_size is False
    explicit = CacheConfig(block_size=16)
    assert explicit.block_size == 16
    assert explicit.user_specified_block_size is True


def test_cache_config_hash_ignores_prefix_cache_retention_interval():
    base_hash = hash_config(CacheConfig())
    assert hash_config(CacheConfig(prefix_cache_retention_interval=64)) == base_hash


def test_model_config_hash_ignores_renderer_and_quantization_validation(tmp_path):
    """Host-only frontend and deprecation-warning flags must not bust compile
    or tuning caches."""
    from transformers import LlamaConfig

    LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
    model_path = str(tmp_path)

    def key(**kwargs) -> str:
        return hash_config(VllmConfig(model_config=ModelConfig(model_path, **kwargs)))

    base_hash = key(dtype="float16")
    assert key(dtype="float16", renderer_num_workers=4) == base_hash
    assert key(dtype="float16", allow_deprecated_quantization=True) == base_hash
    assert key(dtype="float32") != base_hash


def test_parallel_config_hash_ignores_timeouts_and_recovery_policy():
    """Distributed timeouts and host-side FT recovery policy do not change
    compiled graphs or collective patterns."""
    base_hash = hash_config(ParallelConfig())
    assert hash_config(ParallelConfig(distributed_timeout_seconds=42)) == base_hash
    assert hash_config(ParallelConfig(cpu_distributed_timeout_seconds=30)) == base_hash
    assert hash_config(ParallelConfig(all2all_timeout_seconds=5)) == base_hash
    assert (
        hash_config(
            ParallelConfig(
                fault_tolerance_config=FaultToleranceConfig(
                    engine_recovery_timeout_sec=60
                )
            )
        )
        == base_hash
    )
    assert (
        hash_config(
            ParallelConfig(
                fault_tolerance_config=FaultToleranceConfig(
                    request_failure_policy="recompute"
                )
            )
        )
        == base_hash
    )
    assert (
        hash_config(
            ParallelConfig(tensor_parallel_size=2, distributed_executor_backend="mp")
        )
        != base_hash
    )
    assert hash_config(ParallelConfig(enable_fault_tolerance=True)) != base_hash


def test_scheduler_config_hash_includes_async_scheduling_depth():
    """async_scheduling_depth derives max_concurrent_batches for KV and GPU
    buffer allocation, so it must stay in the compile key."""
    base_hash = hash_config(SchedulerConfig.default_factory())
    assert (
        hash_config(SchedulerConfig.default_factory(async_scheduling_depth=3))
        != base_hash
    )


def test_envs_compile_factors_relocation_invariant(tmp_path):
    """Relocating HOME or the XDG roots must not change the compile-cache
    env hash.

    Location-derived env vars (VLLM_XLA_CACHE_PATH from XDG_CACHE_HOME,
    VLLM_CONFIG_ROOT from XDG_CONFIG_HOME/HOME) carry no information about
    compiled artifacts, only about where directories live. When they leak
    into compile_factors(), a cache produced under one HOME/XDG layout
    silently misses under another - which defeats copying or pre-baking a
    compile cache into a container image.
    """
    import os
    import subprocess
    import sys

    code = """
import sys
import logging
logging.disable(logging.CRITICAL)
from vllm import envs
from vllm.config.utils import hash_factors
print(hash_factors(envs.compile_factors()))
"""

    def hash_with(extra_env):
        env = {**dict(os.environ), "VLLM_LOGGING_LEVEL": "ERROR"}
        # Drop explicit overrides so the derived defaults are what is
        # exercised, then apply the relocation under test.
        for key in ("VLLM_XLA_CACHE_PATH", "VLLM_CONFIG_ROOT", "VLLM_CACHE_ROOT"):
            env.pop(key, None)
        env.update(extra_env)
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        return result.stdout.strip()

    xdg_cache = tmp_path / "relocated-xdg-cache"
    xdg_config = tmp_path / "relocated-xdg-config"
    new_home = tmp_path / "relocated-home"
    for d in (xdg_cache, xdg_config, new_home):
        d.mkdir()

    base = hash_with({})
    relocated_xdg = hash_with(
        {"XDG_CACHE_HOME": str(xdg_cache), "XDG_CONFIG_HOME": str(xdg_config)}
    )
    relocated_home = hash_with({"HOME": str(new_home)})

    assert relocated_xdg == base, (
        "XDG_CACHE_HOME/XDG_CONFIG_HOME relocation changed the compile-cache "
        "env hash - a location-only derived var is leaking into the key"
    )
    assert relocated_home == base, (
        "HOME relocation changed the compile-cache env hash - a "
        "location-only derived var is leaking into the key"
    )


def test_get_attr_docs_rejects_non_class():
    """The annotation forbids it, but the runtime guard still protects
    untyped callers, so keep asserting the documented TypeError."""
    with pytest.raises(TypeError, match="Given object was not a class."):
        get_attr_docs(object())  # type: ignore[arg-type]


@config
class RuntimeDefaultConfig:
    size: int = RuntimeDefault()
    """A size decided at runtime."""


def test_runtime_default_unset_until_set():
    """Omitted and `None` both mean unset; set values are still validated."""
    assert is_runtime_default(RuntimeDefaultConfig().size)
    assert is_runtime_default(RuntimeDefaultConfig(size=None).size)
    assert RuntimeDefaultConfig(size=4).size == 4
    with pytest.raises(ValidationError):
        RuntimeDefaultConfig(size="four")


def test_runtime_default_survives_copy_and_serializes_as_none():
    """`EngineArgs` copies and logs configs before they are resolved."""
    unset = copy.deepcopy(RuntimeDefaultConfig())
    assert is_runtime_default(unset.size)
    assert TypeAdapter(RuntimeDefaultConfig).dump_python(unset) == {"size": None}


def test_runtime_default_is_none_for_engine_args_and_cli():
    """`EngineArgs` and argparse keep `None` as unset, never the sentinel."""
    assert get_field(KernelConfig, "enable_flashinfer_autotune").default is None
    assert get_kwargs(KernelConfig)["enable_flashinfer_autotune"]["default"] is None


def test_assert_runtime_defaults_resolved_names_nested_fields():
    with pytest.raises(ValueError, match=r"pass_config\.fuse_norm_quant"):
        assert_runtime_defaults_resolved(CompilationConfig())


@dataclass
class PerLayerHFConfig:
    """Mimics a transformers config whose global per-layer fields raise."""

    head_dim: int = 0

    def __getattribute__(self, name):
        if name == "head_dim":
            raise AttributeError("per-layer attribute")
        return super().__getattribute__(name)


@config
class HFConfigHolder:
    size: int = RuntimeDefault()
    """A size decided at runtime."""
    hf_config: PerLayerHFConfig = field(default_factory=PerLayerHFConfig)
    """A foreign dataclass that must not be walked."""


def test_assert_runtime_defaults_resolved_skips_foreign_dataclasses():
    """Only vLLM configs are walked, so per-layer HF config fields are never
    read."""
    with pytest.raises(ValueError, match=r"\['size'\]"):
        assert_runtime_defaults_resolved(HFConfigHolder())


@dataclass
class _CountingConfig:
    tag: int
    calls: int = 0
    self_ref: "_CountingConfig | None" = None

    def compile_factors(self) -> dict[str, object]:
        self.calls += 1
        return {"tag": self.tag}


def test_hash_config_cached_reuses_hash_for_unhashable_and_identity_only_configs():
    # Mutable @dataclass configs are unhashable (cannot use WeakKeyDictionary)
    # and must still receive O(1) identity cache hits.
    cfg = _CountingConfig(1)
    with pytest.raises(TypeError, match="unhashable"):
        hash(cfg)
    expected = hash_config(cfg)
    assert cfg.calls == 1
    assert hash_config_cached(cfg) == expected
    assert cfg.calls == 2
    assert hash_config_cached(cfg) == expected
    assert cfg.calls == 2

    c1 = CacheConfig(block_size=16)
    c2 = CacheConfig(block_size=32)
    with pytest.raises(TypeError, match="unhashable"):
        hash(c1)
    assert hash_config_cached(c1) == hash_config(c1)
    assert hash_config_cached(c2) == hash_config(c2)
    assert hash_config_cached(c1) != hash_config_cached(c2)

    # Verify a real CacheConfig actually hits the cache (preserving its snapshot).
    c1_hash = hash_config_cached(c1)
    c1.block_size = 64
    assert hash_config(c1) != c1_hash
    assert hash_config_cached(c1) == c1_hash

    # Pure identity lookup must never invoke __eq__ or __hash__.
    class _PoisonEqConfig(_CountingConfig):
        def __eq__(self, other: object) -> bool:
            raise AssertionError("__eq__ must not be called")

        def __hash__(self) -> int:
            raise AssertionError("__hash__ must not be called")

    poison = _PoisonEqConfig(99)
    poison_hash = hash_config_cached(poison)
    assert poison_hash == hash_config(poison)
    assert hash_config_cached(poison) == poison_hash
    assert poison.calls == 2

    class _FailingConfig:
        def compile_factors(self) -> dict[str, object]:
            raise RuntimeError("boom")

    failing = _FailingConfig()
    with pytest.raises(RuntimeError, match="boom"):
        hash_config_cached(failing)
    assert id(failing) not in config_utils._config_hash_cache


def test_hash_config_cached_evicts_on_gc_and_skips_non_weakrefable():
    # Non-cyclic GC eviction.
    cfg = _CountingConfig(101)
    key = id(cfg)
    assert hash_config_cached(cfg) == hash_config(cfg)
    assert key in config_utils._config_hash_cache
    del cfg
    gc.collect()
    assert key not in config_utils._config_hash_cache

    # Cyclic GC eviction (weakref must not form a strong cycle keeping cfg alive).
    cyclic = _CountingConfig(202)
    cyclic_key = id(cyclic)
    cyclic.self_ref = cyclic
    assert hash_config_cached(cyclic) == hash_config(cyclic)
    assert cyclic_key in config_utils._config_hash_cache
    del cyclic
    gc.collect()
    assert cyclic_key not in config_utils._config_hash_cache

    # Non-weakrefable slots=True configs bypass caching without raising or leaking.
    slotted = NestedConfig(graph_field=7)
    slotted_key = id(slotted)
    assert hash_config_cached(slotted) == hash_config(slotted)
    assert slotted_key not in config_utils._config_hash_cache


def test_hash_config_cached_handles_dead_ref_and_delayed_aba_eviction():
    ephemeral = _CountingConfig(1)
    dead_ref = weakref.ref(ephemeral)
    del ephemeral
    gc.collect()
    assert dead_ref() is None

    cfg = _CountingConfig(2)
    key = id(cfg)
    config_utils._config_hash_cache[key] = (dead_ref, "stale-hash")
    try:
        expected = hash_config(cfg)
        assert hash_config_cached(cfg) == expected
        live_ref = config_utils._config_hash_cache[key][0]
        assert live_ref() is cfg
        assert live_ref.__callback__ is not None

        # Simulate an old weakref's delayed finalizer firing after `cfg` already
        # reused `key`: it must NOT evict `cfg`'s live entry.
        evict_cb = cast(
            Callable[[weakref.ReferenceType[Any]], None], live_ref.__callback__
        )
        evict_cb(dead_ref)
        assert key in config_utils._config_hash_cache
        calls_before = cfg.calls
        assert hash_config_cached(cfg) == expected
        assert cfg.calls == calls_before

        del cfg
        gc.collect()
        assert key not in config_utils._config_hash_cache
    finally:
        config_utils._config_hash_cache.pop(key, None)


def test_hash_config_cached_weakref_eviction_safe_at_interpreter_shutdown():
    repo_root = str(Path(config_utils.__file__).resolve().parents[2])
    code = f"""
import gc
import sys
sys.path.insert(0, {repo_root!r})
import vllm.config.utils as config_utils

class LiveAtExit:
    def compile_factors(self):
        return {{"live": True}}

LIVE = LiveAtExit()
if len(config_utils.hash_config_cached(LIVE)) != 64:
    raise SystemExit("unexpected live digest")

teardown_obj = LiveAtExit()
cache_dict = config_utils._config_hash_cache
teardown_key = id(teardown_obj)
if len(config_utils.hash_config_cached(teardown_obj)) != 64:
    raise SystemExit("unexpected teardown digest")
for name in ("_config_hash_cache", "_evict_config_hash"):
    if hasattr(config_utils, name):
        setattr(config_utils, name, None)
del teardown_obj
gc.collect()
if teardown_key in cache_dict:
    raise SystemExit("entry was not evicted during module teardown")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "VLLM_LOGGING_LEVEL": "ERROR"},
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    for stanza in proc.stderr.split("Exception ignored")[1:]:
        assert not any(
            marker in stanza
            for marker in (
                "_evict_config_hash",
                "hash_config_cached",
                "vllm/config/utils.py",
                "vllm\\config\\utils.py",
            )
        ), proc.stderr
