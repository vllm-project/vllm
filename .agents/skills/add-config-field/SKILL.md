---
name: add-config-field
description: "Recipe for adding or changing a field on a vLLM config class in `vllm/config/` (`CompilationConfig`, `PassConfig`, `KernelConfig`, `ModelConfig`, ...). Use when adding a config field, choosing its type or default, or making a field's default depend on the platform, model, optimization level or other fields."
---

# Adding a Config Field

Config classes are pydantic dataclasses, so the field owns its type, default,
help text and validation:

```python
foo_bar: int = Field(default=8, ge=0)
"""What it does and the default behaviour. This is the `--help` text."""
```

- Only use `Field` when you need something it provides, such as bounds or
  `default_factory`. Otherwise assign immutable defaults directly: `foo: int = 8`.
- Put bounds on the field (`ge`, `gt`, `min_length`). Use a validator or
  `__post_init__` only for rules that span fields.
- Mutable defaults use `Field(default_factory=...)`.
- To expose the field as its own flag, continue with the `add-cli-arg` skill.

## Choose the default

Ask: once `VllmConfig` is built, can code reading this field see "unset"?

| Answer | Declaration |
| ------ | ----------- |
| No, the value is fixed | `foo: bool = True` |
| Yes, "unset" means something to readers (off, auto, no limit) | `foo: int \| None = None` |
| No, but the value depends on platform, model, optimization level or other fields | `foo: bool = RuntimeDefault()` |

For `RuntimeDefault()`:

- Annotate the **resolved** type (`bool`, not `bool | None`). Users and
  `EngineArgs` still pass `None` to mean unset.
- Resolve it before `VllmConfig.__post_init__` ends: in the optimization-level
  defaults (search for `OPTIMIZATION_LEVEL_`), the platform's
  `check_and_update_config`, or `__post_init__` itself. If it is still unset,
  `assert_runtime_defaults_resolved` raises.
- Code that runs before resolution checks `is_runtime_default(x)`. Code that
  runs after it reads the value directly, with no `None` guard.

Do not declare `X | None = None` and then add `assert x is not None`,
`# type: ignore[assignment]` or a `None`-skipping validator. Those are the
signs that the field should be `RuntimeDefault()`.

## Platform validation

For generic capabilities that out-of-tree platform plugins may also implement,
delegate validation to a `Platform` `@classmethod` capability hook (search for
`def supports_` on `Platform`) or the platform's `check_and_update_config`
instead of hard-coding an in-tree allow-list:

```python
# Avoid: blocks out-of-tree platforms from opting in
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    raise NotImplementedError(...)

# Prefer: in-tree defaults live on Platform, OOT plugins can override
if not current_platform.supports_foo():
    raise NotImplementedError(...)
```

Direct `is_cuda()` / `is_rocm()` / `is_device_capability(...)` checks remain
appropriate for genuinely vendor- or architecture-specific flags.

## Check it

```bash
.venv/bin/python -c "from vllm.config import VllmConfig; VllmConfig()"
.venv/bin/python -m pytest tests/config -v
```
