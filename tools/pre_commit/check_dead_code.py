# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check for unused Python definitions in `vllm/` using `unref`.

`unref` performs whole-repo reachability analysis over Python files so that
cross-file references (including from `tests/`, `vllm/models/`, `benchmarks/`,
and `examples/`) keep shared helpers alive.

Round 1 enforces findings under `vllm/` while excluding:
- `tests/` (scanned for references, not reported)
- `vllm/models/**/specialized_decode/` and `vllm/models/**/amd/mono/` (scanned
  for references, not reported)
- `vllm/third_party/` and `**/third_party/` (vendored third-party code)

Pre-existing findings captured when this check was introduced live in
`tools/pre_commit/dead_code_allowlist.txt` so the gate starts green and only
shrinks over time. New intentional suppressions should use inline
`# unref: ignore[<code>]` comments rather than expanding the allowlist.

Usage:
    python tools/pre_commit/check_dead_code.py
    python tools/pre_commit/check_dead_code.py --strict
    python tools/pre_commit/check_dead_code.py --prune-allowlist
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

import regex as re

REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST_PATH = Path(__file__).resolve().parent / "dead_code_allowlist.txt"

# Round 1 enforcement scope: check `vllm/` while excluding specialized decode
# / AMD mono kernel trees and vendored third-party code. `tests/` and excluded
# model trees remain part of the `unref` scan so their references still count
# as uses of shared `vllm/` definitions.
ENFORCED_PREFIXES: tuple[str, ...] = ("vllm/",)
EXCLUDED_REPORT_PREFIXES: tuple[str, ...] = ("vllm/third_party/",)
EXCLUDED_REPORT_SUBPATHS: tuple[str, ...] = (
    "/specialized_decode/",
    "/amd/mono/",
    "/third_party/",
)

# Directories omitted from `unref` scanning entirely (vendored / separate pkgs).
UNREF_SCAN_EXCLUDES: tuple[str, ...] = (
    "vllm/third_party",
    "vllm/models/kimi_k3/nvidia/ops/third_party",
    "vllm/models/kimi_k3/amd/ops/third_party",
    "tests/plugins",
    "rust",
)

# Dead-code rules that may appear in the legacy baseline allowlist.
# Diagnostic rules (e.g. `unused-ignore-comment`, `invalid-ignore-comment`,
# `invalid-syntax`) are always hard errors.
ALLOWLISTABLE_CODES: frozenset[str] = frozenset(
    {
        "unused-function",
        "unused-class",
        "unused-method",
        "unused-variable",
        "unused-attribute",
    }
)

STATIC_USED_DECORATORS: tuple[str, ...] = (
    "CustomOp.register",
    "CustomOp.register_oot",
    "VIDEO_LOADER_REGISTRY.register",
    "register_fake",
    "register_model_loader",
    "register_question_type",
    "register_speculator",
    "register_vllm_structural_tag",
    "torch.library.register_fake",
    "vllm.ir.register_op",
    "vllm.v1.worker.gpu.spec_decode.registry.register_speculator",
)

# Explicit framework/external-base overrides so `unref` produces identical
# results with an isolated stdlib-only Python environment (matching CI, where
# `torch`/`transformers`/`pydantic` are not installed in the pre-commit env).
STATIC_OVERRIDES_TOML = """
[[overrides]]
base-classes = ["vllm.utils.tensor_schema.TensorSchema"]
used-names = ["*"]

[[overrides]]
base-classes = ["msgspec.Struct"]
used-names = ["*"]

[[overrides]]
class-decorators = ["runtime_checkable", "typing.runtime_checkable"]
used-names = ["*"]

[[overrides]]
base-classes = [
    "transformers.PretrainedConfig",
    "transformers.PreTrainedConfig",
    "transformers.configuration_utils.PretrainedConfig",
    "transformers.ProcessorMixin",
    "transformers.processing_utils.ProcessorMixin",
    "transformers.BaseImageProcessor",
    "transformers.image_processing_utils.BaseImageProcessor",
    "transformers.image_processing_utils_fast.BaseImageProcessorFast",
    "transformers.PreTrainedModel",
    "transformers.modeling_utils.PreTrainedModel",
]
used-names = ["*"]

[[overrides]]
base-classes = ["pydantic.BaseModel"]
used-names = ["model_post_init"]

[[overrides]]
base-classes = ["uvicorn.Server"]
used-names = ["capture_signals", "startup"]

[[overrides]]
base-classes = ["grpc.aio.ServerInterceptor"]
used-names = ["intercept_service"]

[[overrides]]
base-classes = ["torch.fx.Tracer"]
used-names = ["is_leaf_module", "create_args_for_root"]

[[overrides]]
base-classes = ["torch.nn.Module"]
used-names = ["_load_from_state_dict"]

[[overrides]]
paths = [
    "vllm/envs.py",
    "vllm/transformers_utils/configs",
    "vllm/transformers_utils/processors",
]
used-names = ["*"]
"""

# Registries mapping key -> (module_or_relname, class_name).
TUPLE_REGISTRIES: tuple[tuple[str, str, str], ...] = (
    ("vllm/tool_parsers/__init__.py", "_TOOL_PARSERS_TO_REGISTER", "vllm.tool_parsers"),
    ("vllm/reasoning/__init__.py", "_REASONING_PARSERS_TO_REGISTER", "vllm.reasoning"),
    ("vllm/renderers/registry.py", "_VLLM_RENDERERS", "vllm.renderers"),
    ("vllm/tokenizers/registry.py", "_VLLM_TOKENIZERS", "vllm.tokenizers"),
)

# Files containing fully-qualified `"vllm.a.b.Symbol"` dynamic imports.
QUALNAME_REGISTRY_FILES: tuple[str, ...] = (
    "vllm/v1/attention/backends/registry.py",
    "vllm/v1/attention/backends/mla/prefill/registry.py",
    "vllm/v1/attention/selector.py",
    "vllm/platforms/__init__.py",
    "vllm/platforms/interface.py",
    "vllm/v1/executor/abstract.py",
    "vllm/compilation/backends.py",
    "vllm/lora/punica_wrapper/punica_selector.py",
    "vllm/model_executor/layers/pooler/activations.py",
)

QUALNAME_REGISTRY_DIRS: tuple[str, ...] = (
    "vllm/config",
    "vllm/plugins",
    "vllm/v1/worker/gpu/spec_decode",
)

CONNECTOR_FACTORY_FILES: tuple[str, ...] = (
    "vllm/distributed/kv_transfer/kv_connector/factory.py",
    "vllm/distributed/ec_transfer/ec_connector/factory.py",
)

SUBCLASS_DISCOVERY_DIRS: tuple[tuple[str, frozenset[str]], ...] = (
    ("vllm/entrypoints/cli/benchmark", frozenset({"BenchmarkSubcommandBase"})),
    ("vllm/entrypoints/cli", frozenset({"LaunchSubcommandBase"})),
)

RPC_TARGET_PATHS: tuple[str, ...] = (
    "vllm/v1/worker",
    "vllm/v1/engine",
    "vllm/v1/executor",
    "vllm/v1/fault_tolerance",
)

_FINDING_RE = re.compile(r"^(.+?):(\d+):(\d+): ([a-z][a-z0-9-]*) '(.*)'$")
_QUALNAME_RE = re.compile(r"^(vllm(?:\.[a-zA-Z0-9_]+)+)\.([A-Za-z_][a-zA-Z0-9_]+)$")
_SYMBOL_QUALNAME_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$"
)
_RPC_CALL_RE = re.compile(
    rb"(?:(?:collective_rpc|call_utility)\w*\s*\(\s*(?:method\s*=\s*)?"
    rb"|instruction\s*=\s*)['\"]([a-zA-Z_][a-zA-Z0-9_]*)['\"]"
)
_REGISTER_DECORATOR_RE = re.compile(
    rb"^\s*@([a-zA-Z0-9_.]+\.(?:register_impl|register_fake|register_input_generator))\b",
    re.MULTILINE,
)

ALLOWLIST_HEADER = """# Allowlist for tools/pre_commit/check_dead_code.py
#
# Pre-existing unused-code findings under `vllm/` (excluding
# `vllm/models/**/specialized_decode/`, `vllm/models/**/amd/mono/`, and
# third-party code), captured when the check was first added so the gate
# starts green. Entries are line-number-independent
# `<path>:<code>:<qualname>` keys and are meant only to shrink over time.
#
# Rules:
#   * Do not add new entries to unblock a PR. Delete the unused code, or add
#     an inline `# unref: ignore[<code>]` comment when the definition is
#     intentionally kept (e.g. external plugin API or GC reference pin).
#   * When you clean up an entry listed below, run:
#       uvx --from unref==0.6.2 --with regex python \\
#           tools/pre_commit/check_dead_code.py --prune-allowlist
"""

_SCOPE_NODES = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass(frozen=True, order=True)
class Finding:
    """Single diagnostic emitted by `unref`."""

    path: str
    line: int
    col: int
    code: str
    name: str
    qualname: str = ""

    @property
    def key(self) -> str:
        """Line-number-independent key including owning scope."""
        symbol = self.qualname or self.name
        return f"{self.path}:{self.code}:{symbol}"

    def format_concise(self) -> str:
        """Format in standard `path:line:col: code 'symbol'` style."""
        symbol = self.qualname or self.name
        return f"{self.path}:{self.line}:{self.col}: {self.code} '{symbol}'"


def _parse_ast(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None


def _module_exists(repo_root: Path, module: str) -> bool:
    rel = Path(*module.split("."))
    return (repo_root / f"{rel}.py").is_file() or (
        repo_root / rel / "__init__.py"
    ).is_file()


def _extract_pyproject_entrypoints(repo_root: Path) -> set[tuple[str, str]]:
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.is_file():
        return set()
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return set()

    entries: set[tuple[str, str]] = set()
    project = data.get("project", {})
    raw_specs: list[str] = []
    scripts = project.get("scripts", {})
    if isinstance(scripts, dict):
        raw_specs.extend(v for v in scripts.values() if isinstance(v, str))
    ep_groups = project.get("entry-points", {})
    if isinstance(ep_groups, dict):
        for group in ep_groups.values():
            if isinstance(group, dict):
                raw_specs.extend(v for v in group.values() if isinstance(v, str))

    for spec in raw_specs:
        if ":" not in spec:
            continue
        mod, obj = spec.split(":", 1)
        top_symbol = obj.split(".", 1)[0].strip()
        mod = mod.strip()
        if mod and top_symbol:
            entries.add((mod, top_symbol))
    return entries


def _extract_tuple_dict_entries(
    tree: ast.Module,
    *,
    pkg_prefix: str,
    match_name: str | None = None,
    match_suffix: str | None = None,
) -> set[tuple[str, str]]:
    entries: set[tuple[str, str]] = set()
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Dict):
            continue
        matched = any(
            isinstance(target, ast.Name)
            and (
                (match_name is not None and target.id == match_name)
                or (
                    match_suffix is not None
                    and target.id.startswith("_")
                    and target.id.endswith(match_suffix)
                )
            )
            for target in node.targets
        )
        if not matched:
            continue
        for val in node.value.values:
            if not (isinstance(val, ast.Tuple) and len(val.elts) == 2):
                continue
            e0, e1 = val.elts
            if (
                isinstance(e0, ast.Constant)
                and isinstance(e1, ast.Constant)
                and isinstance(e0.value, str)
                and isinstance(e1.value, str)
            ):
                mod, cls = e0.value, e1.value
                if "." not in mod:
                    mod = f"{pkg_prefix}.{mod}"
                entries.add((mod, cls))
    return entries


def _extract_config_class_map(repo_root: Path) -> set[tuple[str, str]]:
    tree = _parse_ast(repo_root / "vllm/transformers_utils/configs/__init__.py")
    if tree is None:
        return set()
    entries: set[tuple[str, str]] = set()
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or not isinstance(
            node.value, ast.Dict
        ):
            continue
        for k, v in zip(node.value.keys, node.value.values):
            if (
                isinstance(k, ast.Constant)
                and isinstance(v, ast.Constant)
                and isinstance(k.value, str)
                and isinstance(v.value, str)
                and v.value.startswith("vllm.")
            ):
                entries.add((v.value, k.value))
    return entries


def _extract_connector_registrations(repo_root: Path) -> set[tuple[str, str]]:
    entries: set[tuple[str, str]] = set()
    for rel in CONNECTOR_FACTORY_FILES:
        tree = _parse_ast(repo_root / rel)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "register_connector"
                and len(node.args) >= 3
            ):
                mod_arg, cls_arg = node.args[1], node.args[2]
                if (
                    isinstance(mod_arg, ast.Constant)
                    and isinstance(cls_arg, ast.Constant)
                    and isinstance(mod_arg.value, str)
                    and isinstance(cls_arg.value, str)
                ):
                    entries.add((mod_arg.value, cls_arg.value))
    return entries


def _extract_qualname_strings(repo_root: Path) -> set[tuple[str, str]]:
    paths = [repo_root / rel for rel in QUALNAME_REGISTRY_FILES]
    for rel_dir in QUALNAME_REGISTRY_DIRS:
        dir_path = repo_root / rel_dir
        if dir_path.is_dir():
            paths.extend(sorted(dir_path.rglob("*.py")))
    entries: set[tuple[str, str]] = set()
    for path in paths:
        tree = _parse_ast(path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                match = _QUALNAME_RE.match(node.value)
                if match:
                    entries.add((match.group(1), match.group(2)))
    return entries


def _extract_cli_subcommands(repo_root: Path) -> set[tuple[str, str]]:
    entries: set[tuple[str, str]] = set()
    for rel_dir, base_names in SUBCLASS_DISCOVERY_DIRS:
        dir_path = repo_root / rel_dir
        if not dir_path.is_dir():
            continue
        for path in sorted(dir_path.glob("*.py")):
            if path.name == "__init__.py":
                continue
            tree = _parse_ast(path)
            if tree is None:
                continue
            rel_mod = (
                path.relative_to(repo_root).with_suffix("").as_posix().replace("/", ".")
            )
            for node in tree.body:
                if not isinstance(node, ast.ClassDef):
                    continue
                for base in node.bases:
                    bname = (
                        base.id
                        if isinstance(base, ast.Name)
                        else (base.attr if isinstance(base, ast.Attribute) else None)
                    )
                    if bname in base_names:
                        entries.add((rel_mod, node.name))
                        break
    return entries


def extract_dynamic_entrypoints(repo_root: Path) -> set[tuple[str, str]]:
    """Extract `(module, symbol)` pairs loaded dynamically by vLLM registries."""
    entries = _extract_pyproject_entrypoints(repo_root)

    model_reg = _parse_ast(repo_root / "vllm/model_executor/models/registry.py")
    if model_reg is not None:
        entries.update(
            _extract_tuple_dict_entries(
                model_reg,
                pkg_prefix="vllm.model_executor.models",
                match_suffix="_MODELS",
            )
        )
    for rel, var_name, pkg in TUPLE_REGISTRIES:
        tree = _parse_ast(repo_root / rel)
        if tree is not None:
            entries.update(
                _extract_tuple_dict_entries(tree, pkg_prefix=pkg, match_name=var_name)
            )

    entries.update(_extract_config_class_map(repo_root))
    entries.update(_extract_connector_registrations(repo_root))
    entries.update(_extract_qualname_strings(repo_root))
    entries.update(_extract_cli_subcommands(repo_root))

    return {(mod, cls) for mod, cls in entries if _module_exists(repo_root, mod)}


def _scan_file_for_decorators_and_rpcs(
    args: tuple[Path, bool],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    fpath, scan_decorators = args
    try:
        data = fpath.read_bytes()
    except OSError:
        return (), ()
    decs: tuple[str, ...] = ()
    if scan_decorators and b"register_" in data:
        decs = tuple(
            m.group(1).decode("ascii") for m in _REGISTER_DECORATOR_RE.finditer(data)
        )
    rpcs: tuple[str, ...] = ()
    if (
        b"collective_rpc" in data
        or b"call_utility" in data
        or b"FaultToleranceRequest" in data
    ):
        rpcs = tuple(m.group(1).decode("ascii") for m in _RPC_CALL_RE.finditer(data))
    return decs, rpcs


def extract_dynamic_decorators_and_rpcs(
    repo_root: Path,
) -> tuple[set[str], set[str]]:
    """Scan Python files for op-instance registration decorators and RPC names."""
    tasks: list[tuple[Path, bool]] = []
    for root_name in ("vllm", "tests"):
        root_dir = repo_root / root_name
        if not root_dir.is_dir():
            continue
        scan_decorators = root_name == "vllm"
        for dirpath, dirnames, filenames in os.walk(root_dir):
            dirnames[:] = [
                d
                for d in dirnames
                if d not in ("__pycache__", "third_party")
                and not (root_name == "tests" and d == "plugins")
            ]
            for fname in filenames:
                if fname.endswith(".py"):
                    tasks.append((Path(dirpath) / fname, scan_decorators))

    decorators: set[str] = set()
    rpc_names: set[str] = set()
    if not tasks:
        return decorators, rpc_names

    with concurrent.futures.ThreadPoolExecutor() as executor:
        for file_decs, file_rpcs in executor.map(
            _scan_file_for_decorators_and_rpcs, tasks, chunksize=64
        ):
            decorators.update(file_decs)
            rpc_names.update(file_rpcs)

    return decorators, rpc_names


def _enclosing_qualname(
    tree: ast.Module,
    lineno: int,
    code: str,
    name: str,
) -> str:
    """Resolve the enclosing scope prefix for a definition at `lineno`."""
    if code == "unused-variable":
        return name

    scopes: list[str] = []

    def _visit(node: ast.AST) -> bool:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, _SCOPE_NODES):
                start = child.lineno
                end = child.end_lineno or start
                if not (start <= lineno <= end):
                    continue
                if (
                    code != "unused-attribute"
                    and start == lineno
                    and child.name == name
                ):
                    return True
                if code != "unused-attribute" or isinstance(child, ast.ClassDef):
                    scopes.append(child.name)
                _visit(child)
                return True
            if _visit(child):
                return True
        return False

    _visit(tree)
    return ".".join((*scopes, name)) if scopes else name


def resolve_finding_qualnames(
    findings: list[Finding],
    repo_root: Path,
) -> list[Finding]:
    """Attach owning-scope qualified names to allowlistable findings."""
    ast_cache: dict[str, ast.Module | None] = {}
    resolved: list[Finding] = []
    for finding in findings:
        if finding.code not in ALLOWLISTABLE_CODES or finding.qualname:
            resolved.append(finding)
            continue
        if finding.path not in ast_cache:
            ast_cache[finding.path] = _parse_ast(repo_root / finding.path)
        tree = ast_cache[finding.path]
        qualname = (
            _enclosing_qualname(tree, finding.line, finding.code, finding.name)
            if tree is not None
            else finding.name
        )
        resolved.append(replace(finding, qualname=qualname))
    return resolved


def _create_isolated_stdlib_venv(base_dir: Path) -> Path:
    """Create a minimal empty venv so `unref` sees only Python stdlib."""
    venv_dir = base_dir / "stdlib_venv"
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    (venv_dir / "lib" / py_ver / "site-packages").mkdir(parents=True)
    home = Path(sys.base_prefix) / "bin"
    if not home.is_dir():
        home = Path(sys.base_prefix)
    (venv_dir / "pyvenv.cfg").write_text(
        f"home = {home}\ninclude-system-site-packages = false\n",
        encoding="utf-8",
    )
    return venv_dir


def _build_unref_config(
    extra_decorators: set[str],
    rpc_names: set[str],
) -> str:
    all_decorators = sorted(set(STATIC_USED_DECORATORS) | extra_decorators)
    lines = [
        "exclude = [",
        *(f'    "{pattern}",' for pattern in UNREF_SCAN_EXCLUDES),
        "]",
        "",
        "used-decorators = [",
        *(f'    "{dec}",' for dec in all_decorators),
        "]",
        STATIC_OVERRIDES_TOML.strip(),
    ]
    if rpc_names:
        paths_toml = ", ".join(f'"{p}"' for p in RPC_TARGET_PATHS)
        names_toml = ", ".join(f'"{n}"' for n in sorted(rpc_names))
        lines.extend(
            [
                "",
                "[[overrides]]",
                f"paths = [{paths_toml}]",
                f"used-names = [{names_toml}]",
            ]
        )
    return "\n".join(lines) + "\n"


def _write_entrypoint_shim(shim_path: Path, entries: set[tuple[str, str]]) -> None:
    lines = ["# Auto-generated virtual entry points for vLLM dynamic registries.\n"]
    for idx, (mod, cls) in enumerate(sorted(entries)):
        lines.append(f"from {mod} import {cls} as _e{idx}\nprint(_e{idx})\n")
    shim_path.write_text("".join(lines), encoding="utf-8")


def _find_unref_binary() -> str:
    sibling = Path(sys.executable).parent / "unref"
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return str(sibling)
    found = shutil.which("unref")
    if found is not None:
        return found
    raise FileNotFoundError(
        "`unref` binary not found in PATH or the active Python environment. "
        "Run via pre-commit or install `unref==0.6.2`."
    )


def parse_unref_output(stdout: str, repo_root: Path) -> list[Finding]:
    """Parse concise `unref` stdout lines into normalized `Finding` objects."""
    findings: list[Finding] = []
    root_resolved = repo_root.resolve()
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _FINDING_RE.match(line)
        if match is None:
            raise ValueError(f"Unexpected unref output line: {line!r}")
        raw_path, lineno, col, code, name = match.groups()
        path_obj = Path(raw_path)
        if path_obj.is_absolute():
            try:
                norm_path = path_obj.resolve().relative_to(root_resolved).as_posix()
            except ValueError:
                norm_path = path_obj.as_posix()
        else:
            norm_path = path_obj.as_posix().removeprefix("./")
        findings.append(Finding(norm_path, int(lineno), int(col), code, name))
    return findings


def is_enforced_path(rel_path: str) -> bool:
    """Return True if `rel_path` falls inside Round 1 enforcement scope."""
    if not any(rel_path.startswith(prefix) for prefix in ENFORCED_PREFIXES):
        return False
    if any(rel_path.startswith(prefix) for prefix in EXCLUDED_REPORT_PREFIXES):
        return False
    return not any(sub in rel_path for sub in EXCLUDED_REPORT_SUBPATHS)


def run_unref(repo_root: Path) -> list[Finding]:
    """Run `unref` across `repo_root` and return enforced-scope findings."""
    unref_bin = _find_unref_binary()
    entries = extract_dynamic_entrypoints(repo_root)
    extra_decorators, rpc_names = extract_dynamic_decorators_and_rpcs(repo_root)

    with tempfile.TemporaryDirectory(prefix="vllm-unref-") as tmp:
        tmp_dir = Path(tmp)
        venv_dir = _create_isolated_stdlib_venv(tmp_dir)
        cfg_path = tmp_dir / "unref.toml"
        cfg_path.write_text(
            _build_unref_config(extra_decorators, rpc_names),
            encoding="utf-8",
        )
        cmd = [
            unref_bin,
            "--config",
            str(cfg_path),
            "--python",
            str(venv_dir),
            "--exit-zero",
            ".",
        ]
        if entries:
            shim_path = tmp_dir / "_vllm_unref_entrypoints.py"
            _write_entrypoint_shim(shim_path, entries)
            cmd.append(str(shim_path))

        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"unref failed with exit code {proc.returncode}:\n{proc.stderr}"
            )

    enforced = [
        f
        for f in parse_unref_output(proc.stdout, repo_root)
        if is_enforced_path(f.path)
    ]
    return resolve_finding_qualnames(enforced, repo_root)


def load_allowlist(path: Path) -> tuple[set[str], list[str]]:
    """Load allowlist keys, returning `(valid_keys, format_errors)`."""
    if not path.is_file():
        return set(), []
    keys: set[str] = set()
    errors: list[str] = []
    for lineno, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(":")
        if (
            len(parts) != 3
            or not all(parts)
            or parts[1] not in ALLOWLISTABLE_CODES
            or _SYMBOL_QUALNAME_RE.match(parts[2]) is None
        ):
            errors.append(
                f"{path}:{lineno}: invalid allowlist entry {line!r} "
                "(expected `<path>:<code>:<qualname>`)"
            )
            continue
        if not is_enforced_path(parts[0]):
            errors.append(f"{path}:{lineno}: entry outside enforced scope: {line!r}")
            continue
        keys.add(line)
    return keys, errors


def write_allowlist(path: Path, keys: set[str]) -> None:
    """Write a sorted allowlist file with the standard header."""
    body = "\n".join(sorted(keys))
    content = ALLOWLIST_HEADER + "\n" + (body + "\n" if body else "")
    path.write_text(content, encoding="utf-8")


def evaluate_findings(
    findings: list[Finding],
    allowlist: set[str],
) -> tuple[list[Finding], list[str]]:
    """Split findings into `(new_errors, stale_allowlist_keys)`."""
    new_errors: list[Finding] = []
    seen_allowlisted: set[str] = set()
    for finding in sorted(findings):
        if finding.code in ALLOWLISTABLE_CODES and finding.key in allowlist:
            seen_allowlisted.add(finding.key)
        else:
            new_errors.append(finding)
    stale_keys = sorted(allowlist - seen_allowlisted)
    return new_errors, stale_keys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check for unused Python code in vllm/ using unref.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Also fail when stale entries remain in the allowlist.",
    )
    parser.add_argument(
        "--prune-allowlist",
        action="store_true",
        help="Remove stale entries from the allowlist file and exit.",
    )
    parser.add_argument(
        "--regenerate-allowlist",
        action="store_true",
        help="Overwrite the allowlist with all current allowlistable findings.",
    )
    args = parser.parse_args(argv)

    allowlist, format_errors = load_allowlist(ALLOWLIST_PATH)
    if format_errors and not args.regenerate_allowlist:
        for err in format_errors:
            print(f"error: {err}")
        return 1

    findings = run_unref(REPO_ROOT)

    if args.regenerate_allowlist:
        keys = {f.key for f in findings if f.code in ALLOWLISTABLE_CODES}
        write_allowlist(ALLOWLIST_PATH, keys)
        print(f"Wrote {len(keys)} entries to {ALLOWLIST_PATH.relative_to(REPO_ROOT)}")
        return 0

    new_errors, stale_keys = evaluate_findings(findings, allowlist)

    if args.prune_allowlist:
        if stale_keys:
            write_allowlist(ALLOWLIST_PATH, allowlist - set(stale_keys))
            print(
                f"Pruned {len(stale_keys)} stale entries from "
                f"{ALLOWLIST_PATH.relative_to(REPO_ROOT)}"
            )
        else:
            print("Allowlist has no stale entries.")
        return 0

    for finding in new_errors:
        print(f"error: {finding.format_concise()}")

    if stale_keys:
        rel_allowlist = ALLOWLIST_PATH.relative_to(REPO_ROOT)
        for key in stale_keys[:20]:
            print(f"note: stale allowlist entry `{key}` - remove from {rel_allowlist}")
        if len(stale_keys) > 20:
            print(
                f"note: ... and {len(stale_keys) - 20} more stale entries in "
                f"{rel_allowlist}"
            )
        print(
            "note: run `uvx --from unref==0.6.2 --with regex python "
            "tools/pre_commit/check_dead_code.py --prune-allowlist` "
            "to clean up stale entries."
        )

    if new_errors:
        print(
            f"\nFound {len(new_errors)} unused Python definition(s) under vllm/.\n"
            "Remove the unused code, or add an inline `# unref: ignore[<code>]` "
            "comment if it is intentionally kept (e.g. external plugin API or "
            "GC reference pin)."
        )
        return 1

    if args.strict and stale_keys:
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
