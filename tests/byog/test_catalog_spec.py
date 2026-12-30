# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for BYOG catalog discovery and spec resolver (`catalog`, `spec`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tools.byog.catalog import Catalog, CatalogError, instantiate_plugin
from tools.byog.schemas.execution import RunSpec
from tools.byog.spec import (
    SpecResolutionError,
    canonicalize_serve_config,
    load_spec_file,
    resolve_spec,
    validate_serve_env,
)

VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def _make_catalog(root: Path) -> Path:
    (root / "workloads").mkdir(parents=True)
    (root / "suites").mkdir(parents=True)
    (root / "workloads" / "sample_eval.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "name": "sample_eval",
                "kind": "eval",
                "description": "Sample eval",
                "execution_mode": "server",
                "lifecycle": "reset_cache",
                "platforms": ["nvidia"],
                "entrypoint": "pkg.mod:Cls",
                "protocol_version": "1.0",
                "defaults": {
                    "test_source": "https://pinned",
                    "num_shots": 5,
                    "num_questions": 20,
                },
                "allowed_params": ["num_questions"],
            }
        ),
        encoding="utf-8",
    )
    (root / "workloads" / "sample_bench.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "name": "sample_bench",
                "kind": "benchmark",
                "description": "Sample bench",
                "execution_mode": "server",
                "lifecycle": "reset_cache",
                "platforms": ["nvidia"],
                "entrypoint": "pkg.mod:Bench",
                "protocol_version": "1.0",
                "defaults": {"concurrency": [1]},
                "allowed_params": ["concurrency"],
            }
        ),
        encoding="utf-8",
    )
    (root / "suites" / "basic.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "name": "basic",
                "description": "Basic suite",
                "benchmarks": [{"type": "sample_bench"}],
                "evals": [{"name": "sample_eval"}],
            }
        ),
        encoding="utf-8",
    )
    return root


def test_catalog_discovery_duplicates_and_entrypoint(tmp_path: Path) -> None:
    cat_dir = _make_catalog(tmp_path / "cat")
    cat = Catalog.discover(cat_dir)
    assert cat.get_workload("sample_eval").name == "sample_eval"
    assert cat.get_suite("basic").name == "basic"

    # Malformed entrypoint without ':' raises CatalogError (not raw ValueError).
    with pytest.raises(CatalogError):
        instantiate_plugin("no_colon_entrypoint")

    # Duplicate foo.yaml + foo.yml raises CatalogError instead of clobbering.
    (cat_dir / "workloads" / "sample_eval.yml").write_text(
        (cat_dir / "workloads" / "sample_eval.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(CatalogError, match="Duplicate workload"):
        Catalog.discover(cat_dir)


def test_canonicalize_serve_config_and_store_on_job(tmp_path: Path) -> None:
    cat = Catalog.discover(_make_catalog(tmp_path / "cat"))
    assert canonicalize_serve_config(
        {"--max_model_len": 4096, "tensor_parallel_size": 2}
    ) == {"max-model-len": 4096, "tensor-parallel-size": 2}

    with pytest.raises(SpecResolutionError):
        canonicalize_serve_config({"max_model_len": 1, "max-model-len": 2})
    with pytest.raises(SpecResolutionError):
        canonicalize_serve_config({"--": 1})

    # Duplicate exact YAML mapping keys must be rejected at load time.
    dup_spec = tmp_path / "dup.yaml"
    dup_spec.write_text(
        "schema_version: 1\n"
        "serve:\n"
        "  config:\n"
        "    model: org/m\n"
        f"    revision: {VALID_SHA}\n"
        "    tensor-parallel-size: 2\n"
        "    tensor-parallel-size: 1\n"
        "evals:\n"
        "  - name: sample_eval\n",
        encoding="utf-8",
    )
    with pytest.raises(SpecResolutionError, match="duplicate key"):
        load_spec_file(dup_spec)

    spec = RunSpec.model_validate(
        {
            "schema_version": 1,
            "serve": {
                "config": {
                    "--model": "org/m",
                    "--revision": VALID_SHA,
                    "max_model_len": 2048,
                }
            },
            "evals": [{"name": "sample_eval"}],
        }
    )
    job = resolve_spec(spec, cat)[0]
    assert job.serve_config == {
        "max-model-len": 2048,
        "model": "org/m",
        "revision": VALID_SHA,
    }


def test_validate_serve_env_whole_token_secrets() -> None:
    # Legitimate vLLM tuning knobs containing "TOKENS"/"TOKENIZE" are allowed.
    allowed = {
        "VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE": "1024",
        "VLLM_MAX_TOKENIZE_TOKENS": "2048",
        "VLLM_TOKENIZER_POOL_SIZE": "2",
        "VLLM_LOGGING_LEVEL": "INFO",
    }
    assert validate_serve_env(allowed) == allowed

    for bad_key in (
        "HF_TOKEN",
        "VLLM_API_KEY",
        "VLLM_APIKEY",
        "MY_SECRET",
        "DB_PASSWORD",
        "LD_AUDIT",
        "CUDA_VISIBLE_DEVICES",
        "HF_HOME",
    ):
        with pytest.raises(SpecResolutionError):
            validate_serve_env({bad_key: "x"})


def test_resolve_spec_guards_and_suite_precedence(tmp_path: Path) -> None:
    cat = Catalog.discover(_make_catalog(tmp_path / "cat"))

    # Unpinned revision blocked unless allow_unpinned_revision=True.
    unpinned = RunSpec.model_validate(
        {
            "schema_version": 1,
            "serve": {"config": {"model": "org/m", "revision": "main"}},
            "evals": [{"name": "sample_eval"}],
        }
    )
    with pytest.raises(SpecResolutionError):
        resolve_spec(unpinned, cat)
    assert (
        resolve_spec(unpinned, cat, allow_unpinned_revision=True)[0].job_id == "default"
    )

    # Pinned catalog defaults cannot be overridden by a spec.
    for bad_eval in (
        {"name": "sample_eval", "test_source": "http://evil/x"},
        {"name": "sample_eval", "num_shots": 0},
    ):
        bad = RunSpec.model_validate(
            {
                "schema_version": 1,
                "serve": {"config": {"model": "org/m", "revision": VALID_SHA}},
                "evals": [bad_eval],
            }
        )
        with pytest.raises(SpecResolutionError):
            resolve_spec(bad, cat)

    # Explicit empty evals skips suite evals.
    spec = RunSpec.model_validate(
        {
            "schema_version": 1,
            "serve": {"config": {"model": "org/m", "revision": VALID_SHA}},
            "benchmark_suite": "basic",
            "eval_suite": "basic",
            "evals": [],
        }
    )
    job = resolve_spec(spec, cat)[0]
    assert [w.definition.name for w in job.workloads] == ["sample_bench"]
