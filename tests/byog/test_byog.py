# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Phase 0 verification suite (schemas, resolver, bundle, executor, CLI, E2E)."""

from __future__ import annotations

import hashlib
import io
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tests.byog.fake_launcher import (
    TEST_CATALOG_DIR,
    FakeLauncher,
    assert_plugin_contract,
    make_offline_gsm8k_catalog,
)
from tests.byog.fake_server import FakeServerState, FakeVLLMServer
from tools.byog.bundle import (
    BundleValidationError,
    DeduplicatedEvalRecordWriter,
    catalog_definition_digest,
    redact_value,
    seal_bundle,
    validate_bundle,
)
from tools.byog.catalog import Catalog
from tools.byog.cli import (
    EXIT_EXEC_FAILED,
    EXIT_OK,
    EXIT_TIMEOUT_OR_CANCELLED,
    EXIT_VALIDATION_ERROR,
    main,
)
from tools.byog.executor.coordinator import Coordinator
from tools.byog.executor.nvidia import (
    NvidiaServerLauncher,
    _build_env,
    _filter_visible_gpus,
    _normalize_gpu_id,
    build_vllm_serve_command,
)
from tools.byog.interfaces import (
    DetectedHardware,
    ServerHandle,
    ServerTransportError,
    WorkloadPoint,
)
from tools.byog.schemas.execution import (
    BenchmarkSelection,
    EvalSelection,
    ExecutionMode,
    ExecutionStatus,
    LifecyclePolicy,
    ResolvedJob,
    RunSpec,
    SuiteDefinition,
    WorkloadKind,
)
from tools.byog.schemas.results import ArtifactEntry, MeasurementRecord
from tools.byog.spec import SpecResolutionError, load_spec_file, resolve_spec

FIXTURES = Path(__file__).resolve().parent / "fixtures"
VALID_SHA = "0123456789abcdef0123456789abcdef01234567"


def test_schema_invariants() -> None:
    with pytest.raises(ValueError):
        WorkloadPoint("../../escape")
    with pytest.raises(ValueError):
        DetectedHardware(
            platform="nvidia", gpu_id="h200", gpu_count=2, device_memory_used_mib=[0]
        )
    with pytest.raises(ValidationError):
        EvalSelection(name="gsm8k", concurrency=[0, -1])
    with pytest.raises(ValidationError):
        EvalSelection(name="gsm8k", concurrency=[1, 4, 1])
    with pytest.raises(ValidationError):
        BenchmarkSelection(type="dummy", repeats=0)
    assert BenchmarkSelection(type="dummy", repeats=3).repeats == 3
    with pytest.raises(ValidationError):
        ResolvedJob.model_validate({})
    assert {"repeats", "concurrency"} <= (
        Catalog.discover().get_workload("gsm8k").valid_param_keys()
    )
    with pytest.raises(ValidationError):
        SuiteDefinition.model_validate(
            {"name": "bad", "evals": [{"name": "gsm8k", "concurrency": [0]}]}
        )
    with pytest.raises(ValidationError):
        ArtifactEntry(path="../escape", size_bytes=1, sha256="a" * 64)
    with pytest.raises(ValidationError):
        MeasurementRecord(
            workload="gsm8k",
            kind=WorkloadKind.EVAL,
            point_id="c1",
            execution_mode=ExecutionMode.SERVER,
            protocol_version="1.0",
            requested_lifecycle=LifecyclePolicy.NONE,
            actual_lifecycle=LifecyclePolicy.NONE,
            attempted=2,
            completed=3,
        )


@pytest.mark.parametrize(
    "bad_override",
    [
        {"recipe": {"model": "org/m"}},
        {"matrix": {"tp": [1, 2]}},
        {"compare_baseline": True},
        {"hardware": {"nodes": 2}},
    ],
)
def test_runspec_rejects_phase1_fields(bad_override: dict) -> None:
    base = {
        "schema_version": 1,
        "serve": {"config": {"model": "org/m", "revision": VALID_SHA}},
        "evals": [{"name": "gsm8k"}],
    }
    base.update(bad_override)
    with pytest.raises(ValidationError):
        RunSpec.model_validate(base)


@pytest.mark.parametrize(
    "bad_override",
    [
        {"serve": {"config": {"model": "m", "revision": "main"}}},
        {
            "serve": {
                "config": {"model": "m", "revision": VALID_SHA},
                "env": {"HF_TOKEN": "x"},
            }
        },
        {
            "serve": {
                "config": {"model": "m", "revision": VALID_SHA},
                "env": {"LD_AUDIT": "/evil.so"},
            }
        },
        {
            "serve": {
                "config": {"model": "m", "revision": VALID_SHA},
                "env": {"CUDA_VISIBLE_DEVICES": "0"},
            }
        },
        {
            "serve": {
                "config": {"model": "m", "revision": VALID_SHA},
                "env": {"HF_HOME": "/tmp/evil"},
            }
        },
        {
            "serve": {
                "config": {"model": "m", "revision": VALID_SHA},
                "env": {"VLLM_APIKEY": "secret"},
            }
        },
        # Specs must NOT override pinned catalog defaults (dataset URL / num_shots).
        {"evals": [{"name": "gsm8k", "test_source": "http://evil/x"}]},
        {"evals": [{"name": "gsm8k", "num_shots": 0}]},
        {"evals": [{"name": "gsm8k", "unknown_opt": 1}]},
    ],
)
def test_spec_resolver_security_and_guards(bad_override: dict) -> None:
    cat = Catalog.discover()
    base = {
        "schema_version": 1,
        "serve": {"config": {"model": "org/m", "revision": VALID_SHA}},
        "evals": [{"name": "gsm8k"}],
    }
    base.update(bad_override)
    with pytest.raises(SpecResolutionError):
        resolve_spec(RunSpec.model_validate(base), cat)


def test_launcher_security_flags_and_gpu_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_secret_123")
    monkeypatch.setenv("VLLM_APIKEY", "api_secret_456")
    env = _build_env({"VLLM_LOGGING_LEVEL": "INFO"}, enable_dev_mode=False)
    assert "HF_TOKEN" not in env
    assert "VLLM_APIKEY" not in env
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"

    # Direct flag mode uses nargs="+" for lists and skips empty lists.
    cmd = build_vllm_serve_command(
        {
            "model": "org/m",
            "enable-prefix-caching": False,
            "enforce-eager": True,
            "served-model-name": ["a", "b"],
            "empty-list": [],
        }
    )
    assert "--no-enable-prefix-caching" in cmd
    assert "--enforce-eager" in cmd
    idx = cmd.index("--served-model-name")
    assert cmd[idx : idx + 3] == ["--served-model-name", "a", "b"]
    assert "--empty-list" not in cmd

    # Native --config YAML mode + explicit False negations on CLI.
    cfg_path = tmp_path / "serve.yaml"
    cfg_cmd = build_vllm_serve_command(
        {
            "model": "org/m",
            "enable_prefix_caching": False,
            "disable_log_stats": False,
            "served_model_name": ["a", "b"],
        },
        config_path=cfg_path,
        supported_negations=frozenset({"--no-enable-prefix-caching"}),
    )
    assert "--config" in cfg_cmd and str(cfg_path) in cfg_cmd
    assert "--no-enable-prefix-caching" in cfg_cmd
    assert "--no-disable-log-stats" not in cfg_cmd
    written = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert written == {"served-model-name": ["a", "b"]}

    # CUDA_VISIBLE_DEVICES filtering: empty -> 0 GPUs, UUID/MIG supported, bad -> raise.
    rows = [
        {"index": 0, "uuid": "GPU-1111", "name": "NVIDIA H200"},
        {"index": 1, "uuid": "GPU-2222", "name": "NVIDIA H200"},
    ]
    assert len(_filter_visible_gpus(rows, None)) == 2
    assert _filter_visible_gpus(rows, "") == []
    assert _filter_visible_gpus(rows, "-1") == []
    assert [r["index"] for r in _filter_visible_gpus(rows, "1,0")] == [1, 0]
    assert [r["index"] for r in _filter_visible_gpus(rows, "GPU-2222")] == [1]
    assert [
        r["index"]
        for r in _filter_visible_gpus(
            rows, "MIG-abc", mig_parents={"MIG-abc": "GPU-1111"}
        )
    ] == [0]
    with pytest.raises(RuntimeError):
        _filter_visible_gpus(rows, "0,bad-token")

    # /reset_prefix_cache parses {"success": bool}, retries, and sends reset_external.
    st_retry = FakeServerState(allow_reset_cache=True, reset_fail_times=2)
    with FakeVLLMServer(st_retry) as srv:
        launcher = NvidiaServerLauncher(reset_retries=3, reset_backoff_s=0.0)
        h = ServerHandle(base_url=srv.base_url, command=["fake"], log_path=tmp_path)
        launcher.reset_cache(h)
        assert st_retry.reset_calls == 3
        assert "reset_external=true" in st_retry.last_reset_query

    st_fail = FakeServerState(allow_reset_cache=True, reset_fail_times=5)
    with FakeVLLMServer(st_fail) as srv:
        launcher = NvidiaServerLauncher(reset_retries=2, reset_backoff_s=0.0)
        h = ServerHandle(base_url=srv.base_url, command=["fake"], log_path=tmp_path)
        with pytest.raises(ServerTransportError):
            launcher.reset_cache(h)
        assert st_fail.reset_calls == 3

    assert _normalize_gpu_id("NVIDIA GH200 480GB") == "gh200"
    assert _normalize_gpu_id("NVIDIA H200") == "h200"
    assert _normalize_gpu_id("NVIDIA L40") == "l40"
    assert _normalize_gpu_id("NVIDIA L40S") == "l40s"
    assert _normalize_gpu_id("NVIDIA L4") == "l4"


def test_suite_override_and_skip_precedence() -> None:
    cat = Catalog.discover(TEST_CATALOG_DIR)
    base = {
        "schema_version": 1,
        "serve": {"config": {"model": "org/m", "revision": VALID_SHA}},
        "benchmark_suite": "test_all",
    }
    spec = RunSpec.model_validate(
        {**base, "benchmarks": [{"type": "dummy_server_bench"}], "evals": []}
    )
    job = resolve_spec(spec, cat)[0]
    assert [w.definition.name for w in job.workloads] == ["dummy_server_bench"]


def test_bundle_redaction_tar_safety_and_dedup(tmp_path: Path) -> None:
    red = redact_value(
        {
            "args": ["--api-key", "secret1", "--token=secret2"],
            "url": "https://user:pw@example.com/a",
            "VLLM_APIKEY": "secret3",
        }
    )
    assert "secret" not in str(red) and "pw" not in str(red)

    w = DeduplicatedEvalRecordWriter(workload="ev", output_dir=tmp_path / "ev")
    for rep in (0, 1):
        w.write_response(
            dataset_id="ds",
            dataset_revision="r1",
            sample_id="s-0",
            question="2+2?",
            reference_answer="4",
            rendered_input="Q: 2+2?",
            point_id="c1",
            repeat=rep,
            concurrency=1,
            model_response="4",
            extracted_answer="4",
            score=1.0,
            correct=True,
        )
    paths = w.close()
    assert len(paths[0].read_text().splitlines()) == 1
    assert len(paths[1].read_text().splitlines()) == 1
    assert len(paths[2].read_text().splitlines()) == 2

    # Duplicate normalized shadow member (`a//b` vs `a/b`) is rejected.
    dup_tar = tmp_path / "dup.tar.gz"
    with tarfile.open(dup_tar, "w:gz") as tar:
        for name in ("a/b.txt", "a//b.txt"):
            info = tarfile.TarInfo(name)
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(BundleValidationError):
        validate_bundle(dup_tar)


def test_plugin_contracts_and_e2e_yaml_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "must-not-leak")
    # Test-only benchmark plugins discovered from real YAML files via --catalog-dir.
    test_cat = Catalog.discover(TEST_CATALOG_DIR)
    res_srv, _ = assert_plugin_contract(
        workload_name="dummy_server_bench",
        tmp_path=tmp_path / "server_bench",
        catalog=test_cat,
        overrides={"concurrency": [1, 2]},
    )
    # Point 0 started fresh (`none`), point 1 reset cache (`reset_cache`).
    assert [m.actual_lifecycle for m in res_srv.measurements] == [
        LifecyclePolicy.NONE,
        LifecyclePolicy.RESET_CACHE,
    ]
    res_dir, _ = assert_plugin_contract(
        workload_name="dummy_direct_bench",
        tmp_path=tmp_path / "direct_bench",
        catalog=test_cat,
    )
    assert res_dir.measurements[0].metrics["hf_token_leaked"] == 0

    # Production catalog ships only real design-doc workloads (`gsm8k` in Phase 0).
    prod_cat = Catalog.discover()
    assert [w.name for w in prod_cat.list_workloads()] == ["gsm8k"]

    # Offline GSM8K catalog verifies real SHA256 pin + end-to-end bundle & repro.sh.
    offline_cat_dir = make_offline_gsm8k_catalog(tmp_path)
    offline_cat = Catalog.discover(offline_cat_dir)
    raw = yaml.safe_load((FIXTURES / "smoke_gpu_spec.yaml").read_text())
    raw["evals"][0]["num_questions"] = 6
    local_spec = tmp_path / "local_smoke.yaml"
    local_spec.write_text(yaml.safe_dump(raw), encoding="utf-8")

    job = resolve_spec(load_spec_file(local_spec), offline_cat)[0]
    res, tar1 = Coordinator(
        launcher=FakeLauncher(),
        vllm_commit=VALID_SHA,
        image_ref="img:$(touch /tmp/pwned)",
    ).run(job, tmp_path / "e2e", source_spec_path=local_spec)
    assert res.execution_status == ExecutionStatus.COMPLETED
    assert res.measurements[0].metrics["accuracy"] == 1.0
    assert res.measurements[0].actual_lifecycle == LifecyclePolicy.NONE
    assert res.measurements[1].actual_lifecycle == LifecyclePolicy.RESET_CACHE
    assert res.observed_hardware.gpu_id == "h200"

    # Incremental measurements.jsonl is written per point and sealed in bundle.
    mj = (tar1.parent / "measurements.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(mj) == len(res.measurements)

    # repro.sh passes bash -n and quotes image_ref safely.
    repro_path = tar1.parent / "repro.sh"
    assert subprocess.run(["bash", "-n", str(repro_path)], check=False).returncode == 0
    assert "DEFAULT_IMAGE='img:$(touch /tmp/pwned)'" in repro_path.read_text()

    h1 = hashlib.sha256(tar1.read_bytes()).hexdigest()
    h2 = hashlib.sha256(
        seal_bundle(tar1.parent, res.job_id, res.attempt_id).read_bytes()
    ).hexdigest()
    assert h1 == h2
    validate_bundle(tar1)

    # Replayable spec.resolved.yaml parses cleanly against the catalog.
    resolved_spec = load_spec_file(tar1.parent / "spec.resolved.yaml")
    assert resolve_spec(resolved_spec, offline_cat)[0].job_id == "default"


def test_gsm8k_fails_on_infra_errors_and_coordinator_enforces_timeout(
    tmp_path: Path,
) -> None:
    # Partial infra errors (5xx on 2 of 6 questions) must fail the eval point.
    offline_cat = Catalog.discover(make_offline_gsm8k_catalog(tmp_path))
    spec = RunSpec.model_validate(
        {
            "schema_version": 1,
            "serve": {"config": {"model": "org/m", "revision": VALID_SHA}},
            "evals": [{"name": "gsm8k", "num_questions": 6}],
        }
    )
    job = resolve_spec(spec, offline_cat)[0]
    res, _ = Coordinator(launcher=FakeLauncher(fail_on_calls={2, 4})).run(
        job, tmp_path / "partial"
    )
    assert res.execution_status == ExecutionStatus.FAILED
    assert res.measurements[0].infra_errors == 2

    # 3s plugin under a 1s job timeout must time out promptly (not run to completion).
    test_cat = Catalog.discover(TEST_CATALOG_DIR)
    slow_spec = RunSpec.model_validate(
        {
            "schema_version": 1,
            "serve": {"config": {"model": "org/m", "revision": VALID_SHA}},
            "benchmarks": [{"type": "dummy_server_bench", "sleep_s": 3.0}],
            "timeout_s": 1,
        }
    )
    slow_job = resolve_spec(slow_spec, test_cat)[0]
    res_to, tar_to = Coordinator(launcher=FakeLauncher()).run(slow_job, tmp_path / "to")
    assert res_to.execution_status == ExecutionStatus.TIMED_OUT
    validate_bundle(tar_to)

    # served-model-name list takes first alias; RESTART_SERVER restarts at point 0
    # after a prior workload left a server running.
    combo_dir = tmp_path / "combo_cat"
    (combo_dir / "workloads").mkdir(parents=True)
    for src in (TEST_CATALOG_DIR / "workloads").glob("*.yaml"):
        (combo_dir / "workloads" / src.name).write_bytes(src.read_bytes())
    restart_w = yaml.safe_load(
        (TEST_CATALOG_DIR / "workloads" / "dummy_server_bench.yaml").read_text()
    )
    restart_w["name"] = "dummy_restart_bench"
    restart_w["lifecycle"] = "restart_server"
    (combo_dir / "workloads" / "dummy_restart_bench.yaml").write_text(
        yaml.safe_dump(restart_w), encoding="utf-8"
    )
    combo_cat = Catalog.discover(combo_dir)
    restart_spec = RunSpec.model_validate(
        {
            "schema_version": 1,
            "serve": {
                "config": {
                    "model": "org/m",
                    "revision": VALID_SHA,
                    "served-model-name": ["alias-a", "alias-b"],
                }
            },
            "benchmarks": [
                {"type": "dummy_server_bench", "concurrency": [1]},
                {"type": "dummy_restart_bench", "concurrency": [1]},
            ],
        }
    )
    res_r, _ = Coordinator(launcher=FakeLauncher()).run(
        resolve_spec(restart_spec, combo_cat)[0], tmp_path / "restart"
    )
    assert res_r.execution_status == ExecutionStatus.COMPLETED
    assert res_r.measurements[1].actual_lifecycle == LifecyclePolicy.RESTART_SERVER

    # Hardware count check fails BEFORE launching vllm serve when GPUs are insufficient.
    two_gpu_spec = RunSpec.model_validate(
        {
            "schema_version": 1,
            "serve": {"config": {"model": "org/m", "revision": VALID_SHA}},
            "hardware": {"gpu": ["h200"], "count": 2},
            "benchmarks": [{"type": "dummy_server_bench", "concurrency": [1]}],
        }
    )
    fl_count = FakeLauncher()
    res_cnt, _ = Coordinator(launcher=fl_count).run(
        resolve_spec(two_gpu_spec, test_cat)[0], tmp_path / "gpu_count"
    )
    assert res_cnt.execution_status == ExecutionStatus.FAILED
    assert fl_count.starts == 0

    # Platform compatibility check fails before server launch when platform mismatches.
    rocm_dir = tmp_path / "rocm_cat"
    (rocm_dir / "workloads").mkdir(parents=True)
    rw = yaml.safe_load(
        (TEST_CATALOG_DIR / "workloads" / "dummy_server_bench.yaml").read_text()
    )
    rw["platforms"] = ["rocm"]
    (rocm_dir / "workloads" / "dummy_server_bench.yaml").write_text(
        yaml.safe_dump(rw), encoding="utf-8"
    )
    rocm_spec = RunSpec.model_validate(
        {
            "schema_version": 1,
            "serve": {"config": {"model": "org/m", "revision": VALID_SHA}},
            "benchmarks": [{"type": "dummy_server_bench", "concurrency": [1]}],
        }
    )
    fl_plat = FakeLauncher()
    res_plat, _ = Coordinator(launcher=fl_plat).run(
        resolve_spec(rocm_spec, Catalog.discover(rocm_dir))[0], tmp_path / "plat_out"
    )
    assert res_plat.execution_status == ExecutionStatus.FAILED
    assert fl_plat.starts == 0

    # Returned PointResult(status=TIMED_OUT) preserves TIMED_OUT and CLI exit code 3.
    from tools.byog.executor import coordinator as coord_mod
    from tools.byog.interfaces import BenchmarkRunner, PointResult

    orig_inst = coord_mod.instantiate_plugin
    try:

        class _TOBench(BenchmarkRunner):
            def points(self, params: dict) -> list[WorkloadPoint]:
                return [WorkloadPoint("c1", dict(params))]

            def run_point(self, point: WorkloadPoint, ctx: object) -> PointResult:
                return PointResult(
                    status=ExecutionStatus.TIMED_OUT, error_message="deadline reached"
                )

        coord_mod.instantiate_plugin = lambda _ep, _k=None: _TOBench()
        to_spec_p = tmp_path / "ret_to.yaml"
        to_spec_p.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "serve": {"config": {"model": "org/m", "revision": VALID_SHA}},
                    "benchmarks": [{"type": "dummy_server_bench", "concurrency": [1]}],
                }
            ),
            encoding="utf-8",
        )
        rc_to = main(
            [
                "--catalog-dir",
                str(TEST_CATALOG_DIR),
                "run",
                "--spec",
                str(to_spec_p),
                "--out",
                str(tmp_path / "ret_to_out"),
            ],
            launcher=FakeLauncher(),
        )
        assert rc_to == EXIT_TIMEOUT_OR_CANCELLED
    finally:
        coord_mod.instantiate_plugin = orig_inst


def test_cli_flags_exit_codes_and_no_import_cycles(tmp_path: Path) -> None:
    # --job validation + unknown job exits 2; failed run exits 1.
    assert (
        main(["validate", "--spec", str(FIXTURES / "smoke_gpu_spec.yaml")]) == EXIT_OK
    )
    assert (
        main(
            [
                "run",
                "--spec",
                str(FIXTURES / "smoke_gpu_spec.yaml"),
                "--job",
                "nonexistent",
                "--dry-run",
            ]
        )
        == EXIT_VALIDATION_ERROR
    )
    assert (
        main(
            [
                "--catalog-dir",
                str(TEST_CATALOG_DIR),
                "run",
                "--spec",
                str(FIXTURES / "smoke_gpu_spec.yaml"),
                "--job",
                "default",
                "--dry-run",
            ]
        )
        == EXIT_VALIDATION_ERROR
    )
    # Runtime failure (reset_cache unsupported) exits 1, not 2.
    bad_spec = tmp_path / "fb.yaml"
    bad_spec.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "serve": {"config": {"model": "org/m", "revision": VALID_SHA}},
                "benchmarks": [{"type": "dummy_server_bench", "concurrency": [1, 2]}],
            }
        ),
        encoding="utf-8",
    )
    rc = main(
        [
            "--catalog-dir",
            str(TEST_CATALOG_DIR),
            "run",
            "--spec",
            str(bad_spec),
            "--out",
            str(tmp_path / "cli_out"),
            "--job",
            "default",
        ],
        launcher=FakeLauncher(allow_reset_cache=False),
    )
    assert rc == EXIT_EXEC_FAILED

    # Invalid plugin params (num_questions: -1) exit 2 during `byog validate`.
    bad_params = tmp_path / "bad_params.yaml"
    bad_params.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "serve": {"config": {"model": "org/m", "revision": VALID_SHA}},
                "evals": [{"name": "gsm8k", "num_questions": -1}],
            }
        ),
        encoding="utf-8",
    )
    assert main(["validate", "--spec", str(bad_params)]) == EXIT_VALIDATION_ERROR

    # Derive image_digest from pinned @sha256:... --image and reject conflicts.
    pin_hex = "b" * 64
    pinned_img = f"registry.example/byog@sha256:{pin_hex}"
    ok_spec = tmp_path / "ok_cli.yaml"
    ok_spec.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "serve": {"config": {"model": "org/m", "revision": VALID_SHA}},
                "benchmarks": [{"type": "dummy_server_bench", "concurrency": [1]}],
            }
        ),
        encoding="utf-8",
    )
    good_cat_dig = catalog_definition_digest(
        resolve_spec(load_spec_file(ok_spec), Catalog.discover(TEST_CATALOG_DIR))[0]
    )
    assert (
        main(
            [
                "--catalog-dir",
                str(TEST_CATALOG_DIR),
                "run",
                "--spec",
                str(ok_spec),
                "--out",
                str(tmp_path / "img_out"),
                "--image",
                pinned_img,
                "--expect-catalog-digest",
                good_cat_dig,
            ],
            launcher=FakeLauncher(),
        )
        == EXIT_OK
    )
    res_files = list((tmp_path / "img_out").rglob("result.json"))
    assert len(res_files) == 1
    assert f'"image_digest": "sha256:{pin_hex}"' in res_files[0].read_text()

    # Bare 64-hex --image-digest normalizes to sha256:...; invalid digest exits 2.
    assert (
        main(
            [
                "--catalog-dir",
                str(TEST_CATALOG_DIR),
                "run",
                "--spec",
                str(ok_spec),
                "--out",
                str(tmp_path / "bare_dig_out"),
                "--image-digest",
                pin_hex,
            ],
            launcher=FakeLauncher(),
        )
        == EXIT_OK
    )
    bare_files = list((tmp_path / "bare_dig_out").rglob("result.json"))
    assert len(bare_files) == 1
    assert f'"image_digest": "sha256:{pin_hex}"' in bare_files[0].read_text()

    assert (
        main(
            [
                "--catalog-dir",
                str(TEST_CATALOG_DIR),
                "run",
                "--spec",
                str(ok_spec),
                "--image-digest",
                "not-a-hex-digest",
                "--dry-run",
            ]
        )
        == EXIT_VALIDATION_ERROR
    )

    # Conflicting --image-digest or wrong --expect-catalog-digest exits 2.
    assert (
        main(
            [
                "--catalog-dir",
                str(TEST_CATALOG_DIR),
                "run",
                "--spec",
                str(ok_spec),
                "--image",
                pinned_img,
                "--image-digest",
                f"sha256:{'c' * 64}",
                "--dry-run",
            ]
        )
        == EXIT_VALIDATION_ERROR
    )
    assert (
        main(
            [
                "--catalog-dir",
                str(TEST_CATALOG_DIR),
                "run",
                "--spec",
                str(ok_spec),
                "--expect-catalog-digest",
                "0" * 64,
                "--dry-run",
            ]
        )
        == EXIT_VALIDATION_ERROR
    )

    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, "-m", "tools.byog", "--help"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage: byog" in proc.stdout
