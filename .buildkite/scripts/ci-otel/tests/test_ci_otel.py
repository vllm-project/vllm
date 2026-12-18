# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

import ci_gpu  # noqa: E402
import ci_otel  # noqa: E402
from ci_otel import Span  # noqa: E402


def _span(**attributes) -> Span:
    return Span(
        trace_id="01" * 16,
        span_id="02" * 8,
        parent_span_id=None,
        name="ci.command",
        start_ns=100,
        end_ns=200,
        attributes=attributes,
    )


def _quoted(value: str) -> str:
    return shlex.quote(value)


def test_context_continues_traceparent(monkeypatch):
    monkeypatch.setenv(
        "TRACEPARENT",
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
    )

    trace_id, span_id, parent_span_id = ci_otel.new_context()

    assert trace_id == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert len(span_id) == 16
    assert parent_span_id == "00f067aa0ba902b7"


def test_otlp_payload_contains_dashboard_identity(monkeypatch):
    monkeypatch.setenv("BUILDKITE_ORGANIZATION_SLUG", "vllm")
    monkeypatch.setenv("BUILDKITE_PIPELINE_SLUG", "ci")
    monkeypatch.setenv("BUILDKITE_BUILD_ID", "build-id")
    monkeypatch.setenv("BUILDKITE_BUILD_NUMBER", "42")
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job-id")

    payload = ci_otel.encode_request([_span(**{"ci.span.kind": "command"})])

    for value in (b"ci.command", b"ci.span.kind", b"buildkite.job.id", b"job-id"):
        assert value in payload


def test_otlp_payload_accepts_negative_integer_attributes():
    payload = ci_otel.encode_request([_span(**{"process.exit.code": -1})])

    assert b"process.exit.code" in payload


def test_spool_round_trip_is_local(monkeypatch, tmp_path):
    monkeypatch.setenv("CI_INFRA_OTEL_SPOOL_DIR", str(tmp_path))
    monkeypatch.setattr(
        ci_otel,
        "_oidc_token",
        lambda deadline: (_ for _ in ()).throw(AssertionError("unexpected upload")),
    )
    span = _span(**{"ci.command.index": 1})

    assert ci_otel.record_spans([span]) is True
    assert ci_otel.load_spans() == [span]


def test_buildx_ref_supports_bake_metadata(tmp_path):
    metadata = tmp_path / "metadata.json"
    metadata.write_text(
        json.dumps({"test-ci": {"buildx.build.ref": "builder/node/record-id"}})
    )

    assert ci_otel.buildx_ref(str(metadata), "test-ci") == "builder/node/record-id"


def test_buildkit_trace_groups_stages_and_includes_descendant_time(monkeypatch):
    monkeypatch.setenv("BUILDKITE_BUILD_ID", "build-id")
    payload = {
        "data": [
            {
                "spans": [
                    {
                        "spanID": "01" * 8,
                        "operationName": "[base 1/2] FROM alpine:3.21",
                        "startTime": 100,
                        "duration": 10,
                        "tags": [{"key": "vertex", "value": "sha256:from"}],
                    },
                    {
                        "spanID": "02" * 8,
                        "operationName": "registry pull",
                        "references": [{"refType": "CHILD_OF", "spanID": "01" * 8}],
                        "startTime": 105,
                        "duration": 95,
                    },
                    {
                        "spanID": "03" * 8,
                        "operationName": "[base 2/2] RUN uv pip install vllm",
                        "startTime": 210,
                        "duration": 40,
                        "tags": [{"key": "vertex", "value": "sha256:run"}],
                    },
                    {
                        "spanID": "04" * 8,
                        "operationName": "[test 1/1] COPY --from=base /opt /opt",
                        "startTime": 260,
                        "duration": 20,
                        "tags": [{"key": "vertex", "value": "sha256:copy"}],
                    },
                    {
                        "spanID": "05" * 8,
                        "operationName": "[internal] load build context",
                        "startTime": 90,
                        "duration": 30,
                        "tags": [{"key": "vertex", "value": "sha256:context"}],
                    },
                    {
                        "spanID": "06" * 8,
                        "operationName": (
                            "cache request: [base 2/2] RUN uv pip install vllm"
                        ),
                        "startTime": 205,
                        "duration": 2,
                        "tags": [{"key": "vertex", "value": "sha256:run"}],
                    },
                ]
            }
        ]
    }

    spans = ci_otel.buildkit_spans(payload)
    stages = {
        span.attributes.get("docker.stage"): span
        for span in spans
        if span.name == "docker.stage"
    }
    instructions = [span for span in spans if span.name == "docker.instruction"]

    assert set(stages) == {"base", "test"}
    assert stages["base"].start_ns == 100_000
    assert stages["base"].end_ns == 250_000
    assert len(instructions) == 3
    assert len([span for span in spans if span.name == "docker.internal"]) == 1
    from_span = next(
        span for span in instructions if span.attributes["docker.instruction"] == "FROM"
    )
    assert from_span.end_ns == 200_000
    assert from_span.parent_span_id == stages["base"].span_id
    assert all(span.trace_id == stages["base"].trace_id for span in spans)


def test_record_buildkit_trace_spools_normalized_spans(monkeypatch, tmp_path):
    trace_file = tmp_path / "trace.json"
    trace_file.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "spans": [
                            {
                                "spanID": "01" * 8,
                                "operationName": "[base 1/1] RUN true",
                                "startTime": 100,
                                "duration": 20,
                            }
                        ]
                    }
                ]
            }
        )
    )
    monkeypatch.setenv("CI_INFRA_OTEL_SPOOL_DIR", str(tmp_path / "spool"))

    assert ci_otel.record_buildkit_trace(str(trace_file)) is True
    assert {span.attributes["ci.span.kind"] for span in ci_otel.load_spans()} == {
        "docker-stage",
        "docker-instruction",
    }


def test_export_uses_buildkite_oidc_and_otlp(monkeypatch):
    for name, value in {
        "BUILDKITE": "true",
        "BUILDKITE_AGENT_ACCESS_TOKEN": "agent-token",
        "BUILDKITE_AGENT_ENDPOINT": "https://agent.example/v3",
        "BUILDKITE_JOB_ID": "job-id",
    }.items():
        monkeypatch.setenv(name, value)
    requests = []

    class Response:
        status = 200

        def __init__(self, body=b""):
            self.body = body

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def open_request(request, timeout):
        requests.append((request, timeout))
        if request.full_url.endswith("/oidc/tokens"):
            return Response(b'{"token":"oidc-token"}')
        return Response()

    monkeypatch.setattr(ci_otel.urllib.request, "urlopen", open_request)

    assert ci_otel.export_spans([_span()], timeout_seconds=0.5) is True
    oidc_request, upload_request = (request for request, _ in requests)
    assert oidc_request.full_url.endswith("/jobs/job-id/oidc/tokens")
    assert oidc_request.get_header("Authorization") == "Token agent-token"
    assert json.loads(oidc_request.data)["audience"] == ci_otel.AUDIENCE
    assert upload_request.get_header("Authorization") == "Bearer oidc-token"
    assert upload_request.get_header("Content-type") == "application/x-protobuf"
    assert all(0 < timeout <= 0.5 for _, timeout in requests)


def test_export_failure_is_soft_and_bounded(monkeypatch):
    monkeypatch.setenv("BUILDKITE", "true")
    monkeypatch.setattr(
        ci_otel,
        "_oidc_token",
        lambda deadline: (_ for _ in ()).throw(TimeoutError("unavailable")),
    )

    started = time.monotonic()
    assert ci_otel.export_spans([_span()], timeout_seconds=0.1) is False
    assert time.monotonic() - started < 0.5


@pytest.mark.parametrize("byte_limited", [False, True])
def test_export_batches_with_one_oidc_token(monkeypatch, byte_limited):
    monkeypatch.setenv("BUILDKITE", "true")
    if byte_limited:
        monkeypatch.setattr(
            ci_otel, "MAX_BATCH_BYTES", len(ci_otel._encode_span(_span())) * 2
        )
    else:
        monkeypatch.setattr(ci_otel, "MAX_BATCH_SIZE", 2)
    token_calls = []
    requests = []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def token(deadline):
        token_calls.append(deadline)
        return "token"

    def open_request(request, timeout):
        requests.append(request)
        return Response()

    monkeypatch.setattr(ci_otel, "_oidc_token", token)
    monkeypatch.setattr(ci_otel.urllib.request, "urlopen", open_request)

    assert ci_otel.export_spans([_span() for _ in range(5)]) is True
    assert len(token_calls) == 1
    assert len(requests) == 3


def test_spans_that_exactly_fill_the_byte_limit_share_one_batch(monkeypatch):
    monkeypatch.setattr(
        ci_otel, "MAX_BATCH_BYTES", len(ci_otel._encode_span(_span())) * 2
    )
    assert [len(batch) for batch in ci_otel._batches([_span(), _span()])] == [2]


def test_successful_flush_removes_spool_and_does_not_duplicate(monkeypatch, tmp_path):
    monkeypatch.setenv("CI_INFRA_OTEL_SPOOL_DIR", str(tmp_path))
    uploaded = []
    assert ci_otel.record_spans([_span()]) is True
    monkeypatch.setattr(
        ci_otel, "export_spans", lambda spans, timeout: uploaded.extend(spans) or True
    )

    assert ci_otel.flush_spans() is True
    assert len(uploaded) == 1
    assert list(tmp_path.glob("spans-*.jsonl")) == []
    assert ci_otel.flush_spans() is True
    assert len(uploaded) == 1


def test_failed_flush_preserves_spool(monkeypatch, tmp_path):
    monkeypatch.setenv("CI_INFRA_OTEL_SPOOL_DIR", str(tmp_path))
    assert ci_otel.record_spans([_span()]) is True
    monkeypatch.setattr(ci_otel, "export_spans", lambda spans, timeout: False)

    assert ci_otel.flush_spans() is False
    assert len(list(tmp_path.glob("spans-*.jsonl"))) == 1


def _test_span(index: int) -> Span:
    return Span(
        trace_id="01" * 16,
        span_id=f"{index:016x}",
        parent_span_id="02" * 8,
        name="pytest.test",
        start_ns=100,
        end_ns=200,
        attributes={"ci.span.kind": "test", "test.nodeid": f"t.py::test_{index}"},
    )


def test_flush_sends_command_spans_before_test_spans(monkeypatch, tmp_path):
    # Spool files are read in name order, and a command span's file can sort
    # after the pytest process's. Sent last, it was the span a deadline dropped,
    # leaving every uploaded test without its parent.
    monkeypatch.setenv("CI_INFRA_OTEL_SPOOL_DIR", str(tmp_path))
    (tmp_path / "spans-1.jsonl").write_text(
        "\n".join(json.dumps(ci_otel.asdict(_test_span(i))) for i in range(3)) + "\n"
    )
    (tmp_path / "spans-2.jsonl").write_text(json.dumps(ci_otel.asdict(_span())) + "\n")
    uploaded = []
    monkeypatch.setattr(
        ci_otel, "export_spans", lambda spans, timeout: uploaded.extend(spans) or True
    )

    assert ci_otel.flush_spans() is True
    assert [span.name for span in uploaded] == ["ci.command"] + ["pytest.test"] * 3


@pytest.mark.parametrize(
    ("spans", "seconds"),
    [(2, 3.0), (5, 3.0 + 2 * 3.0), (200, 20.0)],
)
def test_flush_budget_grows_with_batches_up_to_a_cap(
    monkeypatch, tmp_path, spans, seconds
):
    # Two spans per batch: 2 spans is one batch and keeps the base budget,
    # 5 spans is three batches, 200 spans would exceed the cap.
    monkeypatch.setenv("CI_INFRA_OTEL_SPOOL_DIR", str(tmp_path))
    monkeypatch.setattr(ci_otel, "MAX_BATCH_SIZE", 2)
    assert ci_otel.record_spans([_test_span(i) for i in range(spans)]) is True
    budgets = []
    monkeypatch.setattr(
        ci_otel, "export_spans", lambda spans, timeout: budgets.append(timeout) or True
    )

    assert ci_otel.flush_spans() is True
    assert budgets == [pytest.approx(seconds)]


def test_slow_uploads_land_every_batch_within_the_flush_budget(monkeypatch, tmp_path):
    # Each upload takes 0.3 s and there are three batches: 0.9 s in all, over
    # the 0.5 s base budget that used to cover the whole flush.
    monkeypatch.setenv("BUILDKITE", "true")
    monkeypatch.setenv("CI_INFRA_OTEL_SPOOL_DIR", str(tmp_path))
    monkeypatch.setattr(ci_otel, "MAX_BATCH_SIZE", 2)
    monkeypatch.setattr(ci_otel, "FLUSH_SECONDS", 0.5)
    monkeypatch.setattr(ci_otel, "FLUSH_SECONDS_PER_EXTRA_BATCH", 0.4)
    monkeypatch.setattr(ci_otel, "_oidc_token", lambda deadline: "token")
    assert ci_otel.record_spans([_test_span(i) for i in range(5)]) is True
    assert ci_otel.record_spans([_span()]) is True
    batches = []

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def slow_upload(request, timeout):
        time.sleep(0.3)
        batches.append(request.data)
        return Response()

    monkeypatch.setattr(ci_otel.urllib.request, "urlopen", slow_upload)

    assert ci_otel.flush_spans() is True
    assert len(batches) == 3
    assert list(tmp_path.glob("spans-*.jsonl")) == []


def test_shell_waits_longer_for_the_flush_than_its_own_cap():
    shell = (SCRIPTS_DIR / "ci_otel.sh").read_text()
    flush_line = next(
        line for line in shell.splitlines() if "timeout " in line and "s \\" in line
    )
    seconds = int(flush_line.split("timeout ", 1)[1].split("s", 1)[0])
    assert seconds > ci_otel.FLUSH_MAX_SECONDS


def test_cli_rejects_bad_arguments_without_traceback(capsys):
    assert ci_otel.main(["bogus"]) == 2
    assert ci_otel.main(["record-command", "too", "short"]) == 2
    assert (
        ci_otel.main(["record-command", "t", "s", "-", "not-an-int", "1", "0", "label"])
        == 1
    )

    stderr = capsys.readouterr().err
    assert "usage:" in stderr
    assert "CI timing helper failed:" in stderr
    assert "Traceback" not in stderr


def test_pytest_spans_are_spooled_incrementally(monkeypatch):
    recorded = []
    monkeypatch.setenv("CI_INFRA_TRACE_ID", "01" * 16)
    monkeypatch.setenv("CI_INFRA_COMMAND_SPAN_ID", "02" * 8)
    monkeypatch.setattr(ci_otel, "TEST_SPOOL_BATCH_SIZE", 1)
    monkeypatch.setattr(
        ci_otel, "record_spans", lambda spans: recorded.extend(spans) or True
    )
    ci_otel._test_runs.clear()
    ci_otel._test_spans.clear()
    ci_otel._test_runs["test_sample.py::test_one"] = (time.time_ns(), "passed")

    ci_otel.pytest_runtest_logfinish("test_sample.py::test_one", ("", 0, ""))

    assert len(recorded) == 1
    assert ci_otel._test_spans == []


def test_shell_wrapper_records_commands_without_changing_shell_state(tmp_path):
    first = f"ci_otel_start 1 {_quoted('export VALUE=ready')}"
    second = f"ci_otel_start 2 {_quoted('check VALUE')}"
    shell = (
        f'. "{SCRIPTS_DIR / "ci_otel.sh"}"; {first}; '
        f"export VALUE=ready; ci_otel_finish 0; {second}; "
        'test "$VALUE" = ready; ci_otel_finish 0'
    )

    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
            "CI_INFRA_OTEL_SPOOL_DIR": str(tmp_path),
        },
    )

    assert result.returncode == 0, result.stderr
    records = "".join(path.read_text() for path in tmp_path.glob("spans-*.jsonl"))
    assert "export VALUE=ready" in records
    assert "check VALUE" in records


def test_shell_wrapper_preserves_failure_status(tmp_path):
    shell = (
        f'. "{SCRIPTS_DIR / "ci_otel.sh"}"; '
        f"ci_otel_start 1 {_quoted('false')}; false; status=$?; "
        'ci_otel_finish "$status"; exit "$status"'
    )

    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
            "CI_INFRA_OTEL_SPOOL_DIR": str(tmp_path),
        },
    )

    assert result.returncode == 1


def test_shell_wrapper_does_not_write_bytecode_to_helper_tree(tmp_path):
    helper_dir = tmp_path / "ci-otel"
    shutil.copytree(
        SCRIPTS_DIR,
        helper_dir,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shell = (
        f'. "{helper_dir / "ci_otel.sh"}"; '
        f"ci_otel_start 1 {_quoted('true')}; ci_otel_finish 0"
    )

    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CI_INFRA_OTEL_DIR": str(helper_dir),
            "CI_INFRA_GPU_SAMPLING": "0",
            "CI_INFRA_OTEL_SPOOL_DIR": str(tmp_path / "spans"),
        },
    )

    assert result.returncode == 0, result.stderr
    assert list(helper_dir.rglob("*.pyc")) == []


def test_ci_otel_run_records_command_and_preserves_status(tmp_path):
    shell = (
        f'. "{SCRIPTS_DIR / "ci_otel.sh"}"; '
        f"ci_otel_run 1 {_quoted('true')} true; "
        f"ci_otel_run 2 {_quoted('false')} false; "
        'echo "status=$?"'
    )

    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
            "CI_INFRA_OTEL_SPOOL_DIR": str(tmp_path),
        },
    )

    assert result.returncode == 0, result.stderr
    assert "status=1" in result.stdout
    records = "".join(path.read_text() for path in tmp_path.glob("spans-*.jsonl"))
    assert '"ci.command.index":1' in records
    assert '"ci.command.index":2' in records
    assert '"process.exit.code":0' in records
    assert '"process.exit.code":1' in records


def test_ci_otel_run_fail_open_when_tracing_unavailable(tmp_path):
    shell = (
        f'CI_INFRA_OTEL_DIR="{tmp_path / "missing"}"; export CI_INFRA_OTEL_DIR; '
        f'. "{SCRIPTS_DIR / "ci_otel.sh"}"; '
        f"ci_otel_run 1 {_quoted('echo ran')} echo ran"
    )

    result = subprocess.run(
        ["/bin/sh", "-e", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ran"


def test_ci_otel_run_handles_assignment_prefixed_commands(tmp_path):
    shell = (
        f'. "{SCRIPTS_DIR / "ci_otel.sh"}"; '
        f"ci_otel_run 1 {_quoted('MY_VAR=hello env')} "
        "MY_VAR=hello env"
    )

    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
            "CI_INFRA_OTEL_SPOOL_DIR": str(tmp_path),
        },
    )

    assert result.returncode == 0, result.stderr
    assert "MY_VAR=hello" in result.stdout


def test_missing_helpers_do_not_block_the_test_command(tmp_path):
    output = tmp_path / "ran"
    shell = (
        f'CI_INFRA_OTEL_DIR="{tmp_path / "missing"}"; export CI_INFRA_OTEL_DIR; '
        f'. "{SCRIPTS_DIR / "ci_otel.sh"}"; printf ran > "{output}"'
    )

    result = subprocess.run(
        ["/bin/sh", "-e", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert output.read_text() == "ran"


def test_unset_helper_dir_does_not_block_the_test_command():
    shell = f'unset CI_INFRA_OTEL_DIR; . "{SCRIPTS_DIR / "ci_otel.sh"}"; echo ran'

    result = subprocess.run(
        ["/bin/bash", "-e", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ran"


def test_helper_dir_assignment_is_exported():
    shell = (
        "unset CI_INFRA_OTEL_DIR; "
        f'CI_INFRA_OTEL_DIR="{SCRIPTS_DIR}" . "{SCRIPTS_DIR / "ci_otel.sh"}"; '
        f'/bin/sh -c \'test "$CI_INFRA_OTEL_DIR" = "{SCRIPTS_DIR}"\''
    )

    result = subprocess.run(
        ["/bin/sh", "-c", shell], check=False, capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("failure", ["new-context", "record-command"])
def test_helper_failure_cannot_change_job_status(tmp_path, failure):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_python = fake_bin / "python3"
    fake_python.write_text(
        "#!/bin/sh\n"
        '[ "$1" = "-c" ] && exit 0\n'
        '[ "$2" = "new-context" ] && {\n'
        '  [ "$CI_OTEL_TEST_FAILURE" = "new-context" ] && exit 99\n'
        '  echo "01010101010101010101010101010101 0202020202020202 - 1"\n'
        "  exit 0\n"
        "}\n"
        '[ "$2" = "record-command" ] && exit 99\n'
        "exit 99\n"
    )
    fake_python.chmod(0o755)
    shell = (
        f'PATH="{fake_bin}:$PATH"; . "{SCRIPTS_DIR / "ci_otel.sh"}"; '
        f"ci_otel_start 1 {_quoted('true')}; ci_otel_finish 0; echo ran"
    )

    result = subprocess.run(
        ["/bin/sh", "-e", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
            "CI_INFRA_OTEL_RUNTIME_DIR": str(tmp_path / "runtime"),
            "CI_OTEL_TEST_FAILURE": failure,
        },
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ran"


def test_flush_failure_preserves_job_status(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_python = fake_bin / "python3"
    fake_python.write_text("#!/bin/sh\nexit 99\n")
    fake_python.chmod(0o755)

    def run(status: int):
        shell = (
            f'. "{SCRIPTS_DIR / "ci_otel.sh"}"; '
            f'PATH="{fake_bin}"; export PATH; exit {status}'
        )
        return subprocess.run(
            ["/bin/sh", "-c", shell],
            check=False,
            capture_output=True,
            text=True,
            env={**os.environ, "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR)},
        )

    assert run(0).returncode == 0
    assert run(7).returncode == 7


def test_shell_wrapper_uses_private_trace_ids(tmp_path):
    shell = (
        f'. "{SCRIPTS_DIR / "ci_otel.sh"}"; '
        f"ci_otel_start 1 {_quoted('true')}; "
        'expected="$CI_INFRA_TRACE_ID"; '
        "CI_INFRA_TRACE_ID=corrupted; CI_INFRA_COMMAND_SPAN_ID=corrupted; "
        'ci_otel_finish 0; printf "%s" "$expected"'
    )

    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
            "CI_INFRA_OTEL_SPOOL_DIR": str(tmp_path),
        },
    )

    assert result.returncode == 0, result.stderr
    record = json.loads(next(tmp_path.glob("spans-*.jsonl")).read_text())
    assert record["trace_id"] == result.stdout
    assert record["span_id"] != "corrupted"


def test_shell_setup_is_idempotent(tmp_path):
    runtime = tmp_path / "runtime"
    shell = (
        f'. "{SCRIPTS_DIR / "ci_otel.sh"}"; '
        f'. "{SCRIPTS_DIR / "ci_otel.sh"}"; '
        'printf "%s\n%s" "$PATH" "$CI_INFRA_OTEL_SHIM_PATHS"'
    )

    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
            "CI_INFRA_OTEL_RUNTIME_DIR": str(runtime),
        },
    )

    assert result.returncode == 0, result.stderr
    path, shim_paths = result.stdout.splitlines()
    assert path.split(":").count(str(runtime / "bin")) == 1
    assert shim_paths.split(":").count(str(runtime / "bin")) == 1


def test_helper_owned_runtime_is_removed_on_exit(tmp_path):
    runtime_file = tmp_path / "runtime"
    shell = (
        f'. "{SCRIPTS_DIR / "ci_otel.sh"}"; '
        f'printf "%s" "$CI_INFRA_OTEL_RUNTIME_DIR" > "{runtime_file}"'
    )

    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR)},
    )

    assert result.returncode == 0, result.stderr
    assert not Path(runtime_file.read_text()).exists()


def test_caller_owned_runtime_is_preserved(tmp_path):
    runtime = tmp_path / "runtime"
    shell = f'. "{SCRIPTS_DIR / "ci_otel.sh"}"'

    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
            "CI_INFRA_OTEL_RUNTIME_DIR": str(runtime),
        },
    )

    assert result.returncode == 0, result.stderr
    assert runtime.exists()


def test_pytest_shim_recovers_from_stale_recorded_path(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    real_pytest = bin_dir / "pytest"
    real_pytest.write_text("#!/bin/sh\nprintf 'CURRENT-PYTEST'")
    real_pytest.chmod(0o755)

    result = subprocess.run(
        [str(SCRIPTS_DIR / "ci_pytest.sh"), "--version"],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": str(bin_dir),
            "CI_INFRA_OTEL_REAL_PYTEST": "/missing/pytest",
        },
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == "CURRENT-PYTEST"


def test_path_change_after_source_uses_new_pytest(tmp_path):
    old_bin = tmp_path / "old"
    new_bin = tmp_path / "new"
    runtime = tmp_path / "runtime"
    old_bin.mkdir()
    new_bin.mkdir()
    for directory, output in ((old_bin, "OLD"), (new_bin, "NEW")):
        executable = directory / "pytest"
        executable.write_text(f"#!/bin/sh\nprintf '{output}'")
        executable.chmod(0o755)
    shell = (
        f'PATH="{old_bin}:$PATH"; . "{SCRIPTS_DIR / "ci_otel.sh"}"; '
        f'PATH="{new_bin}:$PATH"; hash -r; pytest'
    )

    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
            "CI_INFRA_OTEL_RUNTIME_DIR": str(runtime),
        },
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == "NEW"


def test_pytest_shim_records_distinct_test_intervals_with_pythonpath_override(
    tmp_path,
):
    test_file = tmp_path / "test_sample.py"
    test_file.write_text(
        "import time\n"
        "def test_first(): time.sleep(0.02)\n"
        "def test_second(): time.sleep(0.02)\n"
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pytest_executable = bin_dir / "pytest"
    pytest_executable.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -m pytest "$@"\n'
    )
    pytest_executable.chmod(0o755)
    shell = (
        f'. "{SCRIPTS_DIR / "ci_otel.sh"}"\n'
        f"ci_otel_start 1 {_quoted('pytest tests')}\n"
        f"PYTHONPATH={shlex.quote(str(workspace))} "
        f"pytest -q {shlex.quote(str(test_file))}\n"
        "status=$?\n"
        'ci_otel_finish "$status"\n'
        'exit "$status"'
    )

    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
            "CI_INFRA_OTEL_SPOOL_DIR": str(tmp_path / "spans"),
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "PYTEST_ADDOPTS": "",
        },
    )

    assert result.returncode == 0, result.stderr
    records = [
        json.loads(line)
        for path in (tmp_path / "spans").glob("spans-*.jsonl")
        for line in path.read_text().splitlines()
    ]
    tests = [record for record in records if record["name"] == "pytest.test"]
    assert len(tests) == 2
    assert tests[0]["start_ns"] < tests[1]["start_ns"]
    assert tests[0]["end_ns"] <= tests[1]["start_ns"]


def test_pytest_plugin_failure_cannot_fail_pytest(tmp_path):
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_sample(): assert True\n")

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "ci_otel", str(test_file)],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHONPATH": str(SCRIPTS_DIR),
            "CI_INFRA_TRACE_ID": "01" * 16,
            "CI_INFRA_COMMAND_SPAN_ID": "02" * 8,
            "CI_INFRA_OTEL_SPOOL_DIR": "/dev/null/spans",
        },
    )

    assert result.returncode == 0, result.stderr
    assert "1 passed" in result.stdout


def test_gpu_samples_preserve_zero_and_omit_unsupported_metrics(monkeypatch):
    monkeypatch.delenv("VLLM_CI_HAMI_GPUMEM_MIB", raising=False)
    monkeypatch.delenv("BUILDKITE_AGENT_META_DATA_QUEUE", raising=False)
    events = ci_gpu.parse_samples(
        "0, GPU-a, H200, 0, 1024, 2048, Disabled\n"
        "1, GPU-b, H200, [N/A], [N/A], 2048, Disabled\n"
        "2, GPU-c, H200, 50, 1024, 2048, Enabled\n"
        "3, GPU-d, H200, NaN, -1, inf, Disabled\n",
        1234,
    )
    assert len(events) == 4
    assert events[0]["attributes"]["gpu.utilization"] == 0
    assert events[0]["attributes"]["gpu.memory.used"] == 1024**3
    for event in events[1:]:
        assert "gpu.utilization" not in event["attributes"]
        assert "gpu.memory.used" not in event["attributes"]
    assert events[2]["attributes"]["gpu.status"] == "unsupported_mig"
    assert "gpu.memory.total" not in events[2]["attributes"]


@pytest.mark.parametrize(
    "cuda,nvidia,expected",
    [
        ("MIG-a", "GPU-parent", ["MIG-a"]),
        ("0", "MIG-a", ["MIG-a"]),
        ("1,0", "MIG-a,MIG-b", ["MIG-b", "MIG-a"]),
        (None, "MIG-a", ["MIG-a"]),
        ("", "MIG-a", []),
        ("-1", "MIG-a", []),
        ("2", "MIG-a", []),
        ("GPU-parent", "MIG-a", []),
        ("0", "all", []),
    ],
)
def test_mig_assignment_obeys_cuda_visibility(monkeypatch, cuda, nvidia, expected):
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", nvidia)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    if cuda is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cuda)
    assert ci_gpu.visible_mig_devices() == expected


@pytest.mark.parametrize("used", [0, 3 * 1024**3])
def test_mig_memory_uses_assigned_handle_without_parent_metrics(monkeypatch, used):
    handles = []
    closed = []

    def get_handle(uuid):
        handles.append(uuid)
        return "slice-handle"

    def get_memory(handle):
        assert handle == "slice-handle"
        return SimpleNamespace(used=used, total=16 * 1024**3)

    nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: closed.append(True),
        nvmlDeviceGetHandleByUUID=get_handle,
        nvmlDeviceIsMigDeviceHandle=lambda handle: handle == "slice-handle",
        nvmlDeviceGetMemoryInfo=get_memory,
        NVMLError=RuntimeError,
    )
    monkeypatch.setattr(ci_gpu, "load_nvml", lambda: nvml)
    samples = ci_gpu.query_mig_samples(["MIG-a"], 1234)
    assert handles == ["MIG-a"]
    assert closed == [True]
    assert samples[0]["time_ns"] == 1234
    attributes = samples[0]["attributes"]
    assert attributes["gpu.uuid"] == "MIG-a"
    assert attributes["gpu.memory.used"] == used
    assert attributes["gpu.memory.total"] == 16 * 1024**3
    assert "gpu.utilization" not in attributes


@pytest.mark.parametrize("is_mig", [True, False])
def test_mig_memory_never_substitutes_parent_or_permission_failure(monkeypatch, is_mig):
    def unavailable(handle):
        if not is_mig:
            pytest.fail("queried parent memory")
        raise RuntimeError("Insufficient Permissions")

    nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByUUID=lambda uuid: "handle",
        nvmlDeviceIsMigDeviceHandle=lambda handle: is_mig,
        nvmlDeviceGetMemoryInfo=unavailable,
        NVMLError=RuntimeError,
    )
    monkeypatch.setattr(ci_gpu, "load_nvml", lambda: nvml)
    samples = ci_gpu.query_mig_samples(["MIG-a"], 1234)
    if is_mig:
        assert samples[0]["attributes"]["gpu.status"] == "unavailable_mig_memory"
        assert "gpu.memory.used" not in samples[0]["attributes"]
    else:
        assert samples == []


def test_gpu_batches_keep_command_identity_and_survive_spool_roundtrip(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("CI_INFRA_TRACE_ID", "01" * 16)
    monkeypatch.setenv("CI_INFRA_COMMAND_SPAN_ID", "02" * 8)
    monkeypatch.setenv("CI_INFRA_OTEL_SPOOL_DIR", str(tmp_path))
    span = ci_gpu.sample_span(
        ci_gpu.parse_samples("0, GPU-a, H200, 90, 1, 2, Disabled", 1234)
    )
    assert span.parent_span_id == "02" * 8
    assert span.trace_id == "01" * 16
    assert ci_otel.record_spans([span])
    assert ci_otel.load_spans() == [span]
    assert b"ci.gpu.sample" in ci_otel.encode_request([span])


@pytest.mark.parametrize("mig", [False, True])
def test_gpu_query_failures_are_bounded_and_never_synthesize_idle_samples(
    monkeypatch, mig
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-a" if mig else "0")
    calls = []

    def query(*args, **kwargs):
        calls.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired("nvidia-smi", kwargs["timeout"])

    monkeypatch.setattr(ci_gpu.subprocess, "run", query)
    monkeypatch.setattr(ci_gpu, "INTERVAL_SECONDS", 0)
    monkeypatch.setattr(
        ci_gpu, "record_spans", lambda _: pytest.fail("fabricated sample")
    )
    ci_gpu.collect(os.getppid(), threading.Event())
    assert calls == [2, 2, 2]


def test_gpu_periodic_batches_are_bounded_even_when_upload_fails(monkeypatch):
    monkeypatch.setenv("CI_INFRA_TRACE_ID", "01" * 16)
    monkeypatch.setenv("CI_INFRA_COMMAND_SPAN_ID", "02" * 8)
    monkeypatch.setattr(ci_gpu, "BATCH_SECONDS", 0)
    monkeypatch.setattr(ci_gpu, "INTERVAL_SECONDS", 0)
    monkeypatch.setattr(
        ci_gpu.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(
            a, 0, "0, GPU-a, H200, 50, 1, 2, Disabled"
        ),
    )
    stop = threading.Event()
    batches = []

    def upload(spans, timeout_seconds):
        batches.append(spans)
        assert timeout_seconds == 2
        if len(batches) == 3:
            stop.set()
        return False

    monkeypatch.setattr(ci_gpu, "export_spans", upload)
    ci_gpu.collect(os.getppid(), stop)
    assert [len(batch[0].events) for batch in batches] == [1, 1, 1]


def _write_executable(path: Path, body: str) -> None:
    path.write_text(f"#!/bin/sh\n{body}")
    path.chmod(0o755)


@pytest.mark.parametrize(
    "workspace_owner,has_workspace,expected_ids",
    [
        ("997 996", True, "997 996"),
        # Kubernetes pods check out as root, or have no /workdir at all.
        ("0 0", True, "65534 65534"),
        ("997 996", False, "65534 65534"),
    ],
)
def test_root_shell_runs_gpu_sampler_unprivileged(
    tmp_path, workspace_owner, has_workspace, expected_ids
):
    bin_dir = tmp_path / "bin"
    workspace = tmp_path / "workdir"
    runtime = tmp_path / "runtime"
    log = tmp_path / "calls.log"
    bin_dir.mkdir()
    if has_workspace:
        workspace.mkdir()

    _write_executable(
        bin_dir / "id",
        '[ "$1" = "-u" ] && { echo 0; exit 0; }; exec /usr/bin/id "$@"\n',
    )
    _write_executable(
        bin_dir / "stat",
        f"printf '%s\\n' '{workspace_owner}'\n",
    )
    for command in ("chown", "chmod"):
        _write_executable(bin_dir / command, "exit 0\n")
    _write_executable(
        bin_dir / "setpriv",
        'printf "setpriv %s\\n" "$*" >> "$CI_OTEL_TEST_LOG"\n'
        'while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do shift; done\n'
        '[ "$#" -gt 0 ] && shift\n'
        'exec "$@"\n',
    )
    _write_executable(
        bin_dir / "python3",
        '[ "$1" = "-BES" ] || [ "$1" = "-IBS" ] && shift\n'
        '[ "$1" = "-c" ] && exit 0\n'
        '[ "$2" = "new-context" ] && {\n'
        '  echo "01010101010101010101010101010101 0202020202020202 - 1"\n'
        "  exit 0\n"
        "}\n"
        'case "$1" in *ci_gpu.py) echo gpu >> "$CI_OTEL_TEST_LOG";; esac\n'
        "exit 0\n",
    )
    _write_executable(bin_dir / "nvidia-smi", "exit 0\n")
    shell = (
        f'. "{SCRIPTS_DIR / "ci_otel.sh"}"; '
        f"ci_otel_start 1 {_quoted('true')}; ci_otel_finish 0"
    )

    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
            "CI_INFRA_OTEL_RUNTIME_DIR": str(runtime),
            "CI_INFRA_OTEL_WORKSPACE_DIR": str(workspace),
            "CI_OTEL_TEST_LOG": str(log),
        },
    )

    assert result.returncode == 0, result.stderr
    calls = log.read_text() if log.exists() else ""
    uid, gid = expected_ids.split()
    expected = f"--reuid={uid} --regid={gid} --clear-groups --no-new-privs --"
    assert calls.count("setpriv") == 2
    assert calls.count(expected) == 2
    assert "gpu" in calls
    assert "non-root GPU sampler unavailable" not in result.stderr


def test_root_shell_skips_sampler_it_cannot_drop_privileges_for(tmp_path):
    """Without setpriv the sampler would run as root, so it does not run."""
    bin_dir = tmp_path / "bin"
    log = tmp_path / "calls.log"
    bin_dir.mkdir()
    _write_executable(
        bin_dir / "id",
        '[ "$1" = "-u" ] && { echo 0; exit 0; }; exec /usr/bin/id "$@"\n',
    )
    _write_executable(
        bin_dir / "python3",
        '[ "$1" = "-BES" ] || [ "$1" = "-IBS" ] && shift\n'
        '[ "$1" = "-c" ] && exit 0\n'
        '[ "$2" = "new-context" ] && {\n'
        '  echo "01010101010101010101010101010101 0202020202020202 - 1"\n'
        "  exit 0\n"
        "}\n"
        'case "$1" in *ci_gpu.py) echo gpu >> "$CI_OTEL_TEST_LOG";; esac\n'
        "exit 0\n",
    )
    _write_executable(bin_dir / "nvidia-smi", "exit 0\n")
    # A PATH without setpriv but with the coreutils the wrapper needs.
    for tool in ("sh", "env", "mktemp", "mkdir", "rm", "ln", "readlink", "kill"):
        found = shutil.which(tool)
        if found:
            (bin_dir / tool).symlink_to(found)
    shell = (
        f'. "{SCRIPTS_DIR / "ci_otel.sh"}"; '
        f"ci_otel_start 1 {_quoted('true')}; ci_otel_finish 0"
    )

    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": str(bin_dir),
            "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
            "CI_INFRA_OTEL_RUNTIME_DIR": str(tmp_path / "runtime"),
            "CI_OTEL_TEST_LOG": str(log),
        },
    )

    assert result.returncode == 0, result.stderr
    assert not log.exists()
    assert "non-root GPU sampler unavailable" in result.stderr


@pytest.mark.parametrize("sampling", ["1", "0"])
def test_gpu_sampler_stops_with_command_and_preserves_failure_status(
    tmp_path, sampling
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    smi = bin_dir / "nvidia-smi"
    smi.write_text('#!/bin/sh\necho "0, GPU-a, H200, 70, 1024, 2048, Disabled"\n')
    smi.chmod(0o755)
    # Keep the spool for inspection, and avoid any network upload.
    shell = (
        f'. "{SCRIPTS_DIR / "ci_otel.sh"}"\n'
        "ci_otel_run 1 workload sh -c 'sleep 1.3; exit 7'\n"
        "exit $?"
    )
    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        capture_output=True,
        text=True,
        timeout=8,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "BUILDKITE": "false",
            "CI_INFRA_GPU_SAMPLING": sampling,
            "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
            "CI_INFRA_OTEL_RUNTIME_DIR": str(tmp_path / "runtime"),
            "CI_INFRA_OTEL_SPOOL_DIR": str(tmp_path / "spans"),
        },
    )
    assert result.returncode == 7, result.stderr
    records = [
        json.loads(line)
        for path in (tmp_path / "spans").glob("spans-*.jsonl")
        for line in path.read_text().splitlines()
    ]
    command = next(record for record in records if record["name"] == "ci.command")
    batches = [record for record in records if record["name"] == "ci.gpu.samples"]
    assert bool(batches) == (sampling == "1")
    if batches:
        assert batches[0]["parent_span_id"] == command["span_id"]
        assert all(
            command["start_ns"] <= event["time_ns"] <= command["end_ns"]
            for event in batches[0]["events"]
        )


@pytest.mark.parametrize("is_mig", [True, False])
def test_cdi_discovery_uses_only_cuda_visible_uuids(monkeypatch, is_mig):
    identifiers = []

    def get_count(output):
        output._obj.value = 1
        return 0

    def get_device(output, index):
        assert index == 0
        output._obj.value = 7
        return 0

    def get_uuid(output, device):
        assert device.value == 7
        output._obj[:] = bytes(range(16))
        return 0

    driver = SimpleNamespace(
        cuInit=lambda flags: 0,
        cuDeviceGetCount=get_count,
        cuDeviceGet=get_device,
        cuDeviceGetUuid_v2=get_uuid,
    )
    monkeypatch.setattr(ci_gpu.ctypes, "CDLL", lambda _: driver)
    nvml = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetHandleByUUID=lambda value: identifiers.append(value) or "handle",
        nvmlDeviceIsMigDeviceHandle=lambda handle: is_mig,
        NVMLError=RuntimeError,
    )
    monkeypatch.setattr(ci_gpu, "load_nvml", lambda: nvml)
    expected = "MIG-00010203-0405-0607-0809-0a0b0c0d0e0f"
    assert ci_gpu.cuda_visible_mig_devices() == ([expected] if is_mig else [])
    assert identifiers == [expected]


@pytest.mark.parametrize("discovery_fails", [False, True])
def test_cdi_sampling_switches_to_slice_or_keeps_unknown(monkeypatch, discovery_fails):
    monkeypatch.setenv("CI_INFRA_TRACE_ID", "01" * 16)
    monkeypatch.setenv("CI_INFRA_COMMAND_SPAN_ID", "02" * 8)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "void")
    monkeypatch.setattr(ci_gpu, "INTERVAL_SECONDS", 0)
    stop = threading.Event()
    commands = []
    records = []

    def query(command, **kwargs):
        assert kwargs["timeout"] == ci_gpu.QUERY_TIMEOUT_SECONDS
        commands.append(command)
        if "--discover-mig" in command:
            if discovery_fails:
                raise subprocess.TimeoutExpired(command, 2)
            return SimpleNamespace(stdout='["MIG-assigned"]')
        if len(commands) == 4:
            stop.set()
        if "--query-mig" in command:
            assert command[-1] == "MIG-assigned"
            return SimpleNamespace(
                stdout=json.dumps(
                    [
                        {
                            "time_ns": 2,
                            "name": "ci.gpu.sample",
                            "attributes": {
                                "gpu.uuid": "MIG-assigned",
                                "gpu.memory.used": 123,
                            },
                        }
                    ]
                )
            )
        return SimpleNamespace(stdout="0, GPU-parent, H200, 99, 100, 200, Enabled")

    monkeypatch.setattr(ci_gpu.subprocess, "run", query)
    monkeypatch.setattr(ci_gpu, "record_spans", lambda spans: records.extend(spans))
    ci_gpu.collect(os.getppid(), stop)
    assert sum("--discover-mig" in command for command in commands) == 1
    attributes = [event["attributes"] for span in records for event in span.events]
    if discovery_fails:
        assert all("gpu.memory.used" not in event for event in attributes)
    else:
        assert any(event.get("gpu.memory.used") == 123 for event in attributes)
        assert all(event["gpu.uuid"] == "MIG-assigned" for event in attributes)


def test_bundled_nvml_load_does_not_import_vllm_or_torch(tmp_path):
    # Match test images: the collector is outside the installed vLLM package.
    helper = tmp_path / "ci_gpu_relocated.py"
    helper.write_text((SCRIPTS_DIR / "ci_gpu.py").read_text())
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import ci_gpu_relocated as ci_gpu; "
                "binding = ci_gpu.load_nvml(); "
                "assert callable(binding.nvmlDeviceGetMemoryInfo); "
                "assert 'vllm' not in sys.modules; assert 'torch' not in sys.modules"
            ),
        ],
        env={**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{SCRIPTS_DIR}"},
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0, result.stderr


def test_hami_reports_only_matching_slice_memory(monkeypatch):
    monkeypatch.delenv("BUILDKITE_AGENT_META_DATA_QUEUE", raising=False)
    monkeypatch.setenv("VLLM_CI_HAMI_GPUMEM_MIB", "90000")
    events = ci_gpu.parse_samples(
        "0, GPU-a, NVIDIA B200, 87, 0, 90000, Disabled\n"
        "1, GPU-b, NVIDIA B200, 99, 5120, 90000, Disabled\n",
        1234,
    )
    first, second = (event["attributes"] for event in events)
    assert first["gpu.memory.used"] == 0
    assert second["gpu.memory.used"] == 5 * 1024**3
    assert second["gpu.memory.total"] == 90000 * 1024**2
    for attrs in (first, second):
        assert attrs["gpu.status"] == "hami_memory_only"
        assert "gpu.utilization" not in attrs


@pytest.mark.parametrize("queue", ["b200-k8s-hami", "h100-k8s-hami"])
@pytest.mark.parametrize(
    "quota,used,total",
    [
        (None, "512", "183359"),
        ("invalid", "512", "73728"),
        ("73728", "512", "183359"),
        ("73728", "73729", "73728"),
        ("73728", "[N/A]", "73728"),
        ("0", "0", "0"),
    ],
)
def test_hami_rejects_unverifiable_memory(monkeypatch, queue, quota, used, total):
    monkeypatch.setenv("BUILDKITE_AGENT_META_DATA_QUEUE", queue)
    if quota is None:
        monkeypatch.delenv("VLLM_CI_HAMI_GPUMEM_MIB", raising=False)
    else:
        monkeypatch.setenv("VLLM_CI_HAMI_GPUMEM_MIB", quota)
    (event,) = ci_gpu.parse_samples(
        f"0, GPU-a, NVIDIA B200, 100, {used}, {total}, Disabled", 1234
    )
    attrs = event["attributes"]
    assert attrs["gpu.status"] == "unavailable_hami_memory"
    assert not {"gpu.memory.used", "gpu.memory.total", "gpu.utilization"} & attrs.keys()


@pytest.mark.parametrize(
    "queue,invalid,expect_samples",
    [
        ("b200-k8s-hami", None, True),
        ("b200-k8s", None, True),
        ("h100-k8s-hami", None, True),
        ("mithril-h100-pool", None, True),
        ("b200-k8s-hami", "CapBnd", False),
        ("h100-k8s-hami", "CapBnd", False),
        ("mithril-h100-pool", "CapBnd", False),
        ("b200-k8s-hami", "NoNewPrivs", False),
        ("h100-k8s-hami", "NoNewPrivs", False),
        ("b200-k8s-hami", "Seccomp", False),
        ("h100-k8s-hami", "Seccomp", False),
        ("b200-k8s-hami", "workdir", False),
        ("h100-k8s-hami", "workdir", False),
        ("b200-k8s-hami", "workspace_dir", False),
        ("h100-k8s-hami", "workspace_dir", False),
        ("mithril-h100-pool", "workspace_dir", False),
        ("b200-k8s-hami", "kubernetes", False),
        ("h100-k8s-hami", "kubernetes", False),
        ("other", None, False),
    ],
)
def test_restricted_k8s_pod_sampler(tmp_path, queue, invalid, expect_samples):
    # Model the restricted pod even on non-Linux test hosts.
    profile = {"CapBnd": "0000000001004000", "NoNewPrivs": "1", "Seccomp": "2"}
    if invalid in profile:
        profile[invalid] = "00000000a80425fb" if invalid == "CapBnd" else "0"
    status = tmp_path / "status"
    status.write_text("".join(f"{k}:\t{v}\n" for k, v in profile.items()))
    workdir = tmp_path / "workdir"
    if invalid == "workdir":
        workdir.mkdir()
    workspace_dir = tmp_path / "custom-workspace"
    if invalid == "workspace_dir":
        workspace_dir.mkdir()
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(
        (SCRIPTS_DIR / "ci_otel.sh")
        .read_text()
        .replace("/proc/self/status", str(status))
        .replace("/workdir", str(workdir))
    )
    for tool in ("chown", "setpriv"):
        _write_executable(tmp_path / tool, "echo forbidden >&2; exit 1\n")
    _write_executable(tmp_path / "id", "echo 0\n")
    hami = queue.endswith("-hami")
    total = 73728 if hami else 183359
    # The second query means the sampler has consumed the first reading.
    _write_executable(
        tmp_path / "nvidia-smi",
        "if [ -e queried ]; then touch sampled; else touch queried; fi\n"
        f'echo "0, GPU-a, NVIDIA B200, 87, 512, {total}, Disabled"\n',
    )
    env = {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "BUILDKITE": "false",
        "BUILDKITE_AGENT_META_DATA_QUEUE": queue,
        "KUBERNETES_SERVICE_HOST": "" if invalid == "kubernetes" else "10.0.0.1",
        "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
        "CI_INFRA_OTEL_RUNTIME_DIR": str(tmp_path / "runtime"),
    }
    if invalid == "workspace_dir":
        env["CI_INFRA_OTEL_WORKSPACE_DIR"] = str(workspace_dir)
    if hami:
        env["VLLM_CI_HAMI_GPUMEM_MIB"] = str(total)
    shell = f"""
        . "{wrapper}"
        ci_otel_start 1 workload
        while [ ! -e sampled ] && kill -0 "$_CI_INFRA_GPU_PID" 2>/dev/null; do
            sleep 0.05
        done
        exit 7
    """
    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=8,
        env=env,
    )
    assert result.returncode == 7, result.stderr
    records = [
        json.loads(line)
        for path in (tmp_path / "runtime/spans").glob("spans-*.jsonl")
        for line in path.read_text().splitlines()
    ]
    command = next(r for r in records if r["name"] == "ci.command")
    batches = [r for r in records if r["name"] == "ci.gpu.samples"]
    assert bool(batches) == expect_samples, result.stderr
    assert ("sampling disabled" in result.stderr) == (not expect_samples)
    if expect_samples:
        assert "forbidden" not in result.stderr
        assert batches[0]["parent_span_id"] == command["span_id"]
        attrs = batches[0]["events"][0]["attributes"]
        assert attrs["gpu.memory.used"] == 512 * 1024**2
        assert attrs["gpu.memory.total"] == total * 1024**2
        assert attrs.get("gpu.utilization") == (None if hami else 87)


@pytest.mark.parametrize("mode", ["direct-mig", "cdi-mig"])
def test_restricted_sampler_preserves_isolation_flags_for_mig_subprocesses(
    tmp_path, mode
):
    sentinel = tmp_path / "hook-ran"
    evil_dir = tmp_path / "evil"
    evil_dir.mkdir()
    (evil_dir / "sitecustomize.py").write_text(
        f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('pwned')\n"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(
        bin_dir / "nvidia-smi",
        'echo "0, GPU-parent, H100, 99, 100, 200, Enabled"\n',
    )
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PYTHONPATH": str(evil_dir),
        "BUILDKITE": "false",
        "CI_INFRA_TRACE_ID": "01" * 16,
        "CI_INFRA_COMMAND_SPAN_ID": "02" * 8,
        "CI_INFRA_OTEL_SPOOL_DIR": str(tmp_path / "spans"),
    }
    env.pop("CUDA_VISIBLE_DEVICES", None)
    if mode == "direct-mig":
        env["NVIDIA_VISIBLE_DEVICES"] = "MIG-00010203-0405-0607-0809-0a0b0c0d0e0f"
    else:
        env["NVIDIA_VISIBLE_DEVICES"] = "void"

    driver = f"""
import sys, threading
from types import SimpleNamespace
sys.path.insert(0, {str(SCRIPTS_DIR)!r})
import ci_gpu
ci_gpu.INTERVAL_SECONDS = 0
stop = threading.Event()
seen = []
orig_run = ci_gpu.subprocess.run
def wrapped_run(cmd, **kwargs):
    seen.append(cmd)
    if cmd and cmd[0] == sys.executable:
        assert "-B" in cmd and "-E" in cmd and "-S" in cmd, cmd
        res = orig_run(cmd, **{{**kwargs, "check": False}})
        if "--discover-mig" in cmd:
            return SimpleNamespace(
                stdout='["MIG-00010203-0405-0607-0809-0a0b0c0d0e0f"]'
            )
        stop.set()
        if res.returncode != 0:
            raise ci_gpu.subprocess.CalledProcessError(res.returncode, cmd)
        return res
    return orig_run(cmd, **kwargs)
ci_gpu.subprocess.run = wrapped_run
ci_gpu.collect(ci_gpu.os.getppid(), stop)
py_cmds = [c for c in seen if c and c[0] == sys.executable]
assert py_cmds, seen
if {mode!r} == "cdi-mig":
    assert any("--discover-mig" in c for c in py_cmds), py_cmds
assert any("--query-mig" in c for c in py_cmds), py_cmds
"""
    result = subprocess.run(
        [sys.executable, "-BES", "-c", driver],
        capture_output=True,
        text=True,
        timeout=8,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert not sentinel.exists()


@pytest.mark.parametrize("mode", ["direct-mig", "cdi-mig"])
def test_restricted_shell_launcher_blocks_hostile_pythonpath(tmp_path, mode):
    sentinel = tmp_path / "launcher-hook-ran"
    cwd_sentinel = tmp_path / "cwd-hook-ran"
    evil_dir = tmp_path / "evil"
    evil_dir.mkdir()
    (evil_dir / "sitecustomize.py").write_text(
        f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('pwned')\n"
    )
    # Shadowing module in cwd must not be imported during -IBS -c init.
    (tmp_path / "json.py").write_text(
        f"from pathlib import Path\nPath({str(cwd_sentinel)!r}).write_text('cwd')\n"
    )
    status = tmp_path / "status"
    status.write_text("CapBnd:\t0000000001004000\nNoNewPrivs:\t1\nSeccomp:\t2\n")
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(
        (SCRIPTS_DIR / "ci_otel.sh")
        .read_text()
        .replace("/proc/self/status", str(status))
        .replace("/workdir", str(tmp_path / "absent-workdir"))
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("chown", "setpriv"):
        _write_executable(bin_dir / tool, "echo forbidden >&2; exit 1\n")
    _write_executable(bin_dir / "id", "echo 0\n")
    _write_executable(
        bin_dir / "nvidia-smi",
        'touch queried\necho "0, GPU-parent, H100, 99, 100, 200, Enabled"\n',
    )
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PYTHONPATH": str(evil_dir),
        "BUILDKITE": "false",
        "BUILDKITE_AGENT_META_DATA_QUEUE": "h100-k8s-hami",
        "KUBERNETES_SERVICE_HOST": "10.0.0.1",
        "CI_INFRA_OTEL_DIR": str(SCRIPTS_DIR),
        "CI_INFRA_OTEL_RUNTIME_DIR": str(tmp_path / "runtime"),
        "NVIDIA_VISIBLE_DEVICES": (
            "MIG-00010203-0405-0607-0809-0a0b0c0d0e0f"
            if mode == "direct-mig"
            else "void"
        ),
    }
    shell = f"""
        . "{wrapper}"
        ci_otel_start 1 workload
        [ -n "${{_CI_INFRA_GPU_PID:-}}" ] || exit 99
        i=0
        while [ "$i" -lt 40 ]; do
            if [ "{mode}" = "cdi-mig" ] && [ -e queried ]; then
                sleep 0.3
                break
            fi
            if ! kill -0 "$_CI_INFRA_GPU_PID" 2>/dev/null; then
                break
            fi
            sleep 0.05
            i=$((i + 1))
        done
        exit 0
    """
    result = subprocess.run(
        ["/bin/sh", "-c", shell],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=8,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "sampling disabled" not in result.stderr
    assert "tracing unavailable" not in result.stderr
    if mode == "cdi-mig":
        assert (tmp_path / "queried").exists()
    assert not sentinel.exists()
    assert not cwd_sentinel.exists()


@pytest.mark.parametrize(
    ("body", "expected_flag"),
    [
        (
            b'{"message":"Token is missing permission request_oidc_tokens SECRET123"}',
            "yes",
        ),
        (b'{"message":"Forbidden SECRET456"}', "no"),
        (b"x" * 4097, "unknown"),
    ],
)
def test_export_logs_oidc_403_scope_flag_without_leaking_body(
    monkeypatch, capsys, body, expected_flag
):
    import io
    import urllib.error

    monkeypatch.setenv("BUILDKITE", "true")
    monkeypatch.setenv("BUILDKITE_AGENT_ACCESS_TOKEN", "bk-secret-token")
    monkeypatch.setenv("BUILDKITE_JOB_ID", "job-1")

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 403, "Forbidden", {}, io.BytesIO(body)
        )

    monkeypatch.setattr(ci_otel.urllib.request, "urlopen", fake_urlopen)

    assert ci_otel.export_spans([_span()]) is False
    stderr = capsys.readouterr().err
    assert (
        f"CI timing upload skipped: oidc HTTP 403 "
        f"(missing_request_oidc_tokens={expected_flag})"
    ) in stderr
    assert "SECRET123" not in stderr
    assert "SECRET456" not in stderr
    assert "bk-secret-token" not in stderr


def test_export_logs_otlp_http_stage_and_status_without_body(monkeypatch, capsys):
    import io
    import urllib.error

    monkeypatch.setenv("BUILDKITE", "true")
    monkeypatch.setattr(ci_otel, "_oidc_token", lambda deadline: "oidc-secret-jwt")

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            401,
            "Unauthorized",
            {},
            io.BytesIO(b"INTERNAL_OTLP_BODY"),
        )

    monkeypatch.setattr(ci_otel.urllib.request, "urlopen", fake_urlopen)

    assert ci_otel.export_spans([_span()]) is False
    stderr = capsys.readouterr().err
    assert "CI timing upload skipped: otlp HTTP 401" in stderr
    assert "INTERNAL_OTLP_BODY" not in stderr
    assert "oidc-secret-jwt" not in stderr


def test_load_nvml_under_bes_uses_trusted_sysconfig_and_ignores_untrusted_paths(
    tmp_path,
):
    """Under -BES, load_nvml resolves vllm from sysconfig, not cwd/PYTHONPATH."""
    trusted_lib = tmp_path / "trusted_site"
    trusted_nvml = trusted_lib / "vllm" / "third_party" / "pynvml.py"
    trusted_nvml.parent.mkdir(parents=True)
    trusted_nvml.write_text('MARKER = "trusted"\n')

    evil_dir = tmp_path / "evil"
    evil_nvml = evil_dir / "vllm" / "third_party" / "pynvml.py"
    evil_nvml.parent.mkdir(parents=True)
    evil_nvml.write_text('raise RuntimeError("untrusted PYTHONPATH loaded")\n')
    (evil_dir / "sitecustomize.py").write_text(
        'raise RuntimeError("untrusted sitecustomize loaded")\n'
    )

    cwd_nvml = tmp_path / "vllm" / "third_party" / "pynvml.py"
    cwd_nvml.parent.mkdir(parents=True)
    cwd_nvml.write_text('raise RuntimeError("untrusted cwd loaded")\n')

    probe = (
        "import sys, sysconfig; "
        f"sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
        f"sysconfig.get_paths = lambda *a, **k: {{'purelib': {str(trusted_lib)!r}, "
        f"'platlib': {str(trusted_lib)!r}}}; "
        "import ci_gpu; "
        "mod = ci_gpu.load_nvml(); "
        "assert mod.MARKER == 'trusted'; "
        "print(mod.MARKER)"
    )
    result = subprocess.run(
        [sys.executable, "-BES", "-c", probe],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=8,
        env={"PATH": os.environ["PATH"], "PYTHONPATH": str(evil_dir)},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "trusted"
