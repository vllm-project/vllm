# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Exercise setup-time wheel selection without importing torch or running setup."""

import ast
import logging
import os
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from urllib.error import HTTPError, URLError

# setup.py executes setup() on import; load only the wheel utility class.
setup_path = Path(__file__).resolve().parents[2] / "setup.py"
nodes = [
    node
    for node in ast.parse(setup_path.read_text()).body
    if (isinstance(node, ast.ClassDef) and node.name == "precompiled_wheel_utils")
    or (isinstance(node, ast.Import) and node.names[0].name == "re")
]
namespace: dict[str, Any] = {
    "zipfile": zipfile,
    "shutil": shutil,
    "_is_hip": lambda: namespace["VLLM_TARGET_DEVICE"] == "rocm",
    "subprocess": subprocess,
    "os": os,
    "logger": logging.getLogger("setup"),
    "envs": SimpleNamespace(VLLM_DOCKER_BUILD_CONTEXT=False, VLLM_USE_PRECOMPILED=True),
}
exec(
    compile(ast.Module(body=nodes, type_ignores=[]), str(setup_path), "exec"),
    namespace,
)
wheel_utils = namespace["precompiled_wheel_utils"]
WHEEL = {
    "package_name": "vllm",
    "platform_tag": "manylinux_x86_64",
    "path": "wheel.whl",
    "filename": "wheel.whl",
}
NOT_FOUND = HTTPError("url", 404, "missing", Message(), None)


class TestPublishedWheelSearch(unittest.TestCase):
    """Walk back from the merge-base in a real Git repo; only the index is mocked."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.repo)
        self.git("init", "-q")
        self.published = {self.commit("vllm/a.py")}

    def git(self, *args: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
        return subprocess.check_output(["git", *identity, *args], text=True).strip()

    def commit(self, path: str) -> str:
        file = self.repo / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(file.read_text() + "x" if file.exists() else "x")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", path)
        return self.git("rev-parse", "HEAD")

    def search(self, base: str, arch: str = "x86_64") -> str:
        def fetch(commit, variant):
            if commit not in self.published:
                raise NOT_FOUND
            return [WHEEL], "url"

        with patch.object(wheel_utils, "fetch_metadata_for_variant", fetch):
            return wheel_utils.find_published_wheel_commit(base, "cu130", arch)

    def test_published_base_is_used_despite_local_native_edits(self):
        base = self.commit("csrc/ops.cpp")
        self.published.add(base)
        self.commit("csrc/ops.cpp")
        (self.repo / "pyproject.toml").write_text("dirty")
        self.assertEqual(self.search(base), base)

    def test_publication_lag_uses_nearest_published_ancestor(self):
        published = self.commit("vllm/b.py")
        self.published.add(published)
        self.commit("vllm/c.py")
        self.assertEqual(self.search(self.commit("vllm/d.py")), published)

    def test_compiled_changes_since_wheel_are_rejected(self):
        (published,) = self.published
        for path in wheel_utils.WHEEL_BLOCKING_PATHS:
            with self.subTest(path=path):
                self.git("reset", "-q", "--hard", published)
                file = path if "." in path else f"{path}/file"
                with self.assertRaisesRegex(ValueError, file):
                    self.search(self.commit(file))

    def test_rust_changes_since_wheel_only_warn(self):
        (published,) = self.published
        base = self.commit("rust/src/main.rs")
        with self.assertLogs("setup", "WARNING") as logs:
            self.assertEqual(self.search(base), published)
        self.assertIn("rust/src/main.rs", logs.output[0])

    def test_wrong_architecture_is_not_a_match(self):
        with self.assertRaisesRegex(ValueError, "No published precompiled wheel"):
            self.search("HEAD", arch="aarch64")

    def test_search_stops_at_depth_limit(self):
        with patch.object(wheel_utils, "WHEEL_SEARCH_DEPTH", 2):
            self.commit("vllm/b.py")
            with self.assertRaisesRegex(ValueError, "within 2 commits"):
                self.search(self.commit("vllm/c.py"))

    def test_network_and_server_errors_do_not_trigger_walkback(self):
        for error in (
            URLError("offline"),
            HTTPError("url", 503, "busy", Message(), None),
        ):
            with (
                self.subTest(error=error),
                patch.object(
                    wheel_utils, "fetch_metadata_for_variant", side_effect=error
                ) as fetch,
                self.assertRaises(type(error)),
            ):
                wheel_utils.find_published_wheel_commit("HEAD", "cu130", "x86_64")
            fetch.assert_called_once()


class TestDetermineWheelUrl(unittest.TestCase):
    def determine(self, base: str, **env: str):
        with (
            patch.dict(
                os.environ,
                {"VLLM_PRECOMPILED_WHEEL_VARIANT": "cu130", **env},
                clear=True,
            ),
            patch("platform.machine", return_value="x86_64"),
            patch.object(wheel_utils, "is_rocm_system", return_value=False),
            patch.object(
                wheel_utils, "get_base_commit_in_main_branch", return_value=base
            ),
            patch.object(
                wheel_utils,
                "fetch_metadata_for_variant",
                return_value=([WHEEL], "https://wheels.test/"),
            ) as fetch,
            patch.object(
                wheel_utils, "find_published_wheel_commit", return_value="older"
            ) as search,
        ):
            url = wheel_utils.determine_wheel_url()
        return url, fetch, search

    def test_automatic_install_downloads_the_searched_commit(self):
        url, fetch, search = self.determine("base")
        self.assertEqual(url, ("https://wheels.test/wheel.whl", "wheel.whl"))
        search.assert_called_once_with("base", "cu130", "x86_64")
        fetch.assert_called_once_with("older", "cu130")

    def test_search_is_skipped_when_it_cannot_apply(self):
        cases = {
            "nightly fallback": ("nightly", {}, {}),
            "explicit commit": (
                "base",
                {"VLLM_PRECOMPILED_WHEEL_COMMIT": "a" * 40},
                {},
            ),
            "rust only": ("base", {}, {"VLLM_USE_PRECOMPILED": False}),
            "docker": ("base", {}, {"VLLM_DOCKER_BUILD_CONTEXT": True}),
        }
        for name, (base, env, flags) in cases.items():
            with self.subTest(name), patch.dict(vars(namespace["envs"]), flags):
                _, fetch, search = self.determine(base, **env)
                search.assert_not_called()
                commit = env.get("VLLM_PRECOMPILED_WHEEL_COMMIT", base)
                fetch.assert_called_once_with(commit, "cu130")

    def test_explicit_wheel_location_bypasses_selection(self):
        for location in ("/tmp/local.whl", "https://example.com/custom.whl"):
            with self.subTest(location=location):
                url, fetch, search = self.determine(
                    "base", VLLM_PRECOMPILED_WHEEL_LOCATION=location
                )
                self.assertEqual(url, (location, None))
                fetch.assert_not_called()
                search.assert_not_called()


class TestWheelExtraction(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)

    def extract(self, target, members, *, extensions=True):
        with zipfile.ZipFile("test.whl", "w") as wheel:
            wheel.writestr("vllm/spinloop.abi3.so", b"")
            for name, data in members.items():
                wheel.writestr(f"vllm/{name}", data)
        with patch.dict(namespace, VLLM_TARGET_DEVICE=target):
            return wheel_utils.extract_precompiled_and_patch_package(
                "test.whl",
                None,
                extract_extensions=extensions,
                extract_rust_frontend=True,
            )

    def test_reject_before_writing_any_files(self):
        core = {"_C.abi3.so": b""}
        cuda = {**core, "cumem_allocator.abi3.so": b"libcuda.so.1"}
        rocm = {**core, "cumem_allocator.abi3.so": b"libamdhip64.so.7"}
        split = {
            "_C_stable_libtorch.abi3.so": b"",
            "_moe_C_stable_libtorch.abi3.so": b"",
        }
        for target, members in [
            ("cuda", split),
            ("cuda", {**cuda, **split}),
            ("cuda", {**cuda, "_moe_C.abi3.so": b""}),
            ("rocm", {**rocm, "_rocm_C.abi3.so": b""}),
            ("cuda", core),
            ("cuda", rocm),
            ("rocm", cuda),
            ("cpu", cuda),
            ("cuda", {"cumem_allocator.abi3.so": b"libcuda.so.1"}),
        ]:
            with self.subTest(target=target, members=members):
                with self.assertRaisesRegex(ValueError, "precompiled wheel"):
                    self.extract(target, members)
                self.assertFalse(Path("vllm").exists())

    def test_matching_extensions(self):
        for target, extra in [
            ("cuda", {"cumem_allocator.abi3.so": b"libcuda.so.1"}),
            ("rocm", {"cumem_allocator.abi3.so": b"libamdhip64.so.7"}),
            ("cpu", {}),
            ("cpu", {"_C_AVX2.abi3.so": b"", "_C_AVX512.abi3.so": b""}),
            ("cpu", {"_C_SVE128.abi3.so": b"", "_C_SVE256.abi3.so": b""}),
        ]:
            with self.subTest(target=target, extra=extra):
                members = {"_C.abi3.so": b"", **extra}
                patch_data = self.extract(target, members)
                self.assertCountEqual(
                    patch_data["vllm"], ["spinloop.abi3.so", *members]
                )

    def test_rust_only_ignores_native_layout(self):
        rust = {"vllm-rs": b"", "_rust_test.abi3.so": b""}
        data = self.extract(
            "cuda", {**rust, "_C_stable_libtorch.abi3.so": b""}, extensions=False
        )
        self.assertCountEqual(data["vllm"], rust)


if __name__ == "__main__":
    unittest.main()
