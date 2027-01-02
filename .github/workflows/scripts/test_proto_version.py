# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from check_proto_version import check_version, published_schema

FIELD = "float temperature = 1;"
ADDITION = FIELD + " int32 seed = 2;"


class TestProtoVersion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.crate("base", "0.8.0", FIELD)
        published = self.crate("published", "0.7.0", FIELD)
        self.release = self.enterContext(
            patch(
                "check_proto_version.published_schema",
                return_value=("0.7.0", published),
            )
        )

    def crate(self, name: str, version: str, fields: str) -> Path:
        path = self.root / name
        path.mkdir(exist_ok=True)
        (path / "Cargo.toml").write_text(f'[package]\nversion = "{version}"\n')
        (path / "test.proto").write_text(
            f'syntax = "proto3"; package vllm; message Params {{ {fields}\n}}\n'
        )
        return path

    def test_unpublished_bump_does_not_cover_another_change(self):
        with self.assertRaisesRegex(ValueError, "above 0.8.0"):
            check_version(self.base, self.crate("current", "0.8.0", ADDITION))
        self.release.assert_not_called()

    def test_comments_and_formatting_do_not_require_a_bump(self):
        current = self.crate("current", "0.8.0", f"\n  {FIELD} // sampling\n")
        check_version(self.base, current)
        self.release.assert_not_called()

    def test_addition_can_bump_patch(self):
        check_version(self.base, self.crate("current", "0.8.1", ADDITION))

    def test_file_removal_requires_minor(self):
        (self.base / "extra.proto").write_text(
            'syntax = "proto3"; package vllm; message Extra {}'
        )
        with self.assertRaises(subprocess.CalledProcessError):
            check_version(self.base, self.crate("current", "0.8.1", FIELD))
        check_version(self.base, self.crate("current", "0.9.0", FIELD))

    def test_breaks_since_base_require_minor_even_before_publication(self):
        for fields in ("float temperature = 2;", "optional " + FIELD):
            with self.subTest(fields=fields):
                with self.assertRaises(subprocess.CalledProcessError):
                    check_version(self.base, self.crate("current", "0.8.1", fields))
                check_version(self.base, self.crate("current", "0.9.0", fields))

    def test_break_only_visible_against_published_schema(self):
        base = self.crate("base", "0.7.1", "")
        current = self.crate("current", "0.7.2", "int32 seed = 2;")
        with self.assertRaises(subprocess.CalledProcessError):
            check_version(base, current)
        check_version(base, self.crate("current", "0.8.0", "int32 seed = 2;"))

    def test_cannot_reuse_a_published_version_on_an_older_branch(self):
        base = self.crate("base", "0.6.0", FIELD)
        with self.assertRaisesRegex(ValueError, "above 0.7.0"):
            check_version(base, self.crate("current", "0.7.0", ADDITION))

    def test_version_cannot_go_backwards(self):
        with self.assertRaisesRegex(ValueError, "decreased"):
            check_version(self.base, self.crate("current", "0.7.9", FIELD))

    def test_invalid_schema_fails_even_with_minor_bump(self):
        with self.assertRaises(subprocess.CalledProcessError):
            check_version(self.base, self.crate("current", "0.9.0", "invalid"))


class TestPublishedSchema(unittest.TestCase):
    def test_latest_stable_non_yanked_release(self):
        index = io.BytesIO(
            b'{"vers":"0.9.0","yanked":false}\n'
            b'{"vers":"0.10.0","yanked":false}\n'
            b'{"vers":"0.10.1","yanked":true}\n'
            b'{"vers":"0.11.0-rc.1","yanked":false}\n'
        )
        with patch("check_proto_version.urlopen", return_value=index):
            version, url = published_schema()
        self.assertEqual(version, "0.10.0")
        self.assertIn("vllm-proto-0.10.0.crate", url)


if __name__ == "__main__":
    unittest.main()
