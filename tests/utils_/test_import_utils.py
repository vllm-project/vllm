# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import logging
import sys
from unittest.mock import MagicMock, patch

import pytest

from vllm.platforms import current_platform
from vllm.utils.import_utils import (
    PlaceholderModule,
    _has_module,
    has_mooncake_ep,
    import_plugin,
)


def _raises_module_not_found():
    return pytest.raises(ModuleNotFoundError, match="No module named")


def test_placeholder_module_error_handling():
    placeholder = PlaceholderModule("placeholder_1234")

    with _raises_module_not_found():
        int(placeholder)

    with _raises_module_not_found():
        placeholder()

    with _raises_module_not_found():
        _ = placeholder.some_attr

    with _raises_module_not_found():
        # Test conflict with internal __name attribute
        _ = placeholder.name

    # OK to print the placeholder or use it in a f-string
    _ = repr(placeholder)
    _ = str(placeholder)

    # No error yet; only error when it is used downstream
    placeholder_attr = placeholder.placeholder_attr("attr")

    with _raises_module_not_found():
        int(placeholder_attr)

    with _raises_module_not_found():
        placeholder_attr()

    with _raises_module_not_found():
        _ = placeholder_attr.some_attr

    with _raises_module_not_found():
        # Test conflict with internal __module attribute
        _ = placeholder_attr.module


class TestHasModule:
    """Tests for _has_module with trial import verification."""

    def setup_method(self):
        # Clear the @cache between tests so each test gets a fresh call
        _has_module.cache_clear()

    def test_returns_true_for_importable_stdlib_module(self):
        assert _has_module("json") is True

    def test_returns_false_for_nonexistent_module(self):
        assert _has_module("nonexistent_module_xyz_12345") is False

    def test_returns_false_when_find_spec_succeeds_but_import_fails(self):
        """Simulate a native extension whose shared library is missing.

        `find_spec` finds the package on disk, but the actual import
        raises `ImportError` (e.g. missing `libcudart.so`).
        """
        fake_spec = MagicMock()

        with (
            patch(
                "vllm.utils.import_utils.importlib.util.find_spec",
                return_value=fake_spec,
            ),
            patch(
                "vllm.utils.import_utils.importlib.import_module",
                side_effect=ImportError(
                    "libcudart.so.12: cannot open shared object file"
                ),
            ),
        ):
            assert _has_module("fake_native_ext") is False

    def test_returns_false_when_find_spec_raises(self):
        """`find_spec` itself can raise for dotted names whose parent package
        fails to import. This should be treated as the module being unavailable.
        """
        with patch(
            "vllm.utils.import_utils.importlib.util.find_spec",
            side_effect=ModuleNotFoundError("No module named 'fake_parent'"),
        ):
            assert _has_module("fake_parent.child") is False

    def test_result_is_cached(self):
        """Verify the @cache decorator prevents repeated imports."""
        _has_module("json")  # prime the cache

        with patch("vllm.utils.import_utils.importlib.util.find_spec") as mock_spec:
            result = _has_module("json")  # should hit cache
            mock_spec.assert_not_called()
            assert result is True

    def test_import_error_warns_without_traceback(
        self, tmp_path, monkeypatch, caplog_vllm
    ):
        (tmp_path / "broken_native_ext.py").write_text(
            'raise ImportError("libfoo.so: cannot open shared object file")\n'
        )
        monkeypatch.syspath_prepend(str(tmp_path))

        with caplog_vllm.at_level(logging.DEBUG):
            assert _has_module("broken_native_ext") is False

        warnings = [r for r in caplog_vllm.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "libfoo.so" in warnings[0].getMessage()
        assert warnings[0].exc_info is None
        assert any(
            r.levelno == logging.DEBUG and r.exc_info for r in caplog_vllm.records
        )

    def test_unexpected_error_warns_with_traceback(
        self, tmp_path, monkeypatch, caplog_vllm
    ):
        (tmp_path / "half_initialized_ext.py").write_text(
            'raise RuntimeError("half-initialized extension")\n'
        )
        monkeypatch.syspath_prepend(str(tmp_path))

        assert _has_module("half_initialized_ext") is False

        warnings = [r for r in caplog_vllm.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert warnings[0].exc_info is not None


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
def test_has_mooncake_ep_is_false_on_rocm_without_probing(caplog_vllm):
    _has_module.cache_clear()
    with caplog_vllm.at_level(logging.DEBUG):
        assert has_mooncake_ep() is False
    assert not any("mooncake" in r.getMessage() for r in caplog_vllm.records)


class TestImportPlugin:
    def test_importing_from_site_packages(self):
        import json

        result = import_plugin("json")
        assert result is json

    def test_importing_from_file(self, tmp_path):
        plugin_file = tmp_path / "my_test_plugin.py"
        plugin_file.write_text("VALUE = 42\n")

        try:
            result = import_plugin(str(plugin_file))
            assert result is not None
            assert result.VALUE == 42
        finally:
            sys.modules.pop("my_test_plugin", None)

    def test_returns_none_when_both_attempts_fail(self):
        with (
            patch(
                "vllm.utils.import_utils.import_from_path",
                side_effect=FileNotFoundError("no such file"),
            ),
            patch(
                "vllm.utils.import_utils.importlib.import_module",
                side_effect=ModuleNotFoundError("no such module"),
            ),
        ):
            result = import_plugin("nonexistent_plugin_xyz")
            assert result is None
