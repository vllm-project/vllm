# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the specialized-decode registration pre-commit check.

The check answers one question: "is every AMD specialized-decode package held
to the shared `DecodeNumerics` suite?" The risk that matters is a *false
coverage*: a walk that folds two packages into one, or a declaration reader
that silently skips a malformed subclass, makes the gate pass while a kernel
package is checked by nothing, which is the exact failure the check exists to
catch. So the cases below pin both directions, and
`test_no_package_contains_another` guards the catastrophic version of it.

`test_the_allowlist_only_ever_shrinks` is the ratchet. Deleting an allowlist
line needs no edit here; adding one means editing `KNOWN_GAPS` below, in
review, which is the point.

Nothing here imports the `DecodeNumerics` suite. Subclasses are source strings
fed to the check's own reader, so this file runs on a CPU agent and does not
depend on the contract landing first.
"""

import subprocess
import textwrap
from pathlib import Path

import pytest

import tools.pre_commit.check_decode_numerics as checker
from tools.pre_commit.check_decode_numerics import (
    declarations_in,
    discover_packages,
    enforced_packages,
    is_test_module,
    load_allowlist,
    main,
    run_check,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# Every AMD specialized-decode package that had no `DecodeNumerics` adapter
# when this check was added. The allowlist may name these and nothing else, so
# a package that lands from here on lands with its adapter or with a reviewed
# edit to this literal.
KNOWN_GAPS = frozenset(
    {
        "vllm/models/deepseek_v4/amd/mono",
        "vllm/models/deepseek_v41/amd/mono",
        "vllm/models/ergo/amd/mono",
        "vllm/models/kimi_k3/amd/specialized_decode",
        "vllm/models/minimax_m3/amd/mono",
        "vllm/models/minimax_m3/amd/specialized_decode",
        "vllm/models/mistral/mistral_large4/amd/specialized_decode",
        "vllm/models/muse_spark/amd/mono",
        "vllm/models/qwen4_exp/amd/specialized_decode",
    }
)

# Mirror directories in the test tree that share the package names the walk
# looks for. The walk is rooted at `vllm/models/`; a repo-rooted one would
# invent a package for each of these.
TEST_TREE_MIRRORS = (
    "tests/models/common/specialized_decode",
    "tests/models/deepseek_v41/amd/mono",
    "tests/models/deepseek_v41/nvidia/specialized_decode",
    "tests/models/ergo/nvidia/specialized_decode",
    "tests/models/kimi_k3/nvidia/specialized_decode",
)


def _write(root: Path, rel: str, text: str = "") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _adapter(package: str, name: str = "TestDecodeNumerics") -> str:
    return textwrap.dedent(f"""
        from tests.models.common.specialized_decode.numerics import DecodeNumerics


        class {name}(DecodeNumerics):
            package = "{package}"
    """)


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    """A tree standing in for the checkout, with an empty allowlist.

    `tmp_path` is outside any git checkout, so the walk exercises the
    filesystem fallback the CI test images (which have no `.git`) rely on.
    """
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(checker, "ALLOWLIST_PATH", tmp_path / "allowlist.txt")
    _write(tmp_path, "allowlist.txt", "")
    return tmp_path


# --------------------------------------------------------------------------- #
# Walking the source tree
# --------------------------------------------------------------------------- #


def test_an_empty_init_still_marks_a_package(fake_repo):
    # `ergo/amd/mono/__init__.py` is zero bytes. Reading contents to decide
    # would make emptying a file a way to leave the gate.
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py", "")
    _write(fake_repo, "vllm/models/ergo/amd/mono/layer.py", "x = 1\n")

    assert discover_packages() == ["vllm/models/ergo/amd/mono"]


def test_a_directory_without_an_init_is_not_a_package(fake_repo):
    _write(fake_repo, "vllm/models/ergo/amd/mono/layer.py", "x = 1\n")

    assert discover_packages() == []


def test_a_nested_mono_folds_into_the_package_that_owns_it(fake_repo):
    _write(fake_repo, "vllm/models/qwen4_exp/amd/specialized_decode/__init__.py")
    _write(fake_repo, "vllm/models/qwen4_exp/amd/specialized_decode/mono/__init__.py")

    assert discover_packages() == ["vllm/models/qwen4_exp/amd/specialized_decode"]


def test_two_sibling_packages_stay_two_packages(fake_repo):
    # minimax_m3 ships both; folding them would let one adapter cover code no
    # one checked.
    _write(fake_repo, "vllm/models/minimax_m3/amd/mono/__init__.py")
    _write(fake_repo, "vllm/models/minimax_m3/amd/specialized_decode/__init__.py")

    assert discover_packages() == [
        "vllm/models/minimax_m3/amd/mono",
        "vllm/models/minimax_m3/amd/specialized_decode",
    ]


def test_an_extra_path_segment_is_still_a_package(fake_repo):
    # `mistral/mistral_large4/...` is one segment deeper than every other
    # model, so the walk cannot key off path shape.
    _write(
        fake_repo,
        "vllm/models/mistral/mistral_large4/amd/specialized_decode/__init__.py",
    )

    assert discover_packages() == [
        "vllm/models/mistral/mistral_large4/amd/specialized_decode"
    ]


def test_sibling_directories_of_a_package_are_not_packages(fake_repo):
    for rel in ("mono", "runtime", "kernels", "common"):
        _write(fake_repo, f"vllm/models/kimi_k3/amd/{rel}/__init__.py")

    assert discover_packages() == ["vllm/models/kimi_k3/amd/mono"]


def test_the_walk_only_looks_under_the_model_tree(fake_repo):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(fake_repo, "tests/models/ergo/amd/mono/__init__.py")
    _write(fake_repo, "vllm/attention/mono/__init__.py")

    assert discover_packages() == ["vllm/models/ergo/amd/mono"]


def test_only_amd_packages_are_enforced(fake_repo):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(fake_repo, "vllm/models/ergo/nvidia/specialized_decode/__init__.py")
    _write(fake_repo, "vllm/models/qwen3_5/xpu/specialized_decode/__init__.py")

    packages = discover_packages()

    assert len(packages) == 3
    assert enforced_packages(packages) == ["vllm/models/ergo/amd/mono"]


def test_the_walk_uses_git_when_there_is_one(fake_repo):
    # The hook normally runs inside a checkout, where `git ls-files` keeps a
    # developer's untracked scratch package from failing the gate.
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    subprocess.run(["git", "-C", str(fake_repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(fake_repo), "add", "-A"], check=True)
    _write(fake_repo, "vllm/models/scratch/amd/mono/__init__.py")

    assert discover_packages() == ["vllm/models/ergo/amd/mono"]


# --------------------------------------------------------------------------- #
# Reading the declaration
# --------------------------------------------------------------------------- #


def test_a_subclass_declares_the_package_it_covers():
    source = _adapter("vllm/models/ergo/amd/mono")

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_a_dotted_base_is_recognized():
    source = textwrap.dedent("""
        from tests.models.common.specialized_decode import numerics


        class TestErgo(numerics.DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
    """)

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_an_annotated_declaration_is_recognized():
    source = textwrap.dedent("""
        class TestErgo(DecodeNumerics):
            package: str = "vllm/models/ergo/amd/mono"
    """)

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_a_class_that_is_not_the_contract_is_ignored():
    source = "class TestSomethingElse:\n    package = 'vllm/models/x/amd/mono'\n"

    assert declarations_in(source, "t.py") == ([], [])


def test_a_none_declaration_opts_a_shared_base_out():
    source = textwrap.dedent("""
        class _MonoBase(DecodeNumerics):
            package = None
    """)

    assert declarations_in(source, "t.py") == ([], [])


def test_a_subclass_without_a_declaration_is_an_error():
    source = "class TestErgo(DecodeNumerics):\n    pass\n"

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert len(errors) == 1
    assert "declares no `package`" in errors[0]
    assert errors[0].startswith("t.py:1:")


@pytest.mark.parametrize(
    "value",
    [
        'f"vllm/models/{model}/amd/mono"',
        "PACKAGE",
        '"vllm/models/" + model',
        '["vllm/models/ergo/amd/mono"]',
    ],
)
def test_a_declaration_that_is_not_a_string_literal_is_an_error(value):
    source = f"class TestErgo(DecodeNumerics):\n    package = {value}\n"

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "must be a string literal" in errors[0]


def test_a_subclass_pytest_would_not_collect_is_an_error():
    # Naming it `ErgoNumerics` leaves a declaration that registers a package
    # while no test ever runs.
    source = _adapter("vllm/models/ergo/amd/mono", name="ErgoNumerics")

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "pytest will not collect it" in errors[0]


def test_an_inherited_declaration_does_not_count():
    source = textwrap.dedent("""
        class _ErgoBase(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"


        class TestErgo(_ErgoBase):
            pass
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "pytest will not collect it" in errors[0]


def test_a_class_inside_a_function_is_not_collected():
    source = textwrap.dedent("""
        def make():
            class TestErgo(DecodeNumerics):
                package = "vllm/models/ergo/amd/mono"

            return TestErgo
    """)

    assert declarations_in(source, "t.py") == ([], [])


def test_a_class_nested_in_another_class_is_not_collected():
    source = textwrap.dedent("""
        class Outer:
            class TestErgo(DecodeNumerics):
                package = "vllm/models/ergo/amd/mono"
    """)

    assert declarations_in(source, "t.py") == ([], [])


def test_a_class_under_a_conditional_is_collected():
    source = textwrap.dedent("""
        try:
            import flydsl
        except ImportError:
            flydsl = None

        if flydsl is not None:
            class TestErgo(DecodeNumerics):
                package = "vllm/models/ergo/amd/mono"
    """)

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_a_file_that_does_not_parse_is_reported():
    packages, errors = declarations_in("class TestErgo(:\n", "t.py")

    assert packages == []
    assert "cannot parse" in errors[0]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("tests/models/ergo/amd/test_decode_numerics.py", True),
        ("tests/models/ergo/amd/numerics_test.py", True),
        ("tests/models/ergo/amd/conftest.py", False),
        ("tests/models/ergo/amd/__init__.py", False),
        ("tests/models/ergo/amd/reference.py", False),
        ("vllm/models/ergo/amd/mono/test_layer.py", False),
    ],
)
def test_only_pytest_modules_can_register(path, expected):
    assert is_test_module(path) is expected


# --------------------------------------------------------------------------- #
# The allowlist file
# --------------------------------------------------------------------------- #


def test_an_entry_without_a_reason_is_an_error(tmp_path):
    path = tmp_path / "allowlist.txt"
    path.write_text("vllm/models/ergo/amd/mono\n", encoding="utf-8")

    packages, errors = load_allowlist(path)

    assert packages == set()
    assert "no trailing '# <reason>'" in errors[0]
    assert f"{path}:1:" in errors[0]


def test_an_entry_with_an_empty_reason_is_an_error(tmp_path):
    path = tmp_path / "allowlist.txt"
    path.write_text("vllm/models/ergo/amd/mono  #  \n", encoding="utf-8")

    packages, errors = load_allowlist(path)

    assert packages == set()
    assert errors


def test_a_duplicate_entry_is_an_error(tmp_path):
    path = tmp_path / "allowlist.txt"
    path.write_text(
        "vllm/models/ergo/amd/mono  # no adapter\n"
        "vllm/models/ergo/amd/mono  # still none\n",
        encoding="utf-8",
    )

    packages, errors = load_allowlist(path)

    assert packages == {"vllm/models/ergo/amd/mono"}
    assert "listed twice" in errors[0]
    assert f"{path}:2:" in errors[0]


def test_comments_and_blank_lines_are_ignored(tmp_path):
    path = tmp_path / "allowlist.txt"
    path.write_text(
        "# header\n\n   # indented note\nvllm/models/ergo/amd/mono  # no adapter\n",
        encoding="utf-8",
    )

    assert load_allowlist(path) == ({"vllm/models/ergo/amd/mono"}, [])


def test_a_missing_allowlist_is_not_fatal(tmp_path):
    assert load_allowlist(tmp_path / "gone.txt") == (set(), [])


# --------------------------------------------------------------------------- #
# The check as a whole, on fake trees
# --------------------------------------------------------------------------- #


def test_an_uncovered_package_fails(fake_repo, capsys):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")

    assert main([]) == 1
    out = capsys.readouterr().out
    assert "vllm/models/ergo/amd/mono has no DecodeNumerics subclass" in out


def test_an_adapter_covers_its_package(fake_repo, capsys):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/ergo/amd/test_decode_numerics.py",
        _adapter("vllm/models/ergo/amd/mono"),
    )

    assert main([]) == 0
    assert "1 of 1 enforced" in capsys.readouterr().out


def test_an_allowlisted_package_passes(fake_repo, capsys):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(fake_repo, "allowlist.txt", "vllm/models/ergo/amd/mono  # no adapter\n")

    assert main([]) == 0
    assert "1 pending" in capsys.readouterr().out


def test_an_allowlisted_package_that_gained_an_adapter_fails(fake_repo, capsys):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(fake_repo, "allowlist.txt", "vllm/models/ergo/amd/mono  # no adapter\n")
    _write(
        fake_repo,
        "tests/models/ergo/amd/test_decode_numerics.py",
        _adapter("vllm/models/ergo/amd/mono"),
    )

    assert run_check() == 1
    assert "delete its line" in capsys.readouterr().out


def test_an_allowlisted_package_that_no_longer_exists_fails(fake_repo, capsys):
    _write(fake_repo, "allowlist.txt", "vllm/models/gone/amd/mono  # no adapter\n")

    assert run_check() == 1
    assert "not a specialized-decode package any more" in capsys.readouterr().out


def test_an_allowlisted_package_outside_the_scope_fails(fake_repo, capsys):
    _write(fake_repo, "vllm/models/ergo/nvidia/specialized_decode/__init__.py")
    _write(
        fake_repo,
        "allowlist.txt",
        "vllm/models/ergo/nvidia/specialized_decode  # no adapter\n",
    )

    assert run_check() == 1
    assert "outside the enforced scope" in capsys.readouterr().out


def test_an_adapter_for_an_unenforced_package_is_counted_not_rejected(fake_repo):
    # Writing the NVIDIA adapter early is the behaviour the gate wants, so it
    # must not be an error that the gate does not require it yet.
    _write(fake_repo, "vllm/models/ergo/nvidia/specialized_decode/__init__.py")
    _write(
        fake_repo,
        "tests/models/ergo/nvidia/test_decode_numerics.py",
        _adapter("vllm/models/ergo/nvidia/specialized_decode"),
    )

    assert run_check() == 0


def test_a_declaration_naming_no_package_fails(fake_repo, capsys):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(fake_repo, "allowlist.txt", "vllm/models/ergo/amd/mono  # no adapter\n")
    _write(
        fake_repo,
        "tests/models/ergo/amd/test_decode_numerics.py",
        _adapter("vllm/models/ergo/amd/monokernel"),
    )

    assert run_check() == 1
    assert "is not a specialized-decode package" in capsys.readouterr().out


def test_the_contract_directory_cannot_register_a_package(fake_repo, capsys):
    # The suite's own self-test subclasses `DecodeNumerics` on a synthetic
    # decode. Counting it would cover a real package with a fake one.
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/common/test_specialized_decode_numerics.py",
        _adapter("vllm/models/ergo/amd/mono"),
    )

    assert run_check() == 1
    assert "has no DecodeNumerics subclass" in capsys.readouterr().out


def test_a_malformed_allowlist_fails_even_when_coverage_is_complete(fake_repo, capsys):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(fake_repo, "allowlist.txt", "vllm/models/ergo/amd/mono\n")
    _write(
        fake_repo,
        "tests/models/ergo/amd/test_decode_numerics.py",
        _adapter("vllm/models/ergo/amd/mono"),
    )

    assert main([]) == 1
    assert "no trailing" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# The real tree
# --------------------------------------------------------------------------- #


def test_the_walk_still_finds_every_known_package():
    # A subset, not an equality: a new AMD package that lands with its adapter
    # is the behaviour the gate wants and must not fail a test here. The
    # direction that matters is losing one, which would retire a gap silently.
    missing = KNOWN_GAPS - set(enforced_packages(discover_packages()))

    assert not missing, (
        f"the walk no longer finds {sorted(missing)}. If the package moved or "
        "was deleted, say so here; if the walk broke, fix the walk."
    )


def test_the_allowlist_only_ever_shrinks():
    allowlisted, errors = load_allowlist(checker.ALLOWLIST_PATH)

    assert errors == []
    extra = allowlisted - KNOWN_GAPS
    assert not extra, (
        f"{sorted(extra)} were added to the allowlist. A package that lands "
        "now lands with its DecodeNumerics adapter; the list may only shrink."
    )


def test_no_package_contains_another():
    # A fold bug that returned an ancestor (`vllm/models/minimax_m3/amd`, or
    # worse `vllm/models`) would let one allowlist line excuse many packages.
    packages = discover_packages()

    assert len(packages) >= len(KNOWN_GAPS)
    for package in packages:
        assert not any(package.startswith(f"{other}/") for other in packages)


def test_the_walk_ignores_the_test_tree_mirrors():
    for mirror in TEST_TREE_MIRRORS:
        assert (REPO_ROOT / mirror / "__init__.py").is_file(), (
            f"{mirror} is gone, so this test no longer proves anything"
        )

    assert not [p for p in discover_packages() if p.startswith("tests/")]


def test_the_walk_is_deterministic():
    assert discover_packages() == discover_packages()
    assert discover_packages() == sorted(discover_packages())


def test_every_allowlist_entry_names_a_real_package():
    allowlisted, _ = load_allowlist(checker.ALLOWLIST_PATH)

    assert allowlisted <= set(discover_packages())


def test_the_real_tree_is_green(capsys):
    assert run_check() == 0
    assert "pending" in capsys.readouterr().out


@pytest.mark.skipif(
    not (REPO_ROOT / "tests/models/common/specialized_decode/numerics.py").is_file(),
    reason="the DecodeNumerics contract has not landed yet",
)
def test_the_contract_self_test_is_not_counted_as_a_model():
    # Arms itself when the contract lands: its synthetic subclass lives under
    # `tests/models/common/`, which may never register a package.
    covered, errors = checker.covered_packages(set(discover_packages()))

    assert errors == []
    assert covered == set()
