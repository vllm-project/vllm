# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the specialized-decode coverage check.

The check blocks, but its reading is deliberately trusting, so these pin what
it reads rather than every way a declaration could be faked. The direction that
matters is *false coverage*: a walk that folds two packages into one, or a
reader that credits a package nobody tested, passes the step while a kernel
package is checked by nothing.

`test_the_allowlist_only_ever_shrinks` keeps the escape hatch narrow: deleting
an allowlist line needs no edit here, adding one means editing `KNOWN_GAPS`
below, in review. It reads only `.buildkite/`, so it runs in every image,
including the CPU one that ships no `vllm/` tree.

Nothing here imports the `DecodeNumerics` suite: subclasses are source strings
fed to the check's own reader, so this needs neither the contract nor a GPU.
"""

import importlib.util
import shutil
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
STEP_YAML = REPO_ROOT / ".buildkite" / "test_areas" / "decode_numerics.yaml"

# `.buildkite/` is not a package and the filename is hyphenated, so the check
# is loaded by path rather than imported.
_spec = importlib.util.spec_from_file_location(
    "check_decode_numerics", REPO_ROOT / ".buildkite" / "check-decode-numerics.py"
)
assert _spec is not None and _spec.loader is not None
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)

# The CPU test image ships tests/ and .buildkite/ but not vllm/, so cases that
# read the real tree skip there rather than fail. Asked through `models_prefix`
# rather than for `vllm/models/` literally: the AMD image, the one place the
# scan runs, keeps the tree at `src/vllm/models/`, and a literal check would
# skip these exactly where they matter most.
needs_the_source_tree = pytest.mark.skipif(
    not checker.models_prefix(),
    reason=f"neither {checker.MODELS_PREFIX} nor "
    f"{checker.SRC_PREFIX}{checker.MODELS_PREFIX} is in this checkout",
)

# Every AMD specialized-decode package that had no `DecodeNumerics` adapter
# when this check was added. The allowlist may name these and nothing else:
# adding a name here to pass `test_the_allowlist_only_ever_shrinks`, instead
# of landing with an adapter, is a maintainer's call made in review, not a
# change to make yourself to get a PR's CI green.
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

# Test-tree directories sharing the names the walk looks for. The walk is
# rooted at the models tree; a repo-rooted one would invent a package for each.
TEST_TREE_MIRRORS = (
    "tests/models/common/specialized_decode",
    "tests/models/deepseek_v41/nvidia/specialized_decode",
    "tests/models/ergo/nvidia/specialized_decode",
    "tests/models/kimi_k3/nvidia/specialized_decode",
)

# The import a model's test file opens with. The check no longer resolves it,
# but the sources below carry it so they stay the shape of a real adapter.
IMPORT = "from tests.models.common.specialized_decode.numerics import DecodeNumerics"


def _write(root: Path, rel: str, text: str = "") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _source(body: str, prologue: str = IMPORT) -> str:
    """A test module: the contract import, then `body`."""
    return f"{prologue}\n\n\n{textwrap.dedent(body).strip()}\n"


def _adapter(package: str, name: str = "TestDecodeNumerics") -> str:
    return _source(f"""
        class {name}(DecodeNumerics):
            package = "{package}"
    """)


def _packages() -> list[str]:
    return checker.discover_packages(checker.models_prefix())


def _covered(packages: list[str] | None = None) -> set[str]:
    covered, errors = checker.covered_packages(set(packages or _packages()))
    assert errors == [], errors
    return covered


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    """A tree standing in for the checkout, with an empty allowlist.

    `tmp_path` is outside any git checkout, so the walk takes the filesystem
    fallback rather than `git ls-files`, which is also what happens in the test
    images.
    """
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(checker, "ALLOWLIST_PATH", tmp_path / "allowlist.txt")
    _write(tmp_path, "allowlist.txt", "")
    (tmp_path / checker.MODELS_PREFIX).mkdir(parents=True)
    (tmp_path / checker.TESTS_PREFIX).mkdir(parents=True)
    return tmp_path


# --------------------------------------------------------------------------- #
# Walking the source tree
# --------------------------------------------------------------------------- #


def test_an_empty_init_still_marks_a_package(fake_repo):
    # `ergo/amd/mono/__init__.py` is zero bytes in tree, so contents must never
    # decide: emptying a file would otherwise disappear a package.
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py", "")
    _write(fake_repo, "vllm/models/ergo/amd/mono/layer.py", "x = 1\n")

    assert _packages() == ["vllm/models/ergo/amd/mono"]


def test_a_directory_without_an_init_is_not_a_package(fake_repo):
    _write(fake_repo, "vllm/models/ergo/amd/mono/layer.py", "x = 1\n")

    assert _packages() == []


def test_a_directory_with_another_name_is_not_a_package(fake_repo):
    _write(fake_repo, "vllm/models/ergo/amd/decode/__init__.py")

    assert _packages() == []


def test_a_nested_mono_folds_into_the_package_that_owns_it(fake_repo):
    # 21 `__init__.py` candidates in tree collapse to 17 packages this way.
    _write(fake_repo, "vllm/models/kimi_k3/amd/specialized_decode/__init__.py")
    _write(fake_repo, "vllm/models/kimi_k3/amd/specialized_decode/mono/__init__.py")

    assert _packages() == ["vllm/models/kimi_k3/amd/specialized_decode"]


def test_two_sibling_packages_both_count(fake_repo):
    _write(fake_repo, "vllm/models/minimax_m3/amd/mono/__init__.py")
    _write(fake_repo, "vllm/models/minimax_m3/amd/specialized_decode/__init__.py")

    assert _packages() == [
        "vllm/models/minimax_m3/amd/mono",
        "vllm/models/minimax_m3/amd/specialized_decode",
    ]


def test_a_nested_package_at_a_different_enforcement_still_counts(fake_repo):
    # Folding across the enforcement boundary would hide the AMD package in an
    # outer one nobody enforces: neither covered, allowlisted, nor reported.
    _write(fake_repo, "vllm/models/foo/mono/__init__.py")
    _write(fake_repo, "vllm/models/foo/mono/amd/specialized_decode/__init__.py")

    assert _packages() == [
        "vllm/models/foo/mono",
        "vllm/models/foo/mono/amd/specialized_decode",
    ]


def test_only_amd_packages_are_enforced(fake_repo):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(fake_repo, "vllm/models/ergo/nvidia/specialized_decode/__init__.py")
    _write(fake_repo, "vllm/models/qwen3_5/xpu/specialized_decode/__init__.py")

    assert checker.enforced_packages(_packages()) == ["vllm/models/ergo/amd/mono"]


def test_the_src_layout_reports_the_same_package_names(fake_repo):
    # The AMD test image puts the tree at src/vllm. One package needs one name
    # either way, or every allowlist line would need a second spelling.
    shutil.rmtree(fake_repo / "vllm")
    _write(fake_repo, "src/vllm/models/ergo/amd/mono/__init__.py")

    assert checker.models_prefix() == "src/vllm/models/"
    assert _packages() == ["vllm/models/ergo/amd/mono"]


def test_a_missing_source_tree_is_reported_rather_than_counted(
    tmp_path, monkeypatch, capsys
):
    # The CPU test image is this case. Reading it as an empty tree would
    # report a clean sweep, the one wrong answer worth refusing to give.
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(checker, "ALLOWLIST_PATH", tmp_path / "allowlist.txt")

    assert checker.run_check() == 2
    out = capsys.readouterr().out
    assert "nothing to scan" in out
    assert "0 of 0" not in out


# --------------------------------------------------------------------------- #
# Reading declarations
# --------------------------------------------------------------------------- #


def test_a_literal_declaration_covers_its_package(fake_repo):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/ergo/test_numerics.py",
        _adapter("vllm/models/ergo/amd/mono"),
    )

    assert _covered() == {"vllm/models/ergo/amd/mono"}


def test_a_module_constant_declaration_covers_its_package(fake_repo):
    # The shape the first real adapter uses (#76529): named once at module
    # scope and reused. Requiring a literal would have meant editing that PR.
    _write(fake_repo, "vllm/models/deepseek_v41/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/deepseek_v41/test_numerics.py",
        _source("""
            PACKAGE = "vllm/models/deepseek_v41/amd/mono"


            class TestNumerics(DecodeNumerics):
                package = PACKAGE
        """),
    )

    assert _covered() == {"vllm/models/deepseek_v41/amd/mono"}


def test_an_annotated_module_constant_declaration_covers_its_package(fake_repo):
    # `PACKAGE: str = "..."` is the same declaration with a type on it, and
    # reading one but not the other would fail an adapter that already exists.
    _write(fake_repo, "vllm/models/deepseek_v41/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/deepseek_v41/test_numerics.py",
        _source("""
            PACKAGE: str = "vllm/models/deepseek_v41/amd/mono"


            class TestNumerics(DecodeNumerics):
                package = PACKAGE
        """),
    )

    assert _covered() == {"vllm/models/deepseek_v41/amd/mono"}


def test_a_module_constant_rebound_to_a_non_string_declares_nothing(fake_repo):
    # Last binding wins, as it would at runtime. Keeping the earlier string
    # would credit a package whose adapter opted out one line later.
    _write(fake_repo, "vllm/models/deepseek_v41/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/deepseek_v41/test_numerics.py",
        _source("""
            PACKAGE = "vllm/models/deepseek_v41/amd/mono"
            PACKAGE = None


            class TestNumerics(DecodeNumerics):
                package = PACKAGE
        """),
    )

    assert _covered() == set()


def test_a_class_not_named_test_still_counts(fake_repo):
    # A multi-GPU decode builds its suite inside a worker, so the class that
    # declares the package is deliberately not named `Test...`.
    _write(fake_repo, "vllm/models/deepseek_v41/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/deepseek_v41/test_numerics.py",
        _adapter("vllm/models/deepseek_v41/amd/mono", name="DSV41MonoFFNNumerics"),
    )

    assert _covered() == {"vllm/models/deepseek_v41/amd/mono"}


def test_an_aliased_base_class_counts(fake_repo):
    # Both subclasses in tree are written this way.
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/ergo/test_numerics.py",
        _source(
            """
            class TestNumerics(N.DecodeNumerics):
                package = "vllm/models/ergo/amd/mono"
            """,
            prologue="from tests.models.common.specialized_decode import numerics as N",
        ),
    )

    assert _covered() == {"vllm/models/ergo/amd/mono"}


def test_the_last_declaration_in_a_body_wins(fake_repo):
    # Python rebinds, so a body that opts out one line later has opted out.
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/ergo/test_numerics.py",
        _source("""
            class TestNumerics(DecodeNumerics):
                package = "vllm/models/ergo/amd/mono"
                package = None
        """),
    )

    assert _covered() == set()


def test_an_annotated_declaration_counts(fake_repo):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/ergo/test_numerics.py",
        _source("""
            class TestNumerics(DecodeNumerics):
                package: str = "vllm/models/ergo/amd/mono"
        """),
    )

    assert _covered() == {"vllm/models/ergo/amd/mono"}


def test_an_inherited_declaration_does_not_count(fake_repo):
    # Own body only, or one mixin would register coverage for everything that
    # picked it up.
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/ergo/test_numerics.py",
        _source("""
            class Mixin:
                package = "vllm/models/ergo/amd/mono"


            class TestNumerics(DecodeNumerics, Mixin):
                pass
        """),
    )

    assert _covered() == set()


def test_a_declaration_buried_in_a_method_does_not_count(fake_repo):
    # The class body is read directly rather than walked, so a method local or
    # an inner class attribute is not a declaration.
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/ergo/test_numerics.py",
        _source("""
            class TestNumerics(DecodeNumerics):
                def test_something(self):
                    package = "vllm/models/ergo/amd/mono"
                    assert package

                class Inner:
                    package = "vllm/models/ergo/amd/mono"
        """),
    )

    assert _covered() == set()


@pytest.mark.parametrize(
    "value",
    [
        "None",
        "PACKAGES[0]",
        "f'vllm/models/{name}/amd/mono'",
        "'vllm/models/ergo' + '/amd/mono'",
        "123",
    ],
)
def test_a_declaration_that_is_not_a_readable_string_declares_nothing(fake_repo, value):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/ergo/test_numerics.py",
        _source(f"""
            class TestNumerics(DecodeNumerics):
                package = {value}
        """),
    )

    assert _covered() == set()


def test_a_class_that_does_not_subclass_the_contract_is_ignored(fake_repo):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/ergo/test_numerics.py",
        _source("""
            class TestNumerics:
                package = "vllm/models/ergo/amd/mono"
        """),
    )

    assert _covered() == set()


def test_a_module_that_never_mentions_the_contract_is_skipped(fake_repo):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    # Unparsable, so it would be reported if it were read at all. The byte
    # scan skips it first, which is what keeps the scan cheap across tests/.
    _write(fake_repo, "tests/models/ergo/test_other.py", "def (\n")

    covered, errors = checker.covered_packages(set(_packages()))
    assert (covered, errors) == (set(), [])


def test_a_file_that_is_not_a_test_module_is_skipped(fake_repo):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo, "tests/models/ergo/helpers.py", _adapter("vllm/models/ergo/amd/mono")
    )
    _write(
        fake_repo,
        "tests/models/ergo/conftest.py",
        _adapter("vllm/models/ergo/amd/mono"),
    )

    assert _covered() == set()


def test_the_contract_tree_declares_nothing(fake_repo):
    # The contract's own self-test subclasses it against a synthetic package.
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        f"{checker.CONTRACT_PREFIX}test_specialized_decode_numerics.py",
        _adapter("vllm/models/ergo/amd/mono"),
    )

    assert _covered() == set()


def test_an_unparsable_adapter_is_reported_rather_than_crashing(fake_repo):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(fake_repo, "tests/models/ergo/test_numerics.py", "class X(DecodeNumerics)\n")

    covered, errors = checker.covered_packages(set(_packages()))
    assert covered == set()
    assert len(errors) == 1
    assert "cannot be parsed" in errors[0]


def test_a_declaration_naming_no_real_package_is_reported(fake_repo):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/ergo/test_numerics.py",
        _adapter("vllm/models/typo/amd/mono"),
    )

    covered, errors = checker.covered_packages(set(_packages()))
    assert covered == set()
    assert "is not a specialized-decode package" in errors[0]


def test_an_adapter_for_a_package_outside_the_enforced_scope_still_counts(fake_repo):
    # An adapter written ahead of the report is counted, not rejected.
    _write(fake_repo, "vllm/models/ergo/nvidia/specialized_decode/__init__.py")
    _write(
        fake_repo,
        "tests/models/ergo/test_numerics.py",
        _adapter("vllm/models/ergo/nvidia/specialized_decode"),
    )

    assert _covered() == {"vllm/models/ergo/nvidia/specialized_decode"}


# --------------------------------------------------------------------------- #
# The allowlist
# --------------------------------------------------------------------------- #


def test_an_entry_without_a_reason_is_reported(fake_repo):
    _write(fake_repo, "allowlist.txt", "vllm/models/ergo/amd/mono\n")

    packages, errors = checker.load_allowlist(checker.ALLOWLIST_PATH)
    assert packages == set()
    assert "no trailing" in errors[0]


def test_a_duplicate_entry_is_reported(fake_repo):
    _write(
        fake_repo,
        "allowlist.txt",
        "vllm/models/ergo/amd/mono  # why\nvllm/models/ergo/amd/mono  # why\n",
    )

    packages, errors = checker.load_allowlist(checker.ALLOWLIST_PATH)
    assert packages == {"vllm/models/ergo/amd/mono"}
    assert "listed twice" in errors[0]


def test_comments_and_blank_lines_are_skipped(fake_repo):
    _write(
        fake_repo,
        "allowlist.txt",
        "# header\n\n   \nvllm/models/ergo/amd/mono  # why\n",
    )

    assert checker.load_allowlist(checker.ALLOWLIST_PATH) == (
        {"vllm/models/ergo/amd/mono"},
        [],
    )


def test_a_missing_allowlist_file_is_not_an_error(fake_repo):
    assert checker.load_allowlist(fake_repo / "nope.txt") == (set(), [])


def test_an_allowlisted_package_that_gained_an_adapter_is_reported(fake_repo, capsys):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(fake_repo, "allowlist.txt", "vllm/models/ergo/amd/mono  # why\n")
    _write(
        fake_repo,
        "tests/models/ergo/test_numerics.py",
        _adapter("vllm/models/ergo/amd/mono"),
    )

    assert checker.run_check() == 1
    assert "delete its line" in capsys.readouterr().out


def test_an_allowlisted_package_that_vanished_is_reported(fake_repo, capsys):
    _write(fake_repo, "allowlist.txt", "vllm/models/gone/amd/mono  # why\n")

    assert checker.run_check() == 1
    assert "not a specialized-decode package any more" in capsys.readouterr().out


def test_an_allowlisted_package_outside_the_scope_is_reported(fake_repo, capsys):
    _write(fake_repo, "vllm/models/ergo/nvidia/specialized_decode/__init__.py")
    _write(
        fake_repo,
        "allowlist.txt",
        "vllm/models/ergo/nvidia/specialized_decode  # why\n",
    )

    assert checker.run_check() == 1
    assert "outside the reported scope" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# What the step sees
# --------------------------------------------------------------------------- #


def test_an_uncovered_package_fails_the_check(fake_repo, capsys):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")

    assert checker.run_check() == 1
    out = capsys.readouterr().out
    assert "error: vllm/models/ergo/amd/mono has no DecodeNumerics adapter" in out
    assert "note: 0 of 1 AMD" in out


def test_the_failure_sends_the_author_to_the_guide_and_not_the_allowlist(
    fake_repo, capsys
):
    # The allowlist is for packages that predate the contract. Naming it in the
    # message an author reads when their PR goes red would make it the obvious
    # way out, and the obvious way out would be the only one anyone takes.
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")

    assert checker.run_check() == 1
    out = capsys.readouterr().out
    assert checker.GUIDE_PATH in out
    assert "allowlist" not in out, (
        "the failure offers the allowlist as a way out of writing the test"
    )


def test_the_guide_the_failure_points_at_exists():
    # The step is blocking, so this path is the whole of what a blocked author
    # is told to do. It has to be right.
    # Guarded on the directory that would hold the guide, not on `docs/`: the
    # CPU test image ships a `docs/` holding one mkdocs helper and nothing else,
    # so a guard on `docs/` alone passes there and then fails on a file that
    # image was never going to have.
    guide = REPO_ROOT / checker.GUIDE_PATH
    if not guide.parent.is_dir():
        pytest.skip("this image does not ship the contributing docs")

    assert guide.is_file(), f"the failure points at {checker.GUIDE_PATH}, which is gone"


def test_the_amd_step_runs_the_check_without_swallowing_its_exit():
    # The step is the whole enforcement: the check only prints and returns, and
    # nothing fails until a command's exit status reaches Buildkite. A `||`, a
    # `; true`, or a `soft_fail` here would leave the report intact and the
    # teeth gone, which is not visible from the Python side at all.
    mirror = STEP_YAML.read_text().split("mirror:", 1)[1]
    assert "soft_fail" not in mirror
    commands = mirror.split("commands:", 1)[1]
    scan = [ln.strip() for ln in commands.splitlines() if "check-decode-numerics" in ln]

    assert scan == ["- python3 /vllm-workspace/.buildkite/check-decode-numerics.py"], (
        f"the AMD step no longer runs the check as a bare command: {scan}"
    )


def test_the_amd_step_commands_survive_the_mirror():
    # The AMD mirror rewrites step commands before running them: `$rc` expands
    # to nothing and an apostrophe becomes a double quote, which is how an
    # inline block here once reached `bash -c` as a syntax error and took the
    # step red without running anything.
    mirror = STEP_YAML.read_text().split("mirror:", 1)[1]
    commands = mirror.split("commands:", 1)[1]

    for line in commands.splitlines():
        line = line.strip()
        if not line.startswith("- "):
            continue
        assert "$" not in line and "'" not in line, (
            f"the AMD mirror rewrites this before it runs: {line}"
        )


def test_an_allowlisted_package_passes(fake_repo, capsys):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(fake_repo, "allowlist.txt", "vllm/models/ergo/amd/mono  # why\n")

    assert checker.run_check() == 0
    out = capsys.readouterr().out
    assert "error:" not in out
    assert "note: 0 of 1 AMD specialized-decode packages" in out
    assert "1 pending" in out


def test_a_covered_package_counts_as_covered(fake_repo, capsys):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/ergo/test_numerics.py",
        _adapter("vllm/models/ergo/amd/mono"),
    )

    assert checker.run_check() == 0
    assert "note: 1 of 1 AMD" in capsys.readouterr().out


def test_main_takes_no_arguments_and_returns_the_check(fake_repo):
    assert checker.main([]) == 0


# --------------------------------------------------------------------------- #
# The real tree
# --------------------------------------------------------------------------- #


def test_the_allowlist_only_ever_shrinks():
    # The ratchet. Everything else here is advisory; this is not.
    allowlisted, errors = checker.load_allowlist(checker.ALLOWLIST_PATH)

    assert errors == []
    extra = allowlisted - KNOWN_GAPS
    assert not extra, (
        f"{sorted(extra)} were added to the allowlist. A package that lands "
        "now lands with its DecodeNumerics adapter; the list may only shrink."
    )


@needs_the_source_tree
def test_the_walk_still_finds_every_known_package():
    # A subset, not an equality: a new AMD package landing with its adapter
    # must not fail here. Losing one would retire a gap silently.
    missing = KNOWN_GAPS - set(checker.enforced_packages(_packages()))

    assert not missing, (
        f"the walk no longer finds {sorted(missing)}. If the package moved or "
        "was deleted, say so here; if the walk broke, fix the walk."
    )


@needs_the_source_tree
def test_no_package_contains_another():
    # A fold bug that returned an ancestor (`vllm/models/minimax_m3/amd`, or
    # worse `vllm/models`) would let one allowlist line excuse many packages.
    packages = _packages()

    assert len(packages) >= len(KNOWN_GAPS)
    for package in packages:
        assert not any(package.startswith(f"{other}/") for other in packages)


@needs_the_source_tree
def test_the_walk_ignores_the_test_tree_mirrors():
    # Any one of these may be moved or renamed by a PR that has nothing to do
    # with this check, and that must not turn the step red. One surviving
    # mirror is enough for the assertion below to still mean something.
    present = [
        mirror
        for mirror in TEST_TREE_MIRRORS
        if (REPO_ROOT / mirror / "__init__.py").is_file()
    ]

    assert present, (
        f"none of {list(TEST_TREE_MIRRORS)} is left, so this test no longer "
        "proves anything. Name a test-tree package that still exists."
    )
    assert not [p for p in _packages() if p.startswith("tests/")]
