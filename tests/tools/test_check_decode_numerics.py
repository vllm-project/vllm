# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the specialized-decode registration pre-commit check.

The risk that matters is a *false coverage*: a walk that folds two packages
into one, or a declaration reader that silently skips a malformed subclass,
makes the gate pass while a kernel package is checked by nothing, which is the
exact failure the check exists to catch. So the cases below pin both
directions, and `test_no_package_contains_another` guards the catastrophic
version of it.

`test_the_allowlist_only_ever_shrinks` is the ratchet: deleting an allowlist
line needs no edit here, adding one means editing `KNOWN_GAPS` below, in
review.

Nothing here imports the `DecodeNumerics` suite. Subclasses are source strings
fed to the check's own reader, so this file runs on a CPU agent without the
contract.
"""

import subprocess
import textwrap
from pathlib import Path

import pytest

# `regex` rather than the stdlib `re`, which `check_forbidden_strings` rejects
# across the tree. It is in `requirements/common.txt`, so it is present
# wherever this suite runs.
import regex as re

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
# a package landing from here on brings its adapter or a reviewed edit here.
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
# rooted at `vllm/models/`; a repo-rooted one would invent a package for each.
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


# The import that binds `DecodeNumerics` to the real contract. The check
# requires it, so every source below that means to declare an adapter opens
# with it, exactly as a model's test file would.
IMPORT = "from tests.models.common.specialized_decode.numerics import DecodeNumerics"


def _source(body: str, prologue: str = IMPORT) -> str:
    """A test module: the contract import, then `body`."""
    return f"{prologue}\n\n\n{textwrap.dedent(body).strip()}\n"


def _adapter(package: str, name: str = "TestDecodeNumerics") -> str:
    return _source(f"""
        class {name}(DecodeNumerics):
            package = "{package}"
    """)


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    """A tree standing in for the checkout, with an empty allowlist.

    `tmp_path` is outside any git checkout, so the walk takes the filesystem
    fallback rather than `git ls-files`.

    Both trees the check reads are created empty, because a checkout always
    has them: the check now refuses to walk a directory that is not there
    rather than reading it as empty, so a fixture without them would be
    testing a tree no contributor can produce.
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
    # `ergo/amd/mono/__init__.py` is zero bytes in tree.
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


def test_a_nested_package_the_gate_enforces_does_not_fold_away(fake_repo):
    # Folding across the enforcement boundary would hide an AMD package inside
    # a parent the gate never looks at, so it would be neither covered,
    # allowlisted, nor reported - the one outcome the check cannot allow.
    _write(fake_repo, "vllm/models/ergo/mono/__init__.py")
    _write(fake_repo, "vllm/models/ergo/mono/amd/specialized_decode/__init__.py")

    packages = discover_packages()

    assert packages == [
        "vllm/models/ergo/mono",
        "vllm/models/ergo/mono/amd/specialized_decode",
    ]
    assert enforced_packages(packages) == [
        "vllm/models/ergo/mono/amd/specialized_decode"
    ]


def test_two_sibling_packages_stay_two_packages(fake_repo):
    # minimax_m3 ships both; folding them hides one behind the other's adapter.
    _write(fake_repo, "vllm/models/minimax_m3/amd/mono/__init__.py")
    _write(fake_repo, "vllm/models/minimax_m3/amd/specialized_decode/__init__.py")

    assert discover_packages() == [
        "vllm/models/minimax_m3/amd/mono",
        "vllm/models/minimax_m3/amd/specialized_decode",
    ]


def test_an_extra_path_segment_is_still_a_package(fake_repo):
    # `mistral/mistral_large4/...` is one segment deeper than every other model.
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
    # In a checkout, an untracked scratch package must not fail the gate.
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
    source = _source(
        """
        class TestErgo(numerics.DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
        """,
        prologue="from tests.models.common.specialized_decode import numerics",
    )

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_a_fully_dotted_base_is_recognized():
    source = _source(
        """
        class TestErgo(
            tests.models.common.specialized_decode.numerics.DecodeNumerics
        ):
            package = "vllm/models/ergo/amd/mono"
        """,
        prologue="import tests.models.common.specialized_decode.numerics",
    )

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_an_aliased_import_is_recognized():
    source = _source(
        """
        class TestErgo(N.DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
        """,
        prologue=("from tests.models.common.specialized_decode import numerics as N"),
    )

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_an_annotated_declaration_is_recognized():
    source = _source("""
        class TestErgo(DecodeNumerics):
            package: str = "vllm/models/ergo/amd/mono"
    """)

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_a_class_that_is_not_the_contract_is_ignored():
    source = "class TestSomethingElse:\n    package = 'vllm/models/x/amd/mono'\n"

    assert declarations_in(source, "t.py") == ([], [])


# --------------------------------------------------------------------------- #
# The base class has to *be* the contract, not merely share its name
# --------------------------------------------------------------------------- #


def test_a_locally_defined_base_of_the_same_name_is_an_error():
    # The cheapest possible bypass: without the import check this registers a
    # package, prints "1 of 1 enforced" and runs nothing at all.
    source = textwrap.dedent("""
        class DecodeNumerics:
            pass


        class TestErgo(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "is not tests.models.common.specialized_decode.numerics" in errors[0]


def test_a_stub_defined_after_the_import_is_an_error():
    # The import is right there, so reading imports alone credited this. Python
    # binds one object per name: by the time the class statement runs,
    # `DecodeNumerics` is the stub, and pytest collects nothing from it.
    source = _source("""
        class DecodeNumerics:  # noqa: F811
            pass


        class TestErgo(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "is not tests.models.common.specialized_decode.numerics" in errors[0]


def test_an_import_below_the_class_is_an_error():
    # Same hole read the other way round: the import happens, but after the
    # class statement already bound its base to the stub above it.
    source = textwrap.dedent(f"""
        class DecodeNumerics:
            pass


        class TestErgo(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"


        {IMPORT}
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "is not tests.models.common.specialized_decode.numerics" in errors[0]


def test_an_import_inside_a_function_does_not_bind_the_module():
    # A name bound in a function body is local to it, so this module's
    # `DecodeNumerics` is the stub and the class below subclasses that.
    source = textwrap.dedent(f"""
        class DecodeNumerics:
            pass


        def _loader():
            {IMPORT}
            return DecodeNumerics


        class TestErgo(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "is not tests.models.common.specialized_decode.numerics" in errors[0]


def test_a_local_variable_of_the_contract_name_does_not_shadow_it():
    # The false positive the module-scope restriction is there to stop. A name
    # bound inside a method is local to it and leaves the module's binding
    # alone, so counting bindings across the whole file would reject a working
    # adapter for a line that cannot affect its base.
    source = _source("""
        class TestErgo(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"

            def test_a_helper_may_use_the_name(self):
                DecodeNumerics = object()
                assert DecodeNumerics is not None
    """)

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_an_alias_assigned_over_is_an_error():
    source = textwrap.dedent("""
        from tests.models.common.specialized_decode.numerics import (
            DecodeNumerics as DN,
        )

        DN = object


        class TestErgo(DN):
            package = "vllm/models/ergo/amd/mono"
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "is not tests.models.common.specialized_decode.numerics" in errors[0]


def test_deleting_the_class_after_defining_it_is_an_error():
    source = _source("""
        class TestErgo(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"


        del TestErgo
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "binds TestErgo more than once" in errors[0]


def test_a_base_imported_from_somewhere_else_is_an_error():
    source = _source(
        """
        class TestErgo(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
        """,
        prologue="from vllm.models.ergo.amd.mono.helpers import DecodeNumerics",
    )

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "import the contract" in errors[0]


def test_a_module_with_no_contract_import_registers_nothing():
    # Not a silent skip: the author gets told which import is missing.
    source = "class TestErgo(DecodeNumerics):\n    package = 'vllm/models/x/amd/mono'\n"

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert len(errors) == 1


def test_a_none_declaration_opts_a_shared_base_out():
    source = _source("""
        class _MonoBase(DecodeNumerics):
            package = None
    """)

    assert declarations_in(source, "t.py") == ([], [])


def test_a_shared_base_lets_its_subclass_register():
    # The pattern the error messages recommend, which must therefore work:
    # the base opts out, the collected subclass declares.
    source = _source("""
        class _MonoBase(DecodeNumerics):
            package = None


        class TestErgo(_MonoBase):
            package = "vllm/models/ergo/amd/mono"
    """)

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_a_subclass_without_a_declaration_is_an_error():
    source = _source("class TestErgo(DecodeNumerics):\n    pass")

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert len(errors) == 1
    assert "declares no `package`" in errors[0]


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
    source = _source(f"class TestErgo(DecodeNumerics):\n    package = {value}")

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "must be a string literal" in errors[0]


def test_a_subclass_pytest_would_not_collect_is_an_error():
    # `ErgoNumerics` would register a package while no test ever runs.
    source = _adapter("vllm/models/ergo/amd/mono", name="ErgoNumerics")

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "pytest will not collect it" in errors[0]


def test_an_inherited_declaration_does_not_count():
    # The base is uncollectable and the subclass says nothing, so neither one
    # registers and both are reported.
    source = _source("""
        class _ErgoBase(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"


        class TestErgo(_ErgoBase):
            pass
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert any("pytest will not collect it" in error for error in errors)
    assert any("declares no `package`" in error for error in errors)


def test_the_last_declaration_wins_when_a_body_assigns_twice():
    # Python rebinds, so this class ends up opted out. Reading the first
    # assignment would register a package nothing covers.
    source = _source("""
        class TestErgo(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
            package = None
    """)

    assert declarations_in(source, "t.py") == ([], [])


def test_the_last_declaration_wins_in_the_other_order_too():
    source = _source("""
        class TestErgo(DecodeNumerics):
            package = None
            package = "vllm/models/ergo/amd/mono"
    """)

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_two_classes_of_the_same_name_is_an_error():
    # Only the second exists at import, so the first package is "covered" by a
    # class that does not exist.
    source = _source("""
        class TestErgo(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"


        class TestErgo(DecodeNumerics):
            package = "vllm/models/muse_spark/amd/mono"
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert all("binds TestErgo more than once" in error for error in errors)


@pytest.mark.parametrize("method", ["__init__", "__new__"])
def test_a_subclass_with_a_constructor_is_an_error(method):
    # pytest refuses to collect such a class and only warns, so the suite is
    # green at both ends while nothing runs.
    source = _source(f"""
        class TestErgo(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"

            def {method}(self):
                pass
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert f"TestErgo has {method}" in errors[0]


@pytest.mark.parametrize("method", ["__init__", "__new__"])
def test_a_constructor_on_a_local_base_is_an_error(method):
    # pytest asks whether the class *has* a constructor, not whether it wrote
    # one, so a base takes every subclass out of collection with it. Reading
    # only the subclass body saw a clean class and credited the package.
    source = _source(f"""
        class ErgoBase(DecodeNumerics):
            package = None

            def {method}(self):
                pass


        class TestErgo(ErgoBase):
            package = "vllm/models/ergo/amd/mono"
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert f"TestErgo has {method}, inherited from ErgoBase" in errors[0]


@pytest.mark.parametrize("value", ["False", "0", "None"])
def test_a_subclass_that_turns_off_collection_is_an_error(value):
    # pytest reads `__test__` for truth and skips the class silently, so the
    # package is registered by a class that never runs.
    source = _source(f"""
        class TestErgo(DecodeNumerics):
            __test__ = {value}
            package = "vllm/models/ergo/amd/mono"
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "`__test__` set to something other than True" in errors[0]


def test_an_inherited_test_flag_is_an_error():
    source = _source("""
        class ErgoBase(DecodeNumerics):
            __test__ = False
            package = None


        class TestErgo(ErgoBase):
            package = "vllm/models/ergo/amd/mono"
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "inherited from ErgoBase" in errors[0]


def test_a_subclass_turning_collection_back_on_is_counted():
    # Nearest wins, the way attribute lookup does. pytest collects and runs
    # this one, so rejecting it would be a false alarm on a working adapter.
    source = _source("""
        class ErgoBase(DecodeNumerics):
            __test__ = False
            package = None


        class TestErgo(ErgoBase):
            __test__ = True
            package = "vllm/models/ergo/amd/mono"
    """)

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_a_skipped_subclass_is_an_error():
    source = _source("""
        @pytest.mark.skip(reason="flaky")
        class TestErgo(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "is marked skip" in errors[0]


@pytest.mark.parametrize(
    "mark",
    [
        'pytest.mark.skip(reason="flaky")',
        '[pytest.mark.skip(reason="flaky")]',
        '(pytest.mark.skip(reason="flaky"),)',
    ],
)
def test_a_class_body_pytestmark_skip_is_an_error(mark):
    # The decorator form was rejected and this one was not, though pytest
    # treats them the same: the class is collected and every test in it skips,
    # which is the vacuous pass the gate exists to stop.
    source = _source(f"""
        class TestErgo(DecodeNumerics):
            pytestmark = {mark}
            package = "vllm/models/ergo/amd/mono"
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "is marked skip" in errors[0]


def test_an_inherited_class_body_pytestmark_skip_is_an_error():
    # No nearest-wins here: pytest gathers marks along the whole MRO and unions
    # them, so the subclass's own empty `pytestmark` takes nothing back.
    source = _source("""
        class ErgoBase(DecodeNumerics):
            pytestmark = pytest.mark.skip(reason="flaky")
            package = None


        class TestErgo(ErgoBase):
            pytestmark = []
            package = "vllm/models/ergo/amd/mono"
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "is marked skip" in errors[0]


def test_a_conditional_class_body_pytestmark_is_left_alone():
    # Same rule as the module-level marker: the gate cannot evaluate the
    # condition, and an adapter legitimately skipped off ROCm must not be an
    # error. Named in the module docstring as a blind spot rather than guessed.
    source = _source("""
        class TestErgo(DecodeNumerics):
            pytestmark = pytest.mark.skipif(not_rocm, reason="ROCm only")
            package = "vllm/models/ergo/amd/mono"
    """)

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_a_module_level_pytestmark_skip_is_an_error():
    source = _source("""
        pytestmark = pytest.mark.skip(reason="nothing works")


        class TestErgo(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "is marked skip" in errors[0]


def test_a_skipif_is_left_alone():
    # A runtime condition this gate cannot evaluate. Rejecting every `skipif`
    # would reject every ROCm-gated adapter, so it is a stated blind spot
    # rather than an error.
    source = _source("""
        @pytest.mark.skipif(not on_mi3xx(), reason="MI300/MI350 ROCm only")
        class TestErgo(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
    """)

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_a_class_inside_a_function_is_not_collected():
    source = _source("""
        def make():
            class TestErgo(DecodeNumerics):
                package = "vllm/models/ergo/amd/mono"

            return TestErgo
    """)

    assert declarations_in(source, "t.py") == ([], [])


def test_a_class_nested_in_another_class_is_not_collected():
    source = _source("""
        class Outer:
            class TestErgo(DecodeNumerics):
                package = "vllm/models/ergo/amd/mono"
    """)

    assert declarations_in(source, "t.py") == ([], [])


def test_a_class_under_a_conditional_is_collected():
    # Counted even though the guard may be false at runtime: the gate cannot
    # evaluate it, and the same blind spot as `skipif`. Stated in the module
    # docstring rather than silently assumed.
    source = _source("""
        try:
            import flydsl
        except ImportError:
            flydsl = None

        if flydsl is not None:
            class TestErgo(DecodeNumerics):
                package = "vllm/models/ergo/amd/mono"
    """)

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_a_class_under_a_match_is_collected():
    source = _source("""
        match backend:
            case "aiter":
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
# The declared driver
# --------------------------------------------------------------------------- #
#
# `driven_by` is for a decode whose suite cannot exist at collection time: a
# multi-GPU one needs a layer whose constructor is a collective over a process
# group the collecting process does not have, so the class is built inside a
# worker and a module-level test fans it out. Without this the only ways out
# were renaming the class, which collects it and errors on every id because
# `spec` cannot be built, or `package = None`, which keeps the package on the
# allowlist forever.
#
# The declaration is the whole point. An inferred one would have to trace
# `check_one` call sites through the worker indirection to find them, and
# every case below pins that the named test is one pytest actually runs:
# missing, nested, misnamed, rebound or skipped are each an error, because a
# driver that does not run is the same silent hole as a class that does not.


def test_a_declared_driver_lets_a_non_test_class_register():
    source = _source("""
        class ErgoFFNNumerics(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
            driven_by = "test_the_ffn_meets_its_declared_numerics"


        def test_the_ffn_meets_its_declared_numerics(width):
            pass
    """)

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_the_multi_gpu_shape_registers_as_written():
    # The shape the DeepSeek-V4.1 adapter has, pinned here so the gate and the
    # first adapter cannot drift apart again: a non-`Test` name, a literal
    # `package`, a declared driver, class attributes computed by a call, and
    # conditional skips on the driver for the hardware it needs.
    source = _source(
        """
        class DSV41MonoFFNNumerics(N.DecodeNumerics):
            package = "vllm/models/deepseek_v41/amd/mono"
            driven_by = "test_the_ffn_meets_its_declared_numerics"
            widths = _widths()
            max_width = _max_width()


        @pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
        @pytest.mark.skipif(torch.cuda.device_count() < TP, reason="needs TP4")
        @pytest.mark.parametrize("width", _widths())
        def test_the_ffn_meets_its_declared_numerics(width):
            pass
        """,
        prologue="import tests.models.common.specialized_decode.numerics as N",
    )

    assert declarations_in(source, "t.py") == (
        ["vllm/models/deepseek_v41/amd/mono"],
        [],
    )


def test_a_driver_that_does_not_exist_is_an_error():
    # The failure the declaration has to catch: the driver is renamed and the
    # class goes on claiming the package.
    source = _source("""
        class ErgoFFNNumerics(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
            driven_by = "test_renamed_away"


        def test_the_ffn_meets_its_declared_numerics(width):
            pass
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "is not a function at module scope" in errors[0]
    assert "vllm/models/ergo/amd/mono" in errors[0]


def test_a_driver_nested_in_a_function_is_an_error():
    source = _source("""
        class ErgoFFNNumerics(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
            driven_by = "test_the_ffn"


        def _outer():
            def test_the_ffn():
                pass
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "is not a function at module scope" in errors[0]


def test_a_driver_pytest_would_not_collect_is_an_error():
    # Present and module level, but pytest never runs it, so declaring it is
    # the only thing that makes it look like a test.
    source = _source("""
        class ErgoFFNNumerics(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
            driven_by = "drive_the_ffn"


        def drive_the_ffn():
            pass
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "not named test_..." in errors[0]


def test_a_driver_marked_skip_is_an_error():
    source = _source("""
        class ErgoFFNNumerics(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
            driven_by = "test_the_ffn"


        @pytest.mark.skip(reason="broken")
        def test_the_ffn():
            pass
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "its driven_by test_the_ffn is marked skip" in errors[0]


def test_a_conditionally_skipped_driver_is_left_alone():
    # The same blind spot `skipif` already is everywhere else in this gate: an
    # adapter legitimately skipped off ROCm must not be an error.
    source = _source("""
        class ErgoFFNNumerics(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
            driven_by = "test_the_ffn"


        @pytest.mark.skipif(not_rocm, reason="ROCm only")
        def test_the_ffn():
            pass
    """)

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_a_driver_bound_twice_is_an_error():
    source = _source("""
        class ErgoFFNNumerics(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
            driven_by = "test_the_ffn"


        def test_the_ffn():
            pass


        test_the_ffn = None
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "binds test_the_ffn more than once" in errors[0]


@pytest.mark.parametrize("value", ["DRIVER", "f'test_{name}'", "None"])
def test_a_driver_that_is_not_a_string_literal_is_an_error(value):
    source = _source(f"""
        class ErgoFFNNumerics(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
            driven_by = {value}


        def test_the_ffn():
            pass
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert f"{checker.DRIVER_ATTR} must be a string literal" in errors[0]


def test_a_test_named_class_that_also_declares_a_driver_is_an_error():
    # Both at once runs the suite twice, and the collected half runs without
    # whatever the driver sets up, which is the erroring shape `driven_by`
    # exists to avoid.
    source = _source("""
        class TestErgoFFN(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
            driven_by = "test_the_ffn"


        def test_the_ffn():
            pass
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert "is also named so pytest collects it" in errors[0]


def test_a_driven_class_may_turn_its_own_collection_off():
    # `__test__ = False` on a class that declares a driver says the same thing
    # the declaration does, so reporting it would be a false alarm.
    source = _source("""
        class ErgoFFNNumerics(DecodeNumerics):
            __test__ = False
            package = "vllm/models/ergo/amd/mono"
            driven_by = "test_the_ffn"


        def test_the_ffn():
            pass
    """)

    assert declarations_in(source, "t.py") == (["vllm/models/ergo/amd/mono"], [])


def test_a_driven_class_with_a_constructor_is_still_an_error():
    # The driver builds what the suite needs, so a constructor is not the way
    # even here, and if the declaration is ever dropped the class goes back to
    # being silently uncollectable.
    source = _source("""
        class ErgoFFNNumerics(DecodeNumerics):
            package = "vllm/models/ergo/amd/mono"
            driven_by = "test_the_ffn"

            def __init__(self):
                pass


        def test_the_ffn():
            pass
    """)

    packages, errors = declarations_in(source, "t.py")

    assert packages == []
    assert checker.DRIVER_ATTR in errors[0]


def test_a_driven_adapter_covers_its_package(fake_repo, capsys):
    # End to end, which is acceptance criterion 1 from the PR-8 request: the
    # package is covered, so its allowlist line has to go.
    _write(fake_repo, "vllm/models/deepseek_v41/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/deepseek_v41/amd/mono/test_decode_numerics.py",
        _source("""
            class DSV41MonoFFNNumerics(DecodeNumerics):
                package = "vllm/models/deepseek_v41/amd/mono"
                driven_by = "test_the_ffn_meets_its_declared_numerics"


            def test_the_ffn_meets_its_declared_numerics(width):
                pass
        """),
    )

    assert main([]) == 0
    assert "1 of 1" in capsys.readouterr().out


def test_a_driven_adapter_still_has_to_leave_the_allowlist(fake_repo, capsys):
    _write(fake_repo, "vllm/models/deepseek_v41/amd/mono/__init__.py")
    _write(
        fake_repo,
        "allowlist.txt",
        "vllm/models/deepseek_v41/amd/mono  # no adapter yet\n",
    )
    _write(
        fake_repo,
        "tests/models/deepseek_v41/amd/mono/test_decode_numerics.py",
        _source("""
            class DSV41MonoFFNNumerics(DecodeNumerics):
                package = "vllm/models/deepseek_v41/amd/mono"
                driven_by = "test_the_ffn_meets_its_declared_numerics"


            def test_the_ffn_meets_its_declared_numerics(width):
                pass
        """),
    )

    assert main([]) == 1
    assert "delete its line" in capsys.readouterr().out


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
    assert "1 of 1 AMD" in capsys.readouterr().out


def test_an_allowlisted_package_passes(fake_repo, capsys):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(fake_repo, "allowlist.txt", "vllm/models/ergo/amd/mono  # no adapter\n")

    assert main([]) == 0
    assert "1 pending" in capsys.readouterr().out


def test_the_passing_note_names_the_vendor_it_counts(fake_repo, capsys):
    # `pre-commit run --all-files` prints this on every PR in the repo, so a
    # reader who has never touched a specialized decode has to be able to tell
    # from the line alone that it is not about their change.
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(fake_repo, "allowlist.txt", "vllm/models/ergo/amd/mono  # no adapter\n")

    assert main([]) == 0

    note = capsys.readouterr().out
    assert "AMD specialized-decode packages" in note
    assert "vllm/models/**/amd/" in note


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
    # Writing the NVIDIA adapter early is wanted, so it cannot be an error.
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
    # The suite's own self-test runs on a synthetic decode. Counting it would
    # cover a real package with a fake one.
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/common/test_specialized_decode_numerics.py",
        _adapter("vllm/models/ergo/amd/mono"),
    )

    assert run_check() == 1
    assert "has no DecodeNumerics subclass" in capsys.readouterr().out


def test_a_tracked_test_module_missing_from_the_tree_does_not_crash(fake_repo, capsys):
    # `git ls-files` names the index, contents come from the working tree, so
    # a mid-rebase or `git rm --cached` leaves a path with no file behind it.
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(
        fake_repo,
        "tests/models/ergo/amd/test_decode_numerics.py",
        _adapter("vllm/models/ergo/amd/mono"),
    )
    subprocess.run(["git", "-C", str(fake_repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(fake_repo), "add", "-A"], check=True)
    (fake_repo / "tests/models/ergo/amd/test_decode_numerics.py").unlink()

    # Reported as an uncovered package, not as a FileNotFoundError traceback.
    assert run_check() == 1
    assert "has no DecodeNumerics subclass" in capsys.readouterr().out


def test_a_test_module_that_is_not_utf8_is_reported(fake_repo, capsys):
    _write(fake_repo, "vllm/models/ergo/amd/mono/__init__.py")
    _write(fake_repo, "allowlist.txt", "vllm/models/ergo/amd/mono  # no adapter\n")
    path = fake_repo / "tests/models/ergo/amd/test_decode_numerics.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"# DecodeNumerics \xff\xfe\n")

    assert run_check() == 1
    assert "is not valid UTF-8" in capsys.readouterr().out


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
#
# These read the checkout itself, and the CI test image is not one: the
# `vllm-test` stage of `docker/Dockerfile.cpu` ships `tests/` and `tools/` but
# no source tree and no repo-root config, so there is nothing here for them to
# walk. They are skipped there and run everywhere a full checkout exists - a
# contributor's machine, and any job that checks the repo out.
#
# This does not leave the real tree unchecked in CI. The hook itself runs on
# every PR in the `pre-commit` GitHub job, against a full checkout, and that is
# where a broken walk fails loudly: it would report all nine allowlisted
# packages as deleted. What is skipped here is a second opinion on that, not
# the enforcement.


def _needs(*paths: str) -> pytest.MarkDecorator:
    """Skip unless every one of `paths` exists in this checkout."""
    missing = sorted(path for path in paths if not (REPO_ROOT / path).exists())
    return pytest.mark.skipif(
        bool(missing),
        reason=(
            f"{', '.join(missing)} not in this checkout: the CI test image "
            "ships tests/ and tools/ only (docker/Dockerfile.cpu, vllm-test)"
        ),
    )


needs_the_source_tree = _needs(checker.MODELS_PREFIX)
needs_the_repo_config = _needs(".pre-commit-config.yaml")


@needs_the_source_tree
def test_the_walk_still_finds_every_known_package():
    # A subset, not an equality: a new AMD package landing with its adapter
    # must not fail here. Losing one would retire a gap silently.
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


@needs_the_source_tree
def test_no_package_contains_another():
    # A fold bug that returned an ancestor (`vllm/models/minimax_m3/amd`, or
    # worse `vllm/models`) would let one allowlist line excuse many packages.
    packages = discover_packages()

    assert len(packages) >= len(KNOWN_GAPS)
    for package in packages:
        assert not any(package.startswith(f"{other}/") for other in packages)


@needs_the_source_tree
def test_the_walk_ignores_the_test_tree_mirrors():
    for mirror in TEST_TREE_MIRRORS:
        assert (REPO_ROOT / mirror / "__init__.py").is_file(), (
            f"{mirror} is gone, so this test no longer proves anything"
        )

    assert not [p for p in discover_packages() if p.startswith("tests/")]


@needs_the_source_tree
def test_the_walk_is_deterministic():
    assert discover_packages() == discover_packages()
    assert discover_packages() == sorted(discover_packages())


@needs_the_source_tree
def test_every_allowlist_entry_names_a_real_package():
    allowlisted, _ = load_allowlist(checker.ALLOWLIST_PATH)

    assert allowlisted <= set(discover_packages())


@needs_the_source_tree
def test_the_real_tree_is_green(capsys):
    assert run_check() == 0
    assert "pending" in capsys.readouterr().out


@needs_the_source_tree
def test_the_contract_self_test_is_not_counted_as_a_model():
    # `TestSyntheticDecode` in the contract's own self-test is a real
    # `DecodeNumerics` subclass that runs against a synthetic decode. It lives
    # under `tests/models/common/`, which may never register a package, and it
    # sets `package = None` besides, so neither belt depends on the other.
    #
    # Each belt is asserted on its own. An earlier `covered == set()` stood in
    # for both, but it only held while the tree had no adapters at all, so the
    # first real one would have failed it: that is the event this gate exists
    # to produce, and no test may treat it as a regression.
    self_test = "tests/models/common/test_specialized_decode_numerics.py"
    source = (REPO_ROOT / self_test).read_text(encoding="utf-8")
    assert re.search(rf"^class Test\w+\([\w.]*{checker.BASE_CLASS}\):", source, re.M), (
        "the self-test no longer subclasses the contract, so this proves nothing"
    )

    # Belt one: the path is excluded, however the class is written.
    assert is_test_module(self_test)
    assert self_test.startswith(checker.CONTRACT_PREFIX)

    # Belt two: read on its own merits, it declares nothing.
    assert declarations_in(source, self_test) == ([], [])

    # And the tree as a whole still reads cleanly, whatever is covered by now.
    _, errors = checker.covered_packages(set(discover_packages()))

    assert errors == []


@needs_the_repo_config
def test_the_pre_commit_trigger_covers_every_declaring_test():
    # The hook's `files:` is narrowed to tests/models/ and tests/tools/ so it
    # stays quiet for the ~2300 test files under tests/v1/, tests/entrypoints/
    # and the rest, whose authors cannot act on the pending count. CI runs
    # `pre-commit run --all-files`, so a declaration parked outside that
    # narrowing is still caught; it is caught a push later than it should be.
    # This test is what keeps the narrowing honest as adapters land.
    config = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    block = config.split("- id: check-decode-numerics", 1)[1]
    trigger = re.compile(re.search(r"^\s*files: (\S+)$", block, re.M).group(1))

    assert trigger.match("tools/pre_commit/check_decode_numerics.py")
    assert trigger.match("tools/pre_commit/decode_numerics_allowlist.txt")
    assert trigger.match("vllm/models/ergo/amd/mono/__init__.py")

    # Bytes first, the way `covered_packages` does it: parsing all ~3000 test
    # modules costs five seconds, and only the handful naming the base class
    # can declare anything.
    needle = checker.BASE_CLASS.encode()
    unseen = []
    for path in checker._tracked(checker.TESTS_PREFIX):
        if not is_test_module(path) or trigger.match(path):
            continue
        data = (REPO_ROOT / path).read_bytes()
        if needle not in data:
            continue
        if declarations_in(data.decode("utf-8"), path)[0]:
            unseen.append(path)

    assert not unseen, (
        f"{sorted(unseen)} declare a package the local hook never re-reads. "
        "Move the adapter under tests/models/, or widen `files:` in "
        ".pre-commit-config.yaml to cover it."
    )
