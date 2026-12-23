# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contains helpers related to importing modules.

This is similar in concept to the `importlib` module.
"""

import importlib.metadata
import importlib.util
import os
import sys
from functools import cache
from types import ModuleType
from typing import Any, Never

import regex as re

from vllm.logger import init_logger

logger = init_logger(__name__)


def import_pynvml():
    """Historical comments:

    libnvml.so is the library behind nvidia-smi, and
    pynvml is a Python wrapper around it. We use it to get GPU
    status without initializing CUDA context in the current process.
    Historically, there are two packages that provide pynvml:
    - `nvidia-ml-py` (https://pypi.org/project/nvidia-ml-py/): The official
        wrapper. It is a dependency of vLLM, and is installed when users
        install vLLM. It provides a Python module named `pynvml`.
    - `pynvml` (https://pypi.org/project/pynvml/): An unofficial wrapper.
        Prior to version 12.0, it also provides a Python module `pynvml`,
        and therefore conflicts with the official one. What's worse,
        the module is a Python package, and has higher priority than
        the official one which is a standalone Python file.
        This causes errors when both of them are installed.
        Starting from version 12.0, it migrates to a new module
        named `pynvml_utils` to avoid the conflict.
    It is so confusing that many packages in the community use the
    unofficial one by mistake, and we have to handle this case.
    For example, `nvcr.io/nvidia/pytorch:24.12-py3` uses the unofficial
    one, and it will cause errors, see the issue
    https://github.com/vllm-project/vllm/issues/12847 for example.
    After all the troubles, we decide to copy the official `pynvml`
    module to our codebase, and use it directly.
    """
    import vllm.third_party.pynvml as pynvml

    return pynvml


@cache
def import_triton_kernels():
    """For convenience, prioritize triton_kernels that is available in
    `site-packages`. Use `vllm.third_party.triton_kernels` as a fall-back.
    """
    if _has_module("triton_kernels"):
        import triton_kernels

        logger.debug_once(
            f"Loading module triton_kernels from {triton_kernels.__file__}.",
        )
    elif _has_module("vllm.third_party.triton_kernels"):
        import vllm.third_party.triton_kernels as triton_kernels

        logger.debug_once(
            f"Loading module triton_kernels from {triton_kernels.__file__}.",
        )
        sys.modules["triton_kernels"] = triton_kernels
    else:
        logger.info_once(
            "triton_kernels unavailable in this build. "
            "Please consider installing triton_kernels from "
            "https://github.com/triton-lang/triton/tree/main/python/triton_kernels"
        )


def import_plugin(plugin_path: str) -> ModuleType | None:
    """Import a user-defined plugin.

    Plugin can be either:
    * a module in site-packages
    * a Python file specified by its path
    """
    try:
        return importlib.import_module(plugin_path)
    except ModuleNotFoundError:
        module_name = os.path.splitext(os.path.basename(plugin_path))[0]
        try:
            return import_from_path(module_name, plugin_path)
        except Exception:
            logger.exception(
                "Failed to load module '%s' from %s.", module_name, plugin_path
            )
            return None


def import_from_path(module_name: str, file_path: str | os.PathLike) -> ModuleType:
    """Import a Python file according to its file path.

    Based on the official recipe:
    https://docs.python.org/3/library/importlib.html#importing-a-source-file-directly
    """
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None:
        raise ModuleNotFoundError(f"No module named {module_name!r}")

    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def resolve_obj_by_qualname(qualname: str) -> Any:
    """Resolve an object by its fully-qualified class name."""
    module_name, obj_name = qualname.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, obj_name)


# Matches the Linux dynamic-loader failure raised when a shared library
# is missing, e.g. "libcudart.so.13: cannot open shared object file: No
# such file or directory".
_SHARED_LIBRARY_LOAD_ERROR_RE = re.compile(r"cannot open shared object file")
# Extracts the missing library file name from the loader error above.
_MISSING_LIBRARY_RE = re.compile(r"\b(lib[\w.+-]+\.so(?:\.[\w.+-]+)?)")
# Extracts the CUDA major version from a libcudart name like
# "libcudart.so.13".
_CUDA_RUNTIME_VERSION_RE = re.compile(r"libcudart\.so\.(\d+)")


class VllmExtensionImportError(ImportError):
    """A vLLM compiled extension could not load its shared libraries.

    Subclasses :class:`ImportError` so existing ``except ImportError``
    handlers around extension imports keep working.
    """


def import_vllm_extension(module_name: str) -> ModuleType:
    """Import one of vLLM's compiled extensions (``vllm._C*``).

    When these extensions fail to load, the raw :class:`ImportError` only
    names the missing shared library (e.g. ``libcudart.so.13``) and gives
    users no hint that the vLLM wheel was built against a different CUDA
    version than the installed PyTorch stack (see
    https://github.com/vllm-project/vllm/issues/52300). Convert loader
    failures into an actionable message; every other import error
    propagates unchanged.
    """
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        message = str(exc)
        if _SHARED_LIBRARY_LOAD_ERROR_RE.search(message) is None:
            raise

        missing = _MISSING_LIBRARY_RE.search(message)
        missing_lib = missing.group(1) if missing else "a shared library"

        cuda_major = None
        runtime_match = _CUDA_RUNTIME_VERSION_RE.search(message)
        if runtime_match is not None:
            cuda_major = runtime_match.group(1)

        try:
            import torch

            torch_cuda = torch.version.cuda
        except Exception:
            torch_cuda = None

        lines = [
            f"Cannot load the compiled extension {module_name}: the loader "
            f"reported a missing shared library ({missing_lib}).",
            "",
            "This usually means the installed vLLM wheel was built against a "
            "different CUDA version than your PyTorch stack, not a bug in "
            "your code.",
        ]
        if cuda_major is not None:
            lines.append(
                f"- The extension needs CUDA {cuda_major} runtime libraries "
                f"(e.g. {missing_lib})."
            )
        if torch_cuda is not None:
            lines.append(
                f"- Your PyTorch reports CUDA {torch_cuda} "
                f"(torch.version.cuda == {torch_cuda!r})."
            )
        lines.extend(
            [
                "",
                "To fix it, make both sides use the same CUDA major version:",
                "- Install the vLLM wheel matching your PyTorch CUDA version, e.g.",
                "  pip install vllm --extra-index-url "
                "https://wheels.vllm.ai/<vllm_version>/<cuda_tag>",
                "  (see https://docs.vllm.ai/en/latest/getting_started/install/"
                "gpu/gpu.html for the published tags),",
                "- or upgrade PyTorch to a CUDA build matching the vLLM wheel,",
                "- or, if the CUDA runtime is pip-installed "
                "(nvidia-cuda-runtime-*), add its lib directory "
                "(<site-packages>/nvidia/cuda_runtime/lib) to LD_LIBRARY_PATH.",
                "",
                f"Original error: {message}",
            ]
        )
        raise VllmExtensionImportError("\n".join(lines)) from exc


@cache
def get_vllm_optional_dependencies():
    metadata = importlib.metadata.metadata("vllm")
    requirements = metadata.get_all("Requires-Dist", [])
    extras = metadata.get_all("Provides-Extra", [])

    return {
        extra: [
            re.split(r";|>=|<=|==", req)[0]
            for req in requirements
            if req.endswith(f'extra == "{extra}"')
        ]
        for extra in extras
    }


class _PlaceholderBase:
    """Disallows downstream usage of placeholder modules.

    We need to explicitly override each dunder method because
    [`__getattr__`][vllm.utils.import_utils._PlaceholderBase.__getattr__]
    is not called when they are accessed.

    Info:
        [Special method lookup](https://docs.python.org/3/reference/datamodel.html#special-lookup)
    """

    def __getattr__(self, key: str) -> Never:
        """The main class should implement this to throw an error
        for attribute accesses representing downstream usage.
        """
        raise NotImplementedError

    # [Basic customization]

    def __lt__(self, other: object):
        return self.__getattr__("__lt__")

    def __le__(self, other: object):
        return self.__getattr__("__le__")

    def __eq__(self, other: object):
        return self.__getattr__("__eq__")

    def __ne__(self, other: object):
        return self.__getattr__("__ne__")

    def __gt__(self, other: object):
        return self.__getattr__("__gt__")

    def __ge__(self, other: object):
        return self.__getattr__("__ge__")

    def __hash__(self):
        return self.__getattr__("__hash__")

    def __bool__(self):
        return self.__getattr__("__bool__")

    # [Callable objects]

    def __call__(self, *args: object, **kwargs: object):
        return self.__getattr__("__call__")

    # [Container types]

    def __len__(self):
        return self.__getattr__("__len__")

    def __getitem__(self, key: object):
        return self.__getattr__("__getitem__")

    def __setitem__(self, key: object, value: object):
        return self.__getattr__("__setitem__")

    def __delitem__(self, key: object):
        return self.__getattr__("__delitem__")

    # __missing__ is optional according to __getitem__ specification,
    # so it is skipped

    # __iter__ and __reversed__ have a default implementation
    # based on __len__ and __getitem__, so they are skipped.

    # [Numeric Types]

    def __add__(self, other: object):
        return self.__getattr__("__add__")

    def __sub__(self, other: object):
        return self.__getattr__("__sub__")

    def __mul__(self, other: object):
        return self.__getattr__("__mul__")

    def __matmul__(self, other: object):
        return self.__getattr__("__matmul__")

    def __truediv__(self, other: object):
        return self.__getattr__("__truediv__")

    def __floordiv__(self, other: object):
        return self.__getattr__("__floordiv__")

    def __mod__(self, other: object):
        return self.__getattr__("__mod__")

    def __divmod__(self, other: object):
        return self.__getattr__("__divmod__")

    def __pow__(self, other: object, modulo: object = ...):
        return self.__getattr__("__pow__")

    def __lshift__(self, other: object):
        return self.__getattr__("__lshift__")

    def __rshift__(self, other: object):
        return self.__getattr__("__rshift__")

    def __and__(self, other: object):
        return self.__getattr__("__and__")

    def __xor__(self, other: object):
        return self.__getattr__("__xor__")

    def __or__(self, other: object):
        return self.__getattr__("__or__")

    # r* and i* methods have lower priority than
    # the methods for left operand so they are skipped

    def __neg__(self):
        return self.__getattr__("__neg__")

    def __pos__(self):
        return self.__getattr__("__pos__")

    def __abs__(self):
        return self.__getattr__("__abs__")

    def __invert__(self):
        return self.__getattr__("__invert__")

    # __complex__, __int__ and __float__ have a default implementation
    # based on __index__, so they are skipped.

    def __index__(self):
        return self.__getattr__("__index__")

    def __round__(self, ndigits: object = ...):
        return self.__getattr__("__round__")

    def __trunc__(self):
        return self.__getattr__("__trunc__")

    def __floor__(self):
        return self.__getattr__("__floor__")

    def __ceil__(self):
        return self.__getattr__("__ceil__")

    # [Context managers]

    def __enter__(self):
        return self.__getattr__("__enter__")

    def __exit__(self, *args: object, **kwargs: object):
        return self.__getattr__("__exit__")


class PlaceholderModule(_PlaceholderBase):
    """A placeholder object to use when a module does not exist.

    This enables more informative errors when trying to access attributes
    of a module that does not exist.
    """

    def __init__(self, name: str) -> None:
        super().__init__()

        # Apply name mangling to avoid conflicting with module attributes
        self.__name = name

    def placeholder_attr(self, attr_path: str):
        return _PlaceholderModuleAttr(self, attr_path)

    def __getattr__(self, key: str) -> Never:
        name = self.__name

        try:
            importlib.import_module(name)
        except ImportError as exc:
            for extra, names in get_vllm_optional_dependencies().items():
                if name in names:
                    msg = f"Please install vllm[{extra}] for {extra} support"
                    raise ImportError(msg) from exc

            raise exc

        raise AssertionError(
            "PlaceholderModule should not be used "
            "when the original module can be imported"
        )


class _PlaceholderModuleAttr(_PlaceholderBase):
    def __init__(self, module: PlaceholderModule, attr_path: str) -> None:
        super().__init__()

        # Apply name mangling to avoid conflicting with module attributes
        self.__module = module
        self.__attr_path = attr_path

    def placeholder_attr(self, attr_path: str):
        return _PlaceholderModuleAttr(self.__module, f"{self.__attr_path}.{attr_path}")

    def __getattr__(self, key: str) -> Never:
        getattr(self.__module, f"{self.__attr_path}.{key}")

        raise AssertionError(
            "PlaceholderModule should not be used "
            "when the original module can be imported"
        )


class LazyLoader(ModuleType):
    """`LazyLoader` module borrowed from [Tensorflow]
    (https://github.com/tensorflow/tensorflow/blob/main/tensorflow/python/util/lazy_loader.py)
    with an addition of "module caching".

    Lazily import a module, mainly to avoid pulling in large dependencies.
    Modules such as `xgrammar` might do additional side effects, so we
    only want to use this when it is needed, delaying all eager effects.
    """

    def __init__(
        self,
        local_name: str,
        parent_module_globals: dict[str, Any],
        name: str,
    ):
        self._local_name = local_name
        self._parent_module_globals = parent_module_globals
        self._module: ModuleType | None = None

        super().__init__(str(name))

    def _load(self) -> ModuleType:
        # Import the target module and insert it into the parent's namespace
        try:
            module = importlib.import_module(self.__name__)
            self._parent_module_globals[self._local_name] = module
            # The additional add to sys.modules
            # ensures library is actually loaded.
            sys.modules[self._local_name] = module
        except ModuleNotFoundError as err:
            raise err from None

        # Update this object's dict so that if someone keeps a
        # reference to the LazyLoader, lookups are efficient
        # (__getattr__ is only called on lookups that fail).
        self.__dict__.update(module.__dict__)
        return module

    def __getattr__(self, item: Any) -> Any:
        if self._module is None:
            self._module = self._load()
        return getattr(self._module, item)

    def __dir__(self) -> list[str]:
        if self._module is None:
            self._module = self._load()
        return dir(self._module)


# Optional dependency detection utilities
@cache
def _has_module(module_name: str) -> bool:
    """Return True if *module_name* can be imported in the current environment.

    Uses `importlib.util.find_spec` as a fast pre-check, then performs a
    trial import to verify that native dependencies (shared libraries, etc.)
    are also satisfied. Any failure during the trial import is treated as the
    module being unavailable. The result is cached so that subsequent queries
    for the same module incur no additional overhead.
    """
    try:
        if importlib.util.find_spec(module_name) is None:
            return False
        importlib.import_module(module_name)
    except (ImportError, OSError) as e:
        logger.warning(
            "Optional module %s is installed but failed to import: %s", module_name, e
        )
        logger.debug("Import failure for %s", module_name, exc_info=True)
        return False
    except Exception:
        logger.warning(
            "Module %s was found but failed to import", module_name, exc_info=True
        )
        return False
    return True


@cache
def _has_module_spec(module_name: str) -> bool:
    """Return True if *module_name* is installed, without importing it.

    Unlike [`_has_module`][vllm.utils.import_utils._has_module], this only
    resolves the import spec. It therefore does not pay the import cost of
    heavyweight modules, at the price of not verifying that native
    dependencies (shared libraries, etc.) are satisfied. The result is cached.
    """
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


def has_deep_ep() -> bool:
    """Whether the optional `deep_ep` package is available."""
    return _has_module("deep_ep")


@cache
def mayiuse_deepklox() -> bool:
    """Whether `deepklox` is installed and supported on the current Xe3P XPU."""
    if not _has_module("deepklox"):
        return False
    import torch

    try:
        return bool(torch.ops._xpu_C.is_xe3p_arch())
    except (AttributeError, RuntimeError):
        return False


DEEPEP_V2_MIN_NCCL_VERSION_RAW = 23004  # 2.30.4


def _get_runtime_nccl_version() -> int | None:
    """Get the runtime NCCL version by loading the actual library.

    Returns the raw version int (e.g. 23004 for 2.30.4), or None on failure.
    torch.cuda.nccl.version() is a compile-time constant from the PyTorch
    wheel and does not reflect a separately installed NCCL.
    """
    import ctypes

    try:
        from vllm.utils.nccl import find_nccl_library

        lib = ctypes.CDLL(find_nccl_library())
        version = ctypes.c_int()
        lib.ncclGetVersion(ctypes.byref(version))
        return version.value
    except Exception:
        return None


def _format_nccl_raw_version(raw: int) -> str:
    s = str(raw)
    return f"{s[0]}.{s[1:3].lstrip('0') or '0'}.{s[3:].lstrip('0') or '0'}"


def deep_ep_v2_unavailable_reason() -> str | None:
    """Why the deep_ep v2 (ElasticBuffer) API cannot be used, or None if it can.

    Requires both the ElasticBuffer class in the deep_ep module and
    NCCL >= 2.30.4 (GIN backend), checked against the runtime library.
    """
    install_doc = "See tools/ep_kernels/README.md."
    if not _has_module("deep_ep"):
        return f"DeepEP is not installed. {install_doc}"
    import deep_ep  # type: ignore[import-not-found]

    if not hasattr(deep_ep, "ElasticBuffer"):
        return f"The installed DeepEP predates v2 (no ElasticBuffer). {install_doc}"
    nccl_ver = _get_runtime_nccl_version()
    if nccl_ver is None or nccl_ver < DEEPEP_V2_MIN_NCCL_VERSION_RAW:
        import torch

        min_version = _format_nccl_raw_version(DEEPEP_V2_MIN_NCCL_VERSION_RAW)
        cuda_major = (torch.version.cuda or "13").split(".")[0]
        return (
            f"DeepEP v2 requires NCCL >= {min_version} but found "
            f"{_format_nccl_raw_version(nccl_ver) if nccl_ver else 'unknown'}. "
            "PyTorch pins an older NCCL; upgrade it with "
            f'`pip install "nvidia-nccl-cu{cuda_major}>={min_version}" --no-deps` '
            f"and rebuild DeepEP against it. {install_doc}"
        )
    return None


def has_deep_ep_v2() -> bool:
    """Whether deep_ep with ElasticBuffer (v2 API) is available."""
    try:
        reason = deep_ep_v2_unavailable_reason()
    except Exception:
        return False
    if reason is not None and _has_module("deep_ep"):
        logger.info_once("deepep_v2 backend will not be available: %s", reason)
    return reason is None


def has_deep_gemm() -> bool:
    """Whether the optional `deep_gemm` package is available.

    Prefers an externally installed `deep_gemm` package (so users can
    override with a newer version), then falls back to the vendored copy
    bundled in the vLLM wheel.
    """
    return _has_module("deep_gemm") or _has_module("vllm.third_party.deep_gemm")


def has_mooncake_ep() -> bool:
    """Whether the optional Mooncake EP package is available."""
    from vllm.platforms import current_platform

    # Mooncake EP has no ROCm build; the ROCm wheel ships only the Python stub.
    if current_platform.is_rocm():
        return False
    return _has_module("mooncake") and _has_module("mooncake.ep")


def has_nixl_ep() -> bool:
    """Whether the optional `nixl_ep` package is available."""
    return _has_module("nixl_ep")


def has_mooncake() -> bool:
    """Whether the optional Mooncake TransferEngine is available."""
    return _has_module("mooncake.engine")


def has_moonep() -> bool:
    """Whether the optional `moonep` package is available."""
    return _has_module("moonep")


def check_moonep_system_support() -> None:
    """Raise if the current device cannot run MoonEP.

    MoonEP's symmetric-memory buffers require CUDA VMM plus NVSwitch multicast
    (SHARP) on every EP rank; NVLink-only topologies without NVSwitch (e.g.
    4x H100 NV6) fail deep inside `moonep.Buffer` otherwise.
    """
    if not has_moonep():
        raise RuntimeError(
            "MoonEP not available. Install it from "
            "https://github.com/MoonshotAI/MoonEP."
        )
    from moonep._C import (  # type: ignore[import-not-found]
        nvl_multicast_supported,
    )

    if not nvl_multicast_supported():
        raise RuntimeError(
            "MoonEP requires NVSwitch multicast (SHARP) support on the "
            "current device; it is not supported on this GPU/topology."
        )


def is_numba_available() -> bool:
    """Whether the optional `numba` package is available."""
    return _has_module("numba")


def has_triton_kernels() -> bool:
    """Whether the optional `triton_kernels` package is available."""
    is_available = _has_module("triton_kernels") or _has_module(
        "vllm.third_party.triton_kernels"
    )
    if is_available:
        import_triton_kernels()
    return is_available


@cache
def get_triton_kernels_version() -> str | None:
    """The triton_kernels MoE-API generation ("3.5.1"/"3.6"/"3.8"), or None.

    Inferred by capability since the package exposes no usable version: 3.8
    replaced `matmul_ogs` with `matmul`, and 3.5.1 predates `SparseMatrix`.
    """
    if not has_triton_kernels():
        return None
    try:
        import triton_kernels.matmul_ogs  # noqa: F401
    except ImportError:
        return "3.8"
    try:
        from triton_kernels.tensor import SparseMatrix  # noqa: F401
    except ImportError:
        return "3.5.1"
    return "3.6"


@cache
def has_tilelang() -> bool:
    """Whether the optional `tilelang` package is available.

    Only the import spec is checked: importing `tilelang` is expensive, so
    callers must import it lazily at their point of use rather than relying
    on this function to have imported it already.
    """
    if not _has_module_spec("tilelang"):
        return False
    # ROCm-only guard, imported lazily to avoid loading rocm on CUDA.
    from vllm.platforms import current_platform

    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx1250

        # TODO: Re-enable when tilelang supports gfx1250
        if on_gfx1250():
            return False
    return True


def has_helion() -> bool:
    """Whether the optional `helion` package is available.

    Helion is a Python-embedded DSL for writing ML kernels.
    See: https://github.com/pytorch/helion

    Usage:
        if has_helion():
            import helion
            import helion.language as hl
            # use helion...
    """
    return _has_module("helion")


def has_aiter() -> bool:
    """Whether the optional `aiter` package is available."""
    return _has_module("aiter")


def has_mori() -> bool:
    """Whether the optional `mori` package is available."""
    return _has_module("mori")


# First release with single-node CCO windows (ROCm/mori#704).
MORI_EPV2_MIN_VERSION = "1.2.4"


def mori_epv2_unavailable_reason() -> str | None:
    """Why the installed MoRI cannot run EPv2, or None if it can.

    Requires the cco and dispatch_combine_v2 modules and MoRI >= 1.2.4.
    """
    if not _has_module("mori"):
        return "MoRI is not installed"
    if not (_has_module("mori.cco") and _has_module("mori.ops.dispatch_combine_v2")):
        return "the installed MoRI has no EPv2 modules"
    import mori  # type: ignore[import-not-found]
    from packaging.version import InvalidVersion, Version

    version = getattr(mori, "__version__", "unknown")
    try:
        too_old = Version(version) < Version(MORI_EPV2_MIN_VERSION)
    except InvalidVersion:
        too_old = True
    if too_old:
        return f"MoRI {version} is older than {MORI_EPV2_MIN_VERSION}"
    return None


def has_fbgemm_gpu() -> bool:
    """Whether the optional `fbgemm_gpu` package is available."""
    return _has_module("fbgemm_gpu")


def has_cutedsl() -> bool:
    """Whether the optional `cutelass` package is available."""
    return _has_module("cutlass")


def has_humming() -> bool:
    """Whether the optional `humming` package is available."""
    return _has_module("humming")


def has_quark():
    """Whether the optional `quark` package is available."""
    return _has_module("quark")


def has_torchcodec_image_decoding() -> bool:
    """Whether `torchcodec.decoders.decode_image` is available."""
    if not _has_module("torchcodec.decoders"):
        return False
    decoders = importlib.import_module("torchcodec.decoders")
    return hasattr(decoders, "decode_image")


def check_torchcodec_available():
    """Whether the optional `torchcodec` package is available."""
    try:
        import torchcodec  # noqa: F401
    except RuntimeError as e:
        # torchcodec will raise RuntimeError during import instead
        # of ImportError when system ffmpeg unavailable, with a
        # message that can leak sensitive system information.
        # Trim it down to avoid it.
        marker = (
            "The following exceptions were raised as we tried to load libtorchcodec:"
        )
        message = str(e)
        if marker in message:
            raise RuntimeError(message.split(marker, 1)[0].rstrip()) from None
        raise e
