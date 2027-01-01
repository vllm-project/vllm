# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utilities for model repo interaction."""

import fnmatch
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any, TypeVar

import filelock
import huggingface_hub
from huggingface_hub import HfApi, try_to_load_from_cache
from huggingface_hub.utils import (
    EntryNotFoundError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
    httpx,
)

from vllm import envs
from vllm.logger import init_logger
from vllm.version import __version__ as VLLM_VERSION

logger = init_logger(__name__)

# Use system-level temp directory for file locks so multiple users can share
# the same lock without permission errors, and lock files are cleaned on reboot.
temp_dir = tempfile.gettempdir()

_hf_api: HfApi | None = None


def get_lock(model_name_or_path: str | Path, cache_dir: str | Path | None = None):
    lock_dir = str(cache_dir) if cache_dir else temp_dir
    model_name_or_path = str(model_name_or_path)
    os.makedirs(lock_dir, exist_ok=True)
    model_name = model_name_or_path.replace("/", "-")
    hash_name = hashlib.sha256(model_name.encode()).hexdigest()
    # add hash to avoid conflict with old users' lock files
    lock_file_name = hash_name + model_name + ".lock"
    # mode 0o666 is required for the filelock to be shared across users
    return filelock.FileLock(os.path.join(lock_dir, lock_file_name), mode=0o666)


def maybe_download_from_modelscope(
    model: str | Path,
    revision: str | None = None,
    download_dir: str | Path | None = None,
    ignore_patterns: str | list[str] | None = None,
    allow_patterns: list[str] | str | None = None,
    local_files_only: bool = False,
) -> str | None:
    """Download model from ModelScope hub if VLLM_USE_MODELSCOPE is True.

    Returns the path to the downloaded model, or None if the model is not
    downloaded from ModelScope."""
    if not envs.VLLM_USE_MODELSCOPE:
        return None

    model_str = str(model)
    if os.path.exists(model_str):
        return model_str

    # Lazy import so that modelscope is not required for normal use.
    from modelscope.hub.snapshot_download import snapshot_download

    # Use file lock to prevent multiple processes from downloading the same
    # model files at the same time.
    with get_lock(model_str, download_dir):
        return snapshot_download(
            model_id=model_str,
            cache_dir=download_dir or None,
            local_files_only=(
                local_files_only or huggingface_hub.constants.HF_HUB_OFFLINE
            ),
            revision=revision,
            ignore_file_pattern=ignore_patterns,
            allow_patterns=allow_patterns,
        )


def hf_api() -> HfApi:
    """Return a shared HfApi instance tagged with vLLM's library info."""
    global _hf_api
    if _hf_api is None:
        _hf_api = HfApi(
            library_name="vllm",
            library_version=VLLM_VERSION,
        )
    return _hf_api


def hf_fs() -> "huggingface_hub.HfFileSystem":
    """Return a fresh HfFileSystem tagged with vLLM's library info."""
    return huggingface_hub.HfFileSystem(
        library_name="vllm",
        library_version=VLLM_VERSION,
    )


def resolve_revision(
    repo_id: str,
    revision: str | None = None,
    token: str | bool | None = None,
) -> str | None:
    """Best-effort attempt to resolve a Hub revision to a commit hash.

    Resolving the commit hash once prevents repeated HTTP calls downstream and
    avoids races if the branch moves while the model is loading.

    `HfApi.resolve_revision` returns a `ResolvedRevision`: a `str` equal to the
    requested revision that also carries the commit hash, so downstream error
    messages stay readable and offline loads reuse the cached `refs/` entry.

    A commit hash only means something for the repo it was resolved against, so
    a repo that is not `repo_id` needs its own call. Passing a revision resolved
    for another repo back in is safe: the revision initially requested is
    resolved again, against `repo_id` this time.

    Returns:
        The resolved revision, or `revision` unchanged for a local path or
        ModelScope. On any Hub error, `revision`, or the default branch if it
        is `None`, the same value a successful call returns.

    """
    if Path(repo_id).exists() or envs.VLLM_USE_MODELSCOPE:
        return revision

    try:
        return hf_api().resolve_revision(
            repo_id,
            revision=revision,
            local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
            token=token,
        )
    except Exception:
        # The revision is part of config hashes such as the compile cache key,
        # so it must not depend on whether the Hub was reachable.
        fallback = revision or huggingface_hub.constants.DEFAULT_REVISION
        logger.debug(
            "Failed to resolve revision for %s; falling back to %s.",
            repo_id,
            fallback,
            exc_info=True,
        )
        return fallback


_R = TypeVar("_R")


def with_retry(
    func: Callable[[], _R],
    log_msg: str,
    max_retries: int = 2,
    retry_delay: int = 2,
    fatal_errors: tuple[type[Exception], ...] = (),
) -> _R:
    """Call `func`, retrying transient failures.

    Args:
        func: The call to make.
        log_msg: Prefix for the message logged when a call fails.
        max_retries: How many times to call `func` before giving up.
        retry_delay: Seconds to wait after the first failure, doubled each time.
        fatal_errors: Exceptions that are a definitive answer rather than a
            transient failure. These are raised immediately, without logging.

    """
    for attempt in range(max_retries):
        try:
            return func()
        except fatal_errors:
            raise
        except Exception as e:
            if attempt == max_retries - 1:
                logger.error("%s: %s", log_msg, e)
                raise
            logger.error(
                "%s: %s, retrying %d of %d", log_msg, e, attempt + 1, max_retries
            )
            time.sleep(retry_delay)
            retry_delay *= 2

    raise AssertionError("Should not be reached")


def list_repo_files(
    repo_id: str,
    *,
    revision: str | None = None,
    repo_type: str | None = None,
    token: str | bool | None = None,
) -> list[str]:
    """List a model repo's files, from the local path or the Hub.

    If the Hub can't be reached, fall back to the repo's tree listing in the
    local Hugging Face cache, which `snapshot_download` records. The fallback is
    not cached, so a later call tries the Hub again.
    """
    try:
        return _list_repo_files(
            repo_id, revision=revision, repo_type=repo_type, token=token
        )
    except httpx.TransportError:
        cached_files = _list_cached_repo_files(repo_id, revision, repo_type)
        if cached_files is None:
            raise
        logger.warning(
            "Could not reach the Hugging Face Hub to list the files of %s. "
            "Using its file list from the local cache instead.",
            repo_id,
        )
        return cached_files


def _list_cached_repo_files(
    repo_id: str, revision: str | None, repo_type: str | None
) -> list[str] | None:
    try:
        tree = huggingface_hub.get_cached_repo_tree(
            repo_id, repo_type=repo_type, revision=revision
        )
    except huggingface_hub.errors.CachedRepoTreeNotFoundError:
        return None
    return [file.path for file in tree]


# @cache doesn't cache exceptions
@cache
def _list_repo_files(
    repo_id: str,
    *,
    revision: str | None = None,
    repo_type: str | None = None,
    token: str | bool | None = None,
) -> list[str]:
    def lookup_files() -> list[str]:
        # directly list files if model is local
        if (local_path := Path(repo_id)).exists():
            return [
                str(file.relative_to(local_path))
                for file in local_path.rglob("*")
                if file.is_file()
            ]
        # if model is remote, use hf_hub api to list files
        try:
            if envs.VLLM_USE_MODELSCOPE:
                from vllm.transformers_utils.utils import modelscope_list_repo_files

                return modelscope_list_repo_files(
                    repo_id,
                    revision=revision,
                    token=os.getenv("MODELSCOPE_API_TOKEN", None),
                )
            return hf_api().list_repo_files(
                repo_id, revision=revision, repo_type=repo_type, token=token
            )
        except huggingface_hub.errors.OfflineModeIsEnabled:
            # Don't raise in offline mode,
            # all we know is that we don't have this
            # file cached.
            return []

    return with_retry(lookup_files, "Error retrieving file list")


def list_filtered_repo_files(
    model_name_or_path: str,
    allow_patterns: list[str],
    revision: str | None = None,
    repo_type: str | None = None,
    token: str | bool | None = None,
) -> list[str]:
    try:
        all_files = list_repo_files(
            repo_id=model_name_or_path,
            revision=revision,
            token=token,
            repo_type=repo_type,
        )
    except Exception:
        logger.error(
            "Error retrieving file list. Please ensure your `model_name_or_path`"
            "`repo_type`, `token` and `revision` arguments are correctly set. "
            "Returning an empty list."
        )
        return []

    file_list = []
    # Filter patterns on filenames
    for pattern in allow_patterns:
        file_list.extend(
            [
                file
                for file in all_files
                if fnmatch.fnmatch(os.path.basename(file), pattern)
            ]
        )
    return file_list


def any_pattern_in_repo_files(
    model_name_or_path: str,
    allow_patterns: list[str],
    revision: str | None = None,
    repo_type: str | None = None,
    token: str | bool | None = None,
):
    return (
        len(
            list_filtered_repo_files(
                model_name_or_path=model_name_or_path,
                allow_patterns=allow_patterns,
                revision=revision,
                repo_type=repo_type,
                token=token,
            )
        )
        > 0
    )


def is_mistral_model_repo(
    model_name_or_path: str,
    revision: str | None = None,
    repo_type: str | None = None,
    token: str | bool | None = None,
) -> bool:
    return any_pattern_in_repo_files(
        model_name_or_path=model_name_or_path,
        allow_patterns=["consolidated*.safetensors"],
        revision=revision,
        repo_type=repo_type,
        token=token,
    )


def file_exists(
    repo_id: str,
    file_name: str,
    *,
    repo_type: str | None = None,
    revision: str | None = None,
    token: str | bool | None = None,
) -> bool:
    # `list_repo_files` is cached and retried on error, so this is more efficient than
    # huggingface_hub.file_exists default implementation when looking for multiple files
    file_list = list_repo_files(
        repo_id, repo_type=repo_type, revision=revision, token=token
    )
    return file_name in file_list


# In offline mode the result can be a false negative
def file_or_path_exists(
    model: str | Path, config_name: str, revision: str | None
) -> bool:
    if (local_path := Path(model)).exists():
        return (local_path / config_name).is_file()

    # Offline mode support: Check if config file is cached already
    cached_filepath = try_to_load_from_cache(
        repo_id=model, filename=config_name, revision=revision
    )
    if isinstance(cached_filepath, str):
        # The config file exists in cache - we can continue trying to load
        return True

    # NB: file_exists will only check for the existence of the config file on
    # hf_hub. This will fail in offline mode.

    if cached_filepath is None:
        # The config file is not cached - check if it exists on hf_hub
        return file_exists(str(model), config_name, revision=revision)
    # The config file is known to not exist in cache - we can return False
    return False


def get_model_path(model: str | Path, revision: str | None = None):
    if os.path.exists(model):
        return model
    assert huggingface_hub.constants.HF_HUB_OFFLINE

    if envs.VLLM_USE_MODELSCOPE:
        return maybe_download_from_modelscope(
            model,
            revision=revision,
            ignore_patterns="*",
            local_files_only=True,
        )

    return hf_api().snapshot_download(
        repo_id=model,
        local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
        ignore_patterns="*",
        revision=revision,
    )


def get_subfolder_path(
    model: str,
    subfolder: str,
    revision: str | None = None,
    cache_dir: str | None = None,
) -> str:
    """Return the local path of `subfolder` in a local or Hub checkpoint,
    downloading only that subfolder from the Hub."""
    if os.path.isdir(model):
        return os.path.join(model, subfolder)

    with get_lock(model, cache_dir):
        snapshot = hf_api().snapshot_download(
            repo_id=model,
            revision=revision,
            cache_dir=cache_dir,
            allow_patterns=f"{subfolder}/*",
            local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
        )
    return os.path.join(snapshot, subfolder)


_WEIGHT_FILE_PATTERNS = [
    "*.safetensors",
    "*.bin",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.gguf",
    "*.h5",
    "*.msgpack",
    "*.onnx",
    "*.onnx_data",
    "*.ot",
    "*.tflite",
    "*.mlmodel",
    "*.mlpackage/*",
    "*.nemo",
    "*.npy",
    "*.npz",
    "*.pdparams",
    # Large non-weight assets that tokenizers and processors never read
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.webp",
    "*.mp3",
    "*.mp4",
    "*.wav",
    "*.flac",
    "*.parquet",
    "*.arrow",
    "*.ipynb",
    "*.zip",
    "*.tar*",
]


@cache
def _snapshot_non_weight_files(
    repo_id: str,
    revision: str | None,
    cache_dir: str | None,
    token: str | bool | None,
) -> str:
    with get_lock(repo_id, cache_dir):
        return hf_api().snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
            ignore_patterns=_WEIGHT_FILE_PATTERNS,
        )


def get_non_weight_snapshot_path(
    repo_id: str,
    revision: str | None = None,
    cache_dir: str | None = None,
    token: str | bool | None = None,
) -> str:
    """Download all non-weight files of a Hub repo and return the local snapshot.

    Loading tokenizers and processors from a local directory stops Transformers
    from making a Hub request per file (including the `additional_chat_templates`
    listing). Returns `repo_id` unchanged if it is local or cannot be fetched, so
    Transformers handles it as before. Failures are not cached, so they are retried.
    """
    if envs.VLLM_USE_MODELSCOPE or Path(repo_id).exists():
        return repo_id
    # Normalise so that `None` and "main" share a cache entry
    revision = revision or huggingface_hub.constants.DEFAULT_REVISION
    try:
        return _snapshot_non_weight_files(repo_id, revision, cache_dir, token)
    except (HfHubHTTPError, OSError, ValueError):
        logger.debug("Failed to snapshot %s", repo_id, exc_info=True)
        return repo_id


def _try_download_from_hf_hub(
    model: str | Path, file_name: str, revision: str | None
) -> Path | None:
    """Try to download a file from HuggingFace Hub.

    Returns the local path on success, None on failure.
    Skips download if model is a local directory.
    """
    if Path(model).is_dir():
        return None
    try:
        return Path(
            hf_api().hf_hub_download(
                model,
                file_name,
                revision=revision,
            )
        )
    except huggingface_hub.errors.OfflineModeIsEnabled:
        return None
    except (
        RepositoryNotFoundError,
        RevisionNotFoundError,
        EntryNotFoundError,
        LocalEntryNotFoundError,
    ) as e:
        logger.debug("File or repository not found in hf_hub_download: %s", e)
        return None
    except HfHubHTTPError as e:
        logger.warning(
            "Cannot connect to Hugging Face Hub. Skipping file download for '%s':",
            file_name,
            exc_info=e,
        )
        return None


def get_hf_file_bytes(
    file_name: str, model: str | Path, revision: str | None = "main"
) -> bytes | None:
    """Get file contents from HuggingFace repository as bytes."""
    file_path = try_get_local_file(model=model, file_name=file_name, revision=revision)

    if file_path is None:
        file_path = _try_download_from_hf_hub(model, file_name, revision)

    if isinstance(file_path, Path) and file_path.is_file():
        with open(file_path, "rb") as file:
            return file.read()

    return None


def try_get_local_file(
    model: str | Path, file_name: str, revision: str | None = "main"
) -> Path | Any | None:
    """Try to get a local file from the HuggingFace repository.

    The possible return values are:

    - A `Path` object if the local file is found
    - The `huggingface_hub._CACHED_NO_EXIST` sentinel if the file is known to not exist
    - `None` if the file is not found and we cannot determine if it exists or not

    Callers of this method should handle the `_CACHED_NO_EXIST` sentinel appropriately.
    Checking if the return value `is not None` is not sufficient because it does not
    distinguish between the file not existing and the file not being found.
    """
    file_path = Path(model) / file_name
    if file_path.is_file():
        return file_path
    else:
        try:
            cached_filepath = try_to_load_from_cache(
                repo_id=model, filename=file_name, revision=revision
            )
            if isinstance(cached_filepath, str):
                return Path(cached_filepath)
            return cached_filepath
        except ValueError:
            ...
    return None


def get_hf_file_to_dict(
    file_name: str, model: str | Path, revision: str | None = "main"
):
    """Downloads a file from the Hugging Face Hub and returns
    its contents as a dictionary.

    Args:
        file_name (str): The name of the file to download.
        model (str): The name of the model on the Hugging Face Hub.
        revision (str): The specific version of the model.

    Returns:
    - config_dict (dict): A dictionary containing
    the contents of the downloaded file.

    """
    file_path = try_get_local_file(model=model, file_name=file_name, revision=revision)

    if file_path is None:
        file_path = _try_download_from_hf_hub(model, file_name, revision)

    if isinstance(file_path, Path) and file_path.is_file():
        with open(file_path) as file:
            return json.load(file)

    return None
