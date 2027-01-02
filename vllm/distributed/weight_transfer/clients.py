# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Built-in `VLLMWeightSyncClient` implementations.

These adapt the inference engine's weight-sync control plane to concrete
transports. A `TrainerWeightTransferEngine` takes one of these (or any object
with the same methods — the protocol is structural) and drives the full
handshake through it.

Imports of `ray` / `requests` are deferred to call time so this module is
importable without those packages installed.
"""

from collections.abc import Iterable
from itertools import chain
from typing import TYPE_CHECKING, Any, get_args

from vllm.distributed.weight_transfer.base import (
    WeightTransferInitRequest,
    WeightTransferUpdatePayload,
    WeightTransferUpdateRequest,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from ray.actor import ActorHandle

    from vllm import LLM
    from vllm.model_executor.model_loader.weight_checksum import WeightCheckerModel
    from vllm.v1.engine import PauseMode

logger = init_logger(__name__)


def _json_safe_update_info(update_info: dict[str, Any]) -> dict[str, Any]:
    """Make an update_info dict JSON-serializable for HTTP transport.

    CUDA IPC handles (`ipc_handles`) are tuples of non-JSON-native objects, so
    over HTTP they are pickled+base64-encoded into `ipc_handles_pickled` (which
    the worker auto-deserializes when `VLLM_ALLOW_INSECURE_SERIALIZATION=1`).
    Other backends (NCCL) carry only JSON-native metadata and pass through
    unchanged. Mirrors the old IPC `_do_send` HTTP branch.
    """
    ipc_handles = update_info.get("ipc_handles")
    if ipc_handles is None:
        return update_info

    import pickle

    import pybase64 as base64

    out = {k: v for k, v in update_info.items() if k != "ipc_handles"}
    out["ipc_handles_pickled"] = base64.b64encode(pickle.dumps(ipc_handles)).decode(
        "utf-8"
    )
    return out


def _json_safe_update_payload(
    update_info: WeightTransferUpdatePayload,
) -> WeightTransferUpdatePayload:
    if isinstance(update_info, list):
        return [_json_safe_update_info(info) for info in update_info]
    return _json_safe_update_info(update_info)


def _needs_draft_check(
    model: "WeightCheckerModel", baseline: dict[str, str] | None
) -> bool:
    if model == "target":
        return False

    from vllm.model_executor.model_loader.weight_checksum import WeightCheckerModel

    if model not in get_args(WeightCheckerModel):
        raise ValueError(f"Unknown weight checker model: {model!r}")
    return baseline is not None


def _raise_on_weight_checker_conflict(conflicts: Iterable[str | None]) -> None:
    if conflict := next(filter(None, conflicts), None):
        raise RuntimeError(conflict)


def _verify_weight_checksums(
    workers: Iterable[dict[str, str]], baseline: dict[str, str]
) -> None:
    from vllm.model_executor.model_loader import weight_checksum

    actual = weight_checksum.merge(workers)
    if mismatches := weight_checksum.mismatches(actual, baseline):
        raise RuntimeError(
            f"{len(mismatches)} weights differ from the baseline: {mismatches[:5]}"
        )


class HTTPVLLMWeightSyncClient:
    """Talks to a vLLM server over the RLHF HTTP routes.

    Mirrors `vllm/entrypoints/rl/online/api_router.py`:
    `/init_weight_transfer_engine`, `/stage_weights`, `/start_weight_update`,
    `/update_weights`, `/finish_weight_update`,
    `/shutdown_weight_transfer_engine`, `/pause`, `/resume`, `/is_paused`.
    """

    def __init__(self, base_url: str, timeout: float = 300) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(
        self,
        path: str,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        wait_forever: bool = False,
    ) -> Any:
        import requests

        response = requests.post(
            f"{self.base_url}/{path}",
            json=json,
            params=params,
            timeout=None if wait_forever else self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def pause_generation(
        self, mode: "PauseMode" = "keep", clear_cache: bool = True
    ) -> None:
        # "wait" drains in-flight requests, which can take arbitrarily long.
        self._post(
            "pause",
            params={"mode": mode, "clear_cache": str(clear_cache).lower()},
            wait_forever=mode == "wait",
        )

    def resume_generation(self) -> None:
        self._post("resume")

    def is_paused(self) -> bool:
        import requests

        response = requests.get(f"{self.base_url}/is_paused", timeout=self.timeout)
        response.raise_for_status()
        return response.json()["is_paused"]

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        self._post("init_weight_transfer_engine", {"init_info": init_info})

    def shutdown_weight_transfer_engine(self) -> None:
        self._post("shutdown_weight_transfer_engine")

    def stage_weights(self, update_info: WeightTransferUpdatePayload) -> None:
        # Blocks for the whole stage, which may outlast `self.timeout`.
        self._post(
            "stage_weights",
            {"update_info": _json_safe_update_payload(update_info)},
            wait_forever=True,
        )

    def start_weight_update(self) -> None:
        self._post("start_weight_update")

    def update_weights(self, update_info: WeightTransferUpdatePayload) -> None:
        self._post(
            "update_weights", {"update_info": _json_safe_update_payload(update_info)}
        )

    def finish_weight_update(
        self,
        weight_version: str | None = None,
        baseline: dict[str, str] | None = None,
        model: "WeightCheckerModel" = "target",
    ) -> None:
        """Finish the update; raise if the weights differ from `baseline`."""
        fields: dict[str, Any] = {
            "weight_version": weight_version,
            "baseline": baseline,
            "model": model if model != "target" else None,
        }
        json = {key: value for key, value in fields.items() if value is not None}
        result = self._post("finish_weight_update", json or None)
        if baseline is not None and not result["match"]:
            mismatches = result["mismatches"]
            raise RuntimeError(
                f"{len(mismatches)} weights differ from the baseline: {mismatches[:5]}"
            )


class RayVLLMWeightSyncClient:
    """Talks to one or more vLLM `AsyncLLM`/`LLM` Ray actors.

    Each call fans out to every handle and blocks on all of them, so a
    multi-actor (e.g. multi-DP) deployment is driven as one unit. Pause calls
    skip actors without them (e.g. offline `LLM`, which serializes calls anyway),
    with a warning.
    """

    def __init__(self, handle: "ActorHandle | list[ActorHandle]") -> None:
        self.handles = handle if isinstance(handle, list) else [handle]

    def _pausable(self) -> list["ActorHandle"]:
        methods = ("pause_generation", "resume_generation")
        pausable = [h for h in self.handles if all(hasattr(h, m) for m in methods)]
        if len(pausable) < len(self.handles):
            logger.warning_once(
                "%d of %d Ray actors lack pause_generation/resume_generation; "
                "they are not paused during weight updates.",
                len(self.handles) - len(pausable),
                len(self.handles),
            )
        return pausable

    def pause_generation(
        self, mode: "PauseMode" = "keep", clear_cache: bool = True
    ) -> None:
        import ray

        ray.get(
            [
                h.pause_generation.remote(mode=mode, clear_cache=clear_cache)
                for h in self._pausable()
            ]
        )

    def resume_generation(self) -> None:
        import ray

        ray.get([h.resume_generation.remote() for h in self._pausable()])

    def is_paused(self) -> bool:
        """Whether any actor is paused."""
        import ray

        return any(ray.get([h.is_paused.remote() for h in self._pausable()]))

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        import ray

        request = WeightTransferInitRequest(init_info=init_info)
        ray.get([h.init_weight_transfer_engine.remote(request) for h in self.handles])

    def shutdown_weight_transfer_engine(self) -> None:
        import ray

        ray.get([h.shutdown_weight_transfer_engine.remote() for h in self.handles])

    def stage_weights(self, update_info: WeightTransferUpdatePayload) -> None:
        import ray

        request = WeightTransferUpdateRequest(update_info=update_info)
        ray.get([h.stage_weights.remote(request) for h in self.handles])

    def start_weight_update(self) -> None:
        import ray

        ray.get([h.start_weight_update.remote() for h in self.handles])

    def update_weights(self, update_info: WeightTransferUpdatePayload) -> None:
        import ray

        request = WeightTransferUpdateRequest(update_info=update_info)
        ray.get([h.update_weights.remote(request) for h in self.handles])

    def finish_weight_update(
        self,
        weight_version: str | None = None,
        baseline: dict[str, str] | None = None,
        model: "WeightCheckerModel" = "target",
    ) -> None:
        """Finish the update and raise if the weights differ from `baseline`."""
        import ray

        if _needs_draft_check(model, baseline):
            conflicts = ray.get(
                [
                    h.collective_rpc.remote(
                        "weight_checker_conflict", args=(model, False)
                    )
                    for h in self.handles
                ]
            )
            _raise_on_weight_checker_conflict(chain.from_iterable(conflicts))

        ray.get([h.finish_weight_update.remote() for h in self.handles])
        if weight_version is not None:
            ray.get(
                [h.update_weight_version.remote(weight_version) for h in self.handles]
            )
        if baseline is not None:
            actor_checksums = ray.get(
                [h.compute_weight_checksums.remote(model) for h in self.handles]
            )
            _verify_weight_checksums(chain.from_iterable(actor_checksums), baseline)


class LLMWeightSyncClient:
    """Drives an `LLM` in this process, as the `inproc` backend needs."""

    def __init__(self, llm: "LLM") -> None:
        self.llm = llm

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        self.llm.init_weight_transfer_engine({"init_info": init_info})

    def shutdown_weight_transfer_engine(self) -> None:
        self.llm.shutdown_weight_transfer_engine()

    def start_weight_update(self) -> None:
        self.llm.start_weight_update()

    def update_weights(self, update_info: WeightTransferUpdatePayload) -> None:
        self.llm.update_weights({"update_info": update_info})

    def stage_weights(self, update_info: WeightTransferUpdatePayload) -> None:
        self.llm.stage_weights({"update_info": update_info})

    def finish_weight_update(
        self,
        weight_version: str | None = None,
        baseline: dict[str, str] | None = None,
        model: "WeightCheckerModel" = "target",
    ) -> None:
        """Finish the update and raise if the weights differ from `baseline`."""
        if _needs_draft_check(model, baseline):
            conflicts = self.llm.collective_rpc(
                "weight_checker_conflict", args=(model, False)
            )
            _raise_on_weight_checker_conflict(conflicts)

        self.llm.finish_weight_update(weight_version)
        if baseline is not None:
            _verify_weight_checksums(self.llm.compute_weight_checksums(model), baseline)

    # The `LLM` runs in the caller's thread, so it never generates during a sync.
    def pause_generation(
        self, mode: "PauseMode" = "keep", clear_cache: bool = True
    ) -> None:
        pass

    def resume_generation(self) -> None:
        pass

    def is_paused(self) -> bool:
        return False
