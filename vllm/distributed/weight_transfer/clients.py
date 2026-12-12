# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Built-in `VLLMWeightSyncClient` implementations.

These adapt the inference engine's weight-sync control plane to concrete
transports. A `TrainerWeightTransferEngine` takes one of these (or any object
with the same four methods — the protocol is structural) and drives the full
handshake through it.

Imports of `ray` / `requests` are deferred to call time so this module is
importable without those packages installed.
"""

from itertools import chain
from typing import TYPE_CHECKING, Any

from vllm.distributed.weight_transfer.base import (
    WeightTransferInitRequest,
    WeightTransferUpdatePayload,
    WeightTransferUpdateRequest,
)

if TYPE_CHECKING:
    from ray.actor import ActorHandle

    from vllm import LLM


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


class HTTPVLLMWeightSyncClient:
    """Talks to a vLLM server over the RLHF HTTP routes.

    Mirrors `vllm/entrypoints/rl/online/api_router.py`:
    `/init_weight_transfer_engine`, `/start_weight_update`, `/update_weights`,
    `/finish_weight_update`, `/shutdown_weight_transfer_engine`.
    """

    def __init__(self, base_url: str, timeout: float = 300) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, json: dict[str, Any] | None = None) -> Any:
        import requests

        response = requests.post(
            f"{self.base_url}/{path}", json=json, timeout=self.timeout
        )
        response.raise_for_status()
        return response.json()

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        self._post("init_weight_transfer_engine", {"init_info": init_info})

    def shutdown_weight_transfer_engine(self) -> None:
        self._post("shutdown_weight_transfer_engine")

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
    ) -> None:
        """Finish the update; raise if the weights differ from `baseline`."""
        fields = {"weight_version": weight_version, "baseline": baseline}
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
    multi-actor (e.g. multi-DP) deployment is driven as one unit.
    """

    def __init__(self, handle: "ActorHandle | list[ActorHandle]") -> None:
        self.handles = handle if isinstance(handle, list) else [handle]

    def init_weight_transfer_engine(self, init_info: dict[str, Any]) -> None:
        import ray

        request = WeightTransferInitRequest(init_info=init_info)
        ray.get([h.init_weight_transfer_engine.remote(request) for h in self.handles])

    def shutdown_weight_transfer_engine(self) -> None:
        import ray

        ray.get([h.shutdown_weight_transfer_engine.remote() for h in self.handles])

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
    ) -> None:
        """Finish the update and raise if the weights differ from `baseline`."""
        import ray

        ray.get([h.finish_weight_update.remote() for h in self.handles])
        if weight_version is not None:
            ray.get(
                [h.update_weight_version.remote(weight_version) for h in self.handles]
            )
        if baseline is None:
            return

        actor_checksums = ray.get(
            [h.compute_weight_checksums.remote() for h in self.handles]
        )
        checksums: dict[str, str] = {}
        for worker_checksums in chain.from_iterable(actor_checksums):
            if duplicates := checksums.keys() & worker_checksums.keys():
                raise RuntimeError(
                    f"Duplicate weight checksum keys: {sorted(duplicates)}"
                )
            checksums.update(worker_checksums)

        mismatches = sorted(
            key
            for key in checksums.keys() | baseline.keys()
            if checksums.get(key) != baseline.get(key)
        )
        if mismatches:
            raise RuntimeError(
                f"{len(mismatches)} weights differ from the baseline: {mismatches[:5]}"
            )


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

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        self.llm.finish_weight_update(weight_version)
