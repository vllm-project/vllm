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

from typing import TYPE_CHECKING, Any

from vllm.distributed.weight_transfer.base import (
    WeightTransferInitRequest,
    WeightTransferUpdatePayload,
    WeightTransferUpdateRequest,
)

if TYPE_CHECKING:
    import torch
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

    def __init__(
        self,
        base_url: str,
        timeout: float = 300,
        lora_adapter: dict[str, Any] | None = None,
    ) -> None:
        """With `lora_adapter` (`lora_name`, `peft_config`, optional
        `is_3d_lora_weight`), updates target that adapter, not the base model."""
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.lora_adapter = lora_adapter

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
        lora = self.lora_adapter
        self._post(
            "start_weight_update", None if lora is None else {"lora_adapter": lora}
        )

    def update_weights(self, update_info: WeightTransferUpdatePayload) -> None:
        self._post(
            "update_weights", {"update_info": _json_safe_update_payload(update_info)}
        )

    def update_lora_weights(
        self, tensors: "dict[str, torch.Tensor]", max_body_bytes: int = 32 << 20
    ) -> None:
        """Send LoRA tensors in request bodies within `max_body_bytes`, the server's
        `VLLM_HTTP_MAX_REQUEST_BODY_SIZE`; needs an active LoRA session."""
        from vllm.distributed.weight_transfer.lora_sink import encode_lora_tensors

        # base64 adds a third; keep room for the JSON around it.
        budget = max_body_bytes * 3 // 4 - (64 << 10)
        for name, tensor in tensors.items():
            if tensor.nbytes > budget:
                raise ValueError(
                    f"LoRA tensor {name!r} ({tensor.nbytes} bytes) does not fit in "
                    "one request body; raise VLLM_HTTP_MAX_REQUEST_BODY_SIZE on the "
                    "server and max_body_bytes here."
                )
        chunk: dict[str, torch.Tensor] = {}
        size = 0
        for name, tensor in tensors.items():
            entry = tensor.nbytes + len(name) + 128  # with its safetensors header
            if chunk and size + entry > budget:
                self.update_weights(encode_lora_tensors(chunk))
                chunk, size = {}, 0
            chunk[name] = tensor
            size += entry
        if chunk:
            self.update_weights(encode_lora_tensors(chunk))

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

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        import ray

        ray.get([h.finish_weight_update.remote() for h in self.handles])
        if weight_version is not None:
            ray.get(
                [h.update_weight_version.remote(weight_version) for h in self.handles]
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
