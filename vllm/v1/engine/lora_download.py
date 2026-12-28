# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from collections import deque
from threading import Condition, Thread
from typing import TYPE_CHECKING, Any

import msgspec

from vllm.exceptions import LoRAAdapterNotFoundError
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequestType, UtilityOutput

if TYPE_CHECKING:
    from vllm.v1.engine.core import EngineCoreProc

logger = init_logger(__name__)


class LoRADownloader:
    """Downloads the adapters of `add_lora` calls, while the engine keeps stepping.

    All utility calls pass through its thread, so they stay in order. A request joins
    them if a load or removal of its adapter is waiting. Other requests go past.
    """

    def __init__(self, engine: "EngineCoreProc"):
        self.engine = engine
        # The type, the content and the adapter ID of each input
        self.waiting = deque[tuple[EngineCoreRequestType, Any, int | None]]()
        self.changed = Condition()
        Thread(target=self._run, name="vllm-download-lora", daemon=True).start()

    def defer(self, request_type: EngineCoreRequestType, request: Any) -> bool:
        """Returns False if the engine must get the input right away."""
        lora_id = None
        if request_type == EngineCoreRequestType.UTILITY:
            client_idx, call_id, method, args = request
            try:
                if method == "add_lora":
                    (lora_request,) = args
                    lora_request = msgspec.convert(lora_request, LoRARequest)
                    lora_id = lora_request.lora_int_id
                    request = (client_idx, call_id, method, [lora_request])
                elif method == "remove_lora":
                    (lora_id,) = msgspec.convert(args, tuple[int])
            except Exception:
                pass  # The call itself reports what is wrong.
        elif request_type == EngineCoreRequestType.ADD:
            if request[0].lora_request is None:
                return False
            lora_id = request[0].lora_request.lora_int_id
        elif request_type != EngineCoreRequestType.ABORT:
            return False  # For example the start of a data-parallel wave

        with self.changed:
            if not self.engine.is_running():
                return False
            if request_type == EngineCoreRequestType.ADD:
                if not any(lora_id == waiting_id for _, _, waiting_id in self.waiting):
                    return False
            elif request_type == EngineCoreRequestType.ABORT:
                if not any(
                    waiting_type == EngineCoreRequestType.ADD
                    and waiting[0].request_id in request
                    for waiting_type, waiting, _ in self.waiting
                ):
                    return False
            elif not self.waiting and lora_id is None:
                return False  # Nothing to wait for
            self.waiting.append((request_type, request, lora_id))
            self.changed.notify()
        # An abort is only repeated here, because its request waits.
        return request_type != EngineCoreRequestType.ABORT

    def release(self) -> None:
        """Lets the engine reject what still waits when it shuts down."""
        with self.changed:
            waiting = list(self.waiting)
            self.waiting.clear()
        for request_type, request, _ in waiting:
            self.engine._handle_client_request(request_type, request)

    def _run(self) -> None:
        loaded: set[int] = set()
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.waiting)
                entry = self.waiting[0]
            request_type, request, lora_id = entry
            failure = None
            if request_type == EngineCoreRequestType.UTILITY and lora_id is not None:
                client_idx, call_id, method, args = request
                if method == "add_lora":
                    try:
                        args = [self._download(args[0], loaded)]
                        request = (client_idx, call_id, method, args)
                    except BaseException as e:  # Also a panic in a Rust extension
                        logger.exception("Downloading a LoRA adapter failed")
                        message = f"Call to {method} method failed: {e}"
                        failure = UtilityOutput(call_id, failure_message=message)
                else:
                    loaded.discard(lora_id)
            with self.changed:
                if self.waiting and self.waiting[0] is entry:
                    self.waiting.popleft()
                    if failure is None:
                        self.engine.input_queue.put_nowait((request_type, request))
                    else:  # The worker would only repeat the failed download.
                        outputs = EngineCoreOutputs(utility_output=failure)
                        self.engine.output_queue.put_nowait((client_idx, outputs))

    def _download(self, request: LoRARequest, loaded: set[int]) -> LoRARequest:
        if request.lora_int_id in loaded and not request.load_inplace:
            return request
        path = request.lora_path
        if os.path.isabs(path) or path.startswith("~") or os.path.exists(path):
            return request  # A local folder. The worker reports what is wrong with it.
        config = self.engine.vllm_config.parallel_config
        several_hosts = config.nnodes > 1 or config.use_ray
        try:
            # Imports the model layers.
            from vllm.lora.utils import get_adapter_absolute_path

            path = get_adapter_absolute_path(path)
            with open(os.path.join(path, "adapter_config.json")):
                pass  # Fails here if the worker could not read it.
        except BaseException as e:
            if several_hosts:
                return request  # The other hosts have their own files.
            if isinstance(e, FileNotFoundError):
                raise LoRAAdapterNotFoundError(
                    request.lora_name, request.lora_path
                ) from e
            raise
        loaded.add(request.lora_int_id)
        if several_hosts:
            return request
        return msgspec.structs.replace(request, lora_path=path)
