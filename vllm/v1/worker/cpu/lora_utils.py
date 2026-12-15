# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import msgspec
import numpy as np

from vllm.lora.request import LoRARequest

NO_LORA_ID = 0


class LoraState:
    def __init__(self, max_num_reqs: int):
        self.lora_ids = np.zeros(max_num_reqs, dtype=np.int32)
        self.lora_ids.fill(NO_LORA_ID)
        # req_id -> lora_request
        self.lora_requests: dict[str, LoRARequest] = {}

    def add_request(
        self, req_id: str, req_index: int, lora_request: LoRARequest | None
    ) -> None:
        if lora_request is not None:
            self.lora_requests[req_id] = lora_request
            self.lora_ids[req_index] = lora_request.lora_int_id
        else:
            self.lora_ids[req_index] = NO_LORA_ID

    def remove_request(self, req_id: str) -> None:
        self.lora_requests.pop(req_id, None)

    def make_lora_inputs(
        self,
        req_ids: list[str],
        idx_mapping: np.ndarray,
        num_scheduled_tokens: np.ndarray,
        num_logits: np.ndarray,
    ) -> tuple[tuple[int, ...], tuple[int, ...], set[LoRARequest]]:
        lora_ids = self.lora_ids[idx_mapping]
        # There is one lm_head LoRA ID per logits row.
        prompt_lora_mapping = tuple(lora_ids.repeat(num_logits))
        token_lora_mapping = tuple(lora_ids.repeat(num_scheduled_tokens))
        active_lora_requests: set[LoRARequest] = self.get_activate_loras(req_ids)
        # load_inplace reloads the adapter: on a request's first step only.
        for req_id in req_ids:
            lora_request = self.lora_requests.get(req_id)
            if lora_request is not None and lora_request.load_inplace:
                self.lora_requests[req_id] = msgspec.structs.replace(
                    lora_request, load_inplace=False
                )
        return prompt_lora_mapping, token_lora_mapping, active_lora_requests

    def get_activate_loras(self, req_ids: list[str]) -> set[LoRARequest]:
        # One request per adapter id; a request that reloads it wins.
        active_lora_requests: dict[int, LoRARequest] = {}
        for req_id in req_ids:
            lora_request = self.lora_requests.get(req_id)
            if lora_request is not None and (
                lora_request.load_inplace
                or lora_request.lora_int_id not in active_lora_requests
            ):
                active_lora_requests[lora_request.lora_int_id] = lora_request
        return set(active_lora_requests.values())
