# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Release remote KV for a request that a trusted P/D router never dispatched.

This is NOT an abort endpoint for submitted requests. Once a decode POST has
been attempted, cancel that original request instead: a transfer may be in
flight, and an independent rejection would acknowledge it prematurely. Trusted
routers must send at most one rejection notification per abandoned transfer and
must not blindly retry on ambiguous timeouts.
"""

from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, field_validator

router = APIRouter()


class RejectedKVTransfer(BaseModel):
    kv_transfer_params: dict[str, Any]
    request_id: str | None = None

    @field_validator("kv_transfer_params")
    @classmethod
    def remote_prefill_only(cls, value: dict[str, Any]) -> dict[str, Any]:
        if value.get("do_remote_prefill") is not True:
            raise ValueError("Only unsubmitted remote-prefill requests can be rejected")
        if value.get("do_remote_decode"):
            raise ValueError("Producer requests cannot be rejected here")
        return value


def _validate_dp_rank(vllm_config: Any, data_parallel_rank: int | None) -> None:
    if data_parallel_rank is None:
        return
    parallel_config = vllm_config.parallel_config
    num_ranks = (
        parallel_config.data_parallel_size_local
        if parallel_config.local_engines_only
        else parallel_config.data_parallel_size
    )
    if not (0 <= data_parallel_rank < num_ranks):
        raise HTTPException(
            status_code=400,
            detail=(
                f"data_parallel_rank {data_parallel_rank} "
                f"is out of range [0, {num_ranks})."
            ),
        )


@router.post("/v1/kv_transfer/reject", status_code=202)
async def reject_kv_transfer(
    body: RejectedKVTransfer,
    request: Request,
    data_parallel_rank: Annotated[
        int | None, Header(alias="X-data-parallel-rank", ge=0)
    ] = None,
) -> Response:
    """Accept cleanup of an unsubmitted request, without allocating decode KV.

    Uses the same /v1 authentication middleware as generation endpoints when
    API keys are configured. A 202 means cleanup was enqueued; it does not
    acknowledge remote transfer completion. Deliberately not decorated with
    with_cancellation: losing the cleanup HTTP connection must not interrupt
    the cleanup it was sent to perform.
    """
    vllm_config = request.app.state.vllm_config
    kv_config = vllm_config.kv_transfer_config
    if kv_config is None or not kv_config.is_kv_consumer:
        raise HTTPException(status_code=409, detail="KV consumer is not configured")
    _validate_dp_rank(vllm_config, data_parallel_rank)
    # Outer request_id is accepted solely for router schema compatibility;
    # always submit a distinct synthetic engine ID.
    await request.app.state.engine_client.notify_kv_transfer_request_rejected(
        f"kv-reject-{uuid4().hex}",
        body.kv_transfer_params,
        data_parallel_rank=data_parallel_rank,
    )
    return Response(status_code=202)


def attach_router(app: FastAPI) -> None:
    app.include_router(router)
