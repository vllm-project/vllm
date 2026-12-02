# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.entrypoints.serve.sagemaker.api_router import (
        EndpointFn,
        GetHandlerFn,
        RequestType,
    )


def get_structured_decisions_invocation_types() -> (
    "list[tuple[RequestType, tuple[GetHandlerFn, EndpointFn]]]"
):
    """Invocation types for the structured-decisions (systemone) API.

    Registered unconditionally, unlike the generate and pooling factories: the
    decisions read strategy may run as a generate or a pooling/token_classify
    task depending on the model, so gating on `supported_tasks` would miss
    pooling models (e.g. Clef). The handler accessor returns None unless the
    model supports decisions, so the entry self-filters out of the dispatcher's
    `valid_endpoints` for every other model.
    """
    from vllm.entrypoints.generate.structured_decisions.api_router import (
        create_structured_decision,
        structured_decisions,
    )
    from vllm.entrypoints.generate.structured_decisions.protocol import (
        StructuredDecisionRequest,
    )

    return [
        (
            StructuredDecisionRequest,
            (structured_decisions, create_structured_decision),
        ),
    ]
