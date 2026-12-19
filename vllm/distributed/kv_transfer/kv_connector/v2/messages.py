# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Messages on the KV connector channel.

Plain data only: connector-defined content travels as `bytes` that the
connector encodes itself, so either end of the channel can be implemented in
another language.
"""

import msgspec


class GroupBlocks(msgspec.Struct, array_like=True, frozen=True):
    """GPU blocks of one KV cache group, logically contiguous from the
    request's block `first_block_index`."""

    group_id: int
    block_ids: list[int]
    first_block_index: int = 0


class GPUBlocks(msgspec.Struct, tag=True, array_like=True, frozen=True):
    """The GPU end of a transfer."""

    groups: list[GroupBlocks]


class ConnectorEnd(msgspec.Struct, tag=True, array_like=True, frozen=True):
    """The connector's end of a transfer, opaque to core."""

    metadata: bytes


class TransferJob(msgspec.Struct, array_like=True, frozen=True):
    """A transfer between GPU blocks and a connector-defined location. Exactly
    one of `src` and `dst` is `GPUBlocks`. A worker starts it once its own
    step `after_step` has completed on the device (0: no dependency)."""

    job_id: int
    connector: str
    request_id: str | None
    src: GPUBlocks | ConnectorEnd
    dst: GPUBlocks | ConnectorEnd
    after_step: int = 0

    @property
    def is_load(self) -> bool:
        return isinstance(self.dst, GPUBlocks)

    @property
    def gpu_blocks(self) -> GPUBlocks:
        gpu = self.dst if isinstance(self.dst, GPUBlocks) else self.src
        assert isinstance(gpu, GPUBlocks)
        return gpu

    @property
    def connector_end(self) -> ConnectorEnd:
        end = self.src if isinstance(self.src, ConnectorEnd) else self.dst
        assert isinstance(end, ConnectorEnd)
        return end


class JobResult(msgspec.Struct, array_like=True, frozen=True):
    """A worker's result for a job, sent once the worker's GPU accesses for it
    have finished. `failed_blocks` names the GPU blocks of a failed load that
    hold no valid KV (empty: all of them)."""

    job_id: int
    ok: bool
    failed_blocks: list[GroupBlocks] = []


class SubmitJobs(msgspec.Struct, tag=True, array_like=True):
    jobs: list[TransferJob]


class CancelJobs(msgspec.Struct, tag=True, array_like=True):
    job_ids: list[int]


class ConnectorMessage(msgspec.Struct, tag=True, array_like=True):
    """A connector-private message between its scheduler half and a worker."""

    connector: str
    payload: bytes


class JobResults(msgspec.Struct, tag=True, array_like=True):
    results: list[JobResult]


class WorkerFailed(msgspec.Struct, tag=True, array_like=True):
    error: str


# Engine core -> worker.
Command = SubmitJobs | CancelJobs | ConnectorMessage
# Worker -> engine core.
Report = JobResults | ConnectorMessage | WorkerFailed

encode = msgspec.msgpack.Encoder().encode
decode_command = msgspec.msgpack.Decoder(Command).decode
decode_report = msgspec.msgpack.Decoder(Report).decode
