# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import multiprocessing
import multiprocessing.connection
import time
import weakref

import msgspec.msgpack
import zmq

from vllm.config import LoggingConfig, ParallelConfig
from vllm.logger import configure_logging, init_logger
from vllm.utils.network_utils import make_zmq_socket
from vllm.utils.system_utils import get_mp_context, set_process_title
from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequestType
from vllm.v1.serial_utils import MsgpackDecoder
from vllm.v1.utils import get_engine_client_zmq_addr, shutdown

logger = init_logger(__name__)


def coordinates_dp_lifecycle(parallel_config: ParallelConfig) -> bool:
    """Whether the coordinator propagates drain shutdowns across DP ranks and
    tracks their liveness. Elastic EP and fault tolerance manage rank
    membership themselves."""
    return (
        parallel_config.data_parallel_backend == "mp"
        and not parallel_config.enable_elastic_ep
        and not parallel_config.enable_fault_tolerance
    )


class PeerLiveness:
    """Heartbeat bookkeeping for the DP coordinator.

    Sends the coordinator's heartbeat to the engines and reports an engine
    that has gone silent for longer than `timeout_s`. An engine is only
    tracked once it has been heard from, so slow startups are not reported.
    """

    def __init__(self, timeout_s: float):
        self.timeout_s = timeout_s
        self.interval_s = min(5.0, timeout_s / 3)
        self.last_seen: dict[int, float] = {}
        self.next_heartbeat = 0.0
        self.detecting = True

    def tick(self, now: float, publish_back: zmq.Socket) -> int | None:
        """Send a heartbeat if due; return the index of a lost engine."""
        if now >= self.next_heartbeat:
            publish_back.send_multipart(
                (EngineCoreRequestType.DP_HEARTBEAT.value, msgspec.msgpack.encode(None))
            )
            self.next_heartbeat = now + self.interval_s
        if not self.detecting:
            return None
        for eng_index, seen in self.last_seen.items():
            if now - seen > self.timeout_s:
                return eng_index
        return None


class DPCoordinator:
    """Coordinator process used for data-parallel deployments (DP>1).

    Intermediates between multiple DP engine rank processes and one or more
    front-end API server processes.

    * Collects stats from each DP engine (currently just waiting and running
      queue lengths), and publishes these to all front-ends for use in
      load-balancing decisions.

    * Keeps track of the current DP "request wave" number and running state
      of the engines. This is received from the DP rank 0 engine and published
      to the front-end processes along with the current load stats.

      The engines alternate between a global running/paused state. The global
      "request wave" number is a count of the number of times that the workers
      collectively move from a running state to a paused state. This transition
      is synchronized via the all-reduce operation performed in the
      DPEngineCoreProc._has_global_unfinished_reqs method.

    * Broadcasts the START_DP_WAVE message to engines to move them from paused
      to running state when an idle engine receives a new request and notifies
      the coordinator. Only the engines start waves: a front-end's view of the
      running state can be stale, and a paused engine discards START_DP_WAVE.

    Engines will move into running state when receiving a new request or
    START_DP_WAVE message.

    Note that when deployed in External LB mode, no stats will be published by
    the engines and thus updates will only be sent to front-ends when the
    request wave / running state changes.
    """

    def __init__(
        self,
        parallel_config: ParallelConfig,
        enable_wave_coordination: bool = True,
        logging_config: LoggingConfig | None = None,
    ):
        dp_size = parallel_config.data_parallel_size
        assert dp_size > 1, "Coordinator only used for data parallel"

        host = parallel_config.data_parallel_master_ip

        # Assume coordinator is colocated with front-end procs when not in
        # either external or hybrid DP LB mode.
        local_only = not parallel_config.local_engines_only
        local_only_eng = dp_size == parallel_config.data_parallel_size_local
        # NOTE(yongji): handling scaling from intra-node to inter-node
        if parallel_config.enable_elastic_ep:
            local_only_eng = False

        front_publish_address = get_engine_client_zmq_addr(local_only, host=host)
        back_publish_address = get_engine_client_zmq_addr(local_only_eng, host=host)
        back_output_address = get_engine_client_zmq_addr(local_only_eng, host=host)

        context = get_mp_context()
        parent_zmq_addr_pipe, child_zmq_addr_pipe = context.Pipe(duplex=False)
        peer_timeout_s = (
            parallel_config.data_parallel_peer_timeout_seconds
            if enable_wave_coordination and coordinates_dp_lifecycle(parallel_config)
            else 0
        )
        self.proc: multiprocessing.Process = context.Process(
            target=DPCoordinatorProc.run_coordinator,
            name="VLLM_DP_Coordinator",
            kwargs={
                "engine_count": parallel_config.data_parallel_size,
                "front_publish_address": front_publish_address,
                "back_output_address": back_output_address,
                "back_publish_address": back_publish_address,
                "zmq_addr_pipe": child_zmq_addr_pipe,
                "enable_wave_coordination": enable_wave_coordination,
                "logging_config": logging_config,
                "peer_timeout_s": peer_timeout_s,
            },
            daemon=True,
        )
        self.proc.start()
        child_zmq_addr_pipe.close()
        self._zmq_addr_pipe = parent_zmq_addr_pipe
        self._startup_timeout = (
            parallel_config.data_parallel_coordinator_startup_timeout_seconds
        )
        self._coord_store: object | None = None
        self._finalizer = weakref.finalize(self, shutdown, [self.proc])

    def wait_for_startup(self) -> None:
        """Wait for the coordinator process to bind and report its addresses."""
        try:
            ready = multiprocessing.connection.wait(
                [self._zmq_addr_pipe, self.proc.sentinel],
                timeout=self._startup_timeout,
            )
            if not ready:
                raise RuntimeError(
                    "DP Coordinator process failed to report ZMQ addresses within "
                    f"timeout={self._startup_timeout} seconds during startup. "
                    "Set --data-parallel-coordinator-startup-timeout-seconds "
                    "to adjust this wait."
                )
            try:
                (
                    self.stats_publish_address,
                    self.coord_out_address,
                    self.coord_in_address,
                ) = self._zmq_addr_pipe.recv()
            except EOFError:
                raise RuntimeError(
                    "DP Coordinator process failed during startup."
                ) from None
        except BaseException:
            self._finalizer()
            raise
        finally:
            self._zmq_addr_pipe.close()

    def get_stats_publish_address(self) -> str:
        return self.stats_publish_address

    def get_engine_socket_addresses(self) -> tuple[str, str]:
        """Returns tuple of ZMQ input address, output address."""
        return self.coord_in_address, self.coord_out_address

    def shutdown(self, timeout: float | None = None) -> None:
        """Shutdown coordinator process with configurable timeout."""
        if self._finalizer.detach() is not None:
            shutdown([self.proc], timeout=timeout)


class EngineState:
    def __init__(self):
        # [waiting, running, kv_cache_usage]
        self.request_counts: list[int | float] = [0, 0, 0.0]


class DPCoordinatorProc:
    def __init__(
        self,
        engine_count: int,
        min_stats_update_interval_ms: int = 100,
        enable_wave_coordination: bool = True,
        peer_timeout_s: float = 0,
    ):
        set_process_title("DPCoordinator")
        self.ctx = zmq.Context()

        self.engines = [EngineState() for _ in range(engine_count)]

        self.stats_update_interval_ms = min_stats_update_interval_ms
        self.enable_wave_coordination = enable_wave_coordination
        self.peer_liveness = PeerLiveness(peer_timeout_s) if peer_timeout_s else None

    @staticmethod
    def run_coordinator(
        engine_count: int,
        front_publish_address: str,
        back_output_address: str,
        back_publish_address: str,
        zmq_addr_pipe=None,
        min_stats_update_interval_ms: int = 100,
        enable_wave_coordination: bool = True,
        logging_config: LoggingConfig | None = None,
        peer_timeout_s: float = 0,
    ):
        if logging_config is not None:
            configure_logging(logging_config)

        coordinator = DPCoordinatorProc(
            engine_count=engine_count,
            min_stats_update_interval_ms=min_stats_update_interval_ms,
            enable_wave_coordination=enable_wave_coordination,
            peer_timeout_s=peer_timeout_s,
        )
        try:
            coordinator.process_input_socket(
                front_publish_address,
                back_output_address,
                back_publish_address,
                zmq_addr_pipe,
            )
        except KeyboardInterrupt:
            logger.info("DP Coordinator process exiting")
        finally:
            if zmq_addr_pipe is not None:
                zmq_addr_pipe.close()

    def process_input_socket(
        self,
        front_publish_address: str,
        back_output_address: str,
        back_publish_address: str,
        zmq_addr_pipe=None,
    ):
        decoder = MsgpackDecoder(EngineCoreOutputs)

        # For tracking request wave progression.
        current_wave = 0
        engines_running = False
        dp_shutdown_sent = False
        peer_liveness = self.peer_liveness

        # For tracking request counts for internal load-balancing.
        stats_changed = False
        last_stats_step = -1
        last_stats_wave = -1
        last_step_counts: list[list[int | float]] | None = None

        with (
            make_zmq_socket(
                path=front_publish_address,  # IPC
                ctx=self.ctx,
                socket_type=zmq.XPUB,
                bind=True,
            ) as publish_front,
            make_zmq_socket(
                path=back_output_address,  # IPC or TCP
                ctx=self.ctx,
                socket_type=zmq.PULL,
                bind=True,
            ) as output_back,
            make_zmq_socket(
                path=back_publish_address,  # IPC or TCP
                ctx=self.ctx,
                socket_type=zmq.XPUB,
                bind=True,
            ) as publish_back,
        ):
            if zmq_addr_pipe is not None:
                try:
                    zmq_addr_pipe.send(
                        (
                            publish_front.getsockopt(zmq.LAST_ENDPOINT).decode(),
                            output_back.getsockopt(zmq.LAST_ENDPOINT).decode(),
                            publish_back.getsockopt(zmq.LAST_ENDPOINT).decode(),
                        )
                    )
                finally:
                    zmq_addr_pipe.close()
            # Wait until all engines subscribe.
            for _ in self.engines:
                if publish_back.recv() != b"\x01":
                    logger.error(
                        "DP Coordinator received unexpected message while "
                        "waiting for engines to subscribe"
                    )
                    return
            # Send ready message to engines.
            publish_back.send(b"READY")

            logger.info("All engine subscriptions received by DP coordinator")

            poller = zmq.Poller()
            poller.register(publish_front, zmq.POLLIN)
            poller.register(publish_back, zmq.POLLIN)
            poller.register(output_back, zmq.POLLIN)
            last_publish_time = 0
            while True:
                elapsed = int(time.time() * 1000) - last_publish_time
                # Send at stats_update_interval_ms interval if the stats have
                # changed, or otherwise every 5 seconds.
                wait_for = self.stats_update_interval_ms if stats_changed else 5000

                # Wait at least 50ms to ensure we've received all stats for
                # the current step. Only applicable to lockstep (MoE) DP;
                # non-lockstep engines have no synchronized step boundaries.
                if self.enable_wave_coordination and last_step_counts is None:
                    min_timeout = 50
                else:
                    min_timeout = 0

                timeout = max(min_timeout, wait_for - elapsed)
                if peer_liveness is not None:
                    until_heartbeat = peer_liveness.next_heartbeat - time.monotonic()
                    timeout = min(timeout, max(0, int(until_heartbeat * 1000)))
                events = poller.poll(timeout=timeout)
                if (
                    peer_liveness is not None
                    and (lost := peer_liveness.tick(time.monotonic(), publish_back))
                    is not None
                ):
                    logger.error(
                        "DP engine %d sent no heartbeat for %ss; failing the DP group.",
                        lost,
                        peer_liveness.timeout_s,
                    )
                    peer_liveness.detecting = False
                    publish_back.send_multipart(
                        (
                            EngineCoreRequestType.DP_PEER_LOST.value,
                            msgspec.msgpack.encode(lost),
                        )
                    )
                if not events:
                    if int(time.time() * 1000) - last_publish_time < wait_for:
                        # Woken only to send a heartbeat.
                        continue
                    # Poller timeout - publish current stats to front-ends.
                    if last_step_counts is not None:
                        engine_req_counts_list = last_step_counts
                        last_step_counts = None
                    else:
                        engine_req_counts_list = self._get_engine_counts()
                        stats_changed = False

                    to_publish = (engine_req_counts_list, current_wave, engines_running)
                    publish_front.send(msgspec.msgpack.encode(to_publish))
                    last_publish_time = int(time.time() * 1000)
                    continue

                events = dict(events)
                wave_state_changed = False

                if publish_back in events:
                    buffer = publish_back.recv()
                    if buffer == b"\x01":
                        # NOTE(yongji): newly started engine subscribed
                        # We need to send READY message here instead of receiving
                        # SCALE_ELASTIC_EP notification from engine core client
                        # as SCALE_ELASTIC_EP is only sent when
                        # new engines finished initialization.
                        # Subscription message, on the other hand, is sent
                        # by each engine during initialization
                        publish_back.send(b"READY")
                    elif buffer != b"\x00":
                        logger.error(
                            "DP Coordinator received unexpected message from engines"
                        )

                if publish_front in events:
                    buffer = publish_front.recv()
                    if buffer in (b"\x01", b"\x00"):
                        # Ignore subscription messages.
                        continue

                    decoded = msgspec.msgpack.decode(buffer)
                    if (
                        isinstance(decoded, (list, tuple))
                        and len(decoded) == 2
                        and decoded[0] == "SCALE_ELASTIC_EP"
                    ):
                        # Handle scale up notification
                        new_engine_count = decoded[1]
                        current_count = len(self.engines)
                        if new_engine_count > current_count:
                            for _ in range(new_engine_count - current_count):
                                self.engines.append(EngineState())
                            # NOTE(yongji): handle the case
                            # where newly started engines have current_wave = 0
                            # if existing engines just finished a wave
                            # and engine_running isn't updated yet at
                            # CoordinatorProc requests routed to newly started
                            # engines may not wake up existing engines, as long
                            # as 0 < request.wave < existing engines'
                            # current_wave
                            # we note that 0 is the wave number for the new
                            # engine
                            logger.info(
                                "DPCoordinator scaled up from %s to %s engines",
                                current_count,
                                new_engine_count,
                            )
                        else:
                            self.engines = self.engines[:new_engine_count]
                            logger.info(
                                "DPCoordinator scaled down from %s to %s engines",
                                current_count,
                                new_engine_count,
                            )
                        continue  # Skip normal engine notification processing

                    logger.error(
                        "DP Coordinator received unexpected message from front-end"
                    )

                if output_back in events:
                    # We received a message from one of the engines.

                    buffer = output_back.recv()
                    outputs: EngineCoreOutputs = decoder.decode(buffer)

                    assert not outputs.outputs
                    assert outputs.utility_output is None

                    eng_index = outputs.engine_index
                    if peer_liveness is not None:
                        peer_liveness.last_seen[eng_index] = time.monotonic()
                    if outputs.dp_shutdown and not dp_shutdown_sent:
                        # A drain shutdown on any rank drains the whole group.
                        logger.info(
                            "DP engine %d started a drain shutdown; draining all "
                            "DP engines.",
                            eng_index,
                        )
                        dp_shutdown_sent = True
                        if peer_liveness is not None:
                            # Ranks now exit on their own schedule.
                            peer_liveness.detecting = False
                        publish_back.send_multipart(
                            (
                                EngineCoreRequestType.DP_SHUTDOWN.value,
                                msgspec.msgpack.encode(eng_index),
                            )
                        )
                    scheduler_stats = outputs.scheduler_stats
                    if scheduler_stats:
                        # Elastic EP stats may arrive while the engine list changes.
                        if eng_index >= len(self.engines):
                            continue
                        # 1. Updated request load stats - update our local
                        # state with these.
                        stats = self.engines[eng_index].request_counts
                        if self.enable_wave_coordination:
                            # Steps are synchronized across lockstep (MoE) DP
                            # ranks; snapshot counts at step boundaries.
                            stats_step = scheduler_stats.step_counter
                            stats_wave = scheduler_stats.current_wave
                            if (
                                stats_wave > last_stats_wave
                                or stats_wave == last_stats_wave
                                and stats_step > last_stats_step
                            ):
                                if stats_changed:
                                    last_step_counts = self._get_engine_counts(
                                        do_copy=True
                                    )
                                last_stats_step = stats_step
                                last_stats_wave = stats_wave
                            elif stats_wave != last_stats_wave or (
                                stats_step != last_stats_step
                            ):
                                # Stats from different engines can arrive out of
                                # step order even when each engine reports in order.
                                logger.debug(
                                    "Received stats for out-of-order "
                                    "step (%d, %d) from engine %d (expected "
                                    "> (%d, %d))",
                                    stats_wave,
                                    stats_step,
                                    eng_index,
                                    last_stats_wave,
                                    last_stats_step,
                                )
                        stats[0] = scheduler_stats.num_waiting_reqs
                        stats[1] = scheduler_stats.num_running_reqs
                        stats[2] = scheduler_stats.kv_cache_usage
                        stats_changed = True

                    # Wave coordination: handle wave completion and start notifications
                    # Only process these when wave coordination is enabled
                    if self.enable_wave_coordination:
                        if (wave := outputs.wave_complete) is not None:
                            # 2. Notification from rank 0 engine that we've
                            # moved into the global paused state
                            # (engines_running==False).
                            if current_wave <= wave:
                                new_wave = wave + 1
                                logger.debug(
                                    "Moving DP wave from %d to %d.",
                                    current_wave,
                                    new_wave,
                                )
                                current_wave = new_wave
                                engines_running = False
                                wave_state_changed = True
                        elif (wave := outputs.start_wave) is not None and (
                            wave > current_wave
                            or (wave == current_wave and not engines_running)
                        ):
                            # 3. An engine started a wave (e.g. an idle engine
                            # received a request), so the others must join it.
                            logger.debug(
                                "Starting wave %d on notification from engine %d.",
                                wave,
                                eng_index,
                            )
                            current_wave = wave
                            engines_running = True
                            wave_state_changed = True
                            self._send_start_wave(publish_back, wave, eng_index)

                if wave_state_changed:
                    message = (None, current_wave, engines_running)
                    publish_front.send(msgspec.msgpack.encode(message))

    @staticmethod
    def _send_start_wave(
        socket: zmq.Socket, wave: int, exclude_engine_index: int | None
    ):
        """Broadcast the START_DP_WAVE message to all the engines.
        It includes the current wave number and index of engine which
        has already received a request with this wave number and so doesn't
        require additional notification.
        """
        wave_encoded = msgspec.msgpack.encode((wave, exclude_engine_index))
        socket.send_multipart((EngineCoreRequestType.START_DP_WAVE.value, wave_encoded))

    def _get_engine_counts(self, do_copy=False) -> list[list[int | float]]:
        """Return list of [waiting, running] count lists for each engine."""
        if do_copy:
            return [copy.copy(e.request_counts) for e in self.engines]
        return [e.request_counts for e in self.engines]
