# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Native doorbell and Endpoint.wait_readable from the packaged vllm._shm_wait.

No torch: these exercise the real extension, its counters and the kernel's
futex calls. The counters show the wait rules directly: work that is already
there costs no syscall, a ring with no parked waiter makes no wake, and a burst
of rings during one park makes one wake.
"""

from __future__ import annotations

import os
import random
import select
import threading
import time
import unittest
from multiprocessing import shared_memory
from typing import Any, ClassVar


def wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.001)
    return True


class DoorbellTests(unittest.TestCase):
    Doorbell: ClassVar[Any]

    @classmethod
    def setUpClass(cls):
        from vllm._shm_wait import Doorbell

        cls.Doorbell = Doorbell

    def test_ring_without_waiter_makes_no_wake(self):
        bell = self.Doorbell(fd=True)
        for _ in range(100):
            bell.ring()
        self.assertEqual(bell.value(), 100)
        stats = bell.stats()
        self.assertEqual((stats["wakes"], stats["fd_writes"]), (0, 0))
        self.assertEqual(select.select([bell.fileno()], [], [], 0)[0], [])

    def test_eventfd_is_written_once_per_arm(self):
        bell = self.Doorbell(fd=True)
        fd = bell.fileno()
        seen = bell.value()
        self.assertTrue(bell.arm_fd(seen))
        for _ in range(10):  # a burst while armed: one write
            bell.ring()
        self.assertEqual(select.select([fd], [], [], 1)[0], [fd])
        bell.disarm_fd()  # drains
        self.assertEqual(select.select([fd], [], [], 0)[0], [])
        self.assertEqual(bell.stats()["fd_writes"], 1)
        self.assertEqual(bell.stats()["wakes"], 0)

    def test_arm_fd_after_a_ring_says_do_not_poll(self):
        bell = self.Doorbell(fd=True)
        seen = bell.value()
        bell.ring()
        self.assertFalse(bell.arm_fd(seen))
        self.assertEqual(select.select([bell.fileno()], [], [], 0)[0], [])
        self.assertTrue(bell.arm_fd(bell.value()))
        with self.assertRaisesRegex(RuntimeError, "already being waited"):
            bell.arm_fd(bell.value())
        bell.disarm_fd()
        stats = bell.stats()
        self.assertEqual((stats["fd_arms"], stats["fd_arms_skipped"]), (1, 1))

    def test_eventfd_ring_from_another_thread_wakes_the_poller(self):
        bell = self.Doorbell(fd=True)
        rng = random.Random(99)
        for _ in range(200):
            seen = bell.value()
            delay = rng.choice((0.0, 1e-5, 1e-4, 5e-4))

            def ring_after(d: float = delay) -> None:
                time.sleep(d)
                bell.ring()

            thread = threading.Thread(target=ring_after)
            thread.start()
            if bell.arm_fd(seen):
                try:
                    ready = select.select([bell.fileno()], [], [], 5)[0]
                    self.assertEqual(ready, [bell.fileno()], "a ring was lost")
                finally:
                    bell.disarm_fd()
            thread.join(5)
        self.assertLessEqual(bell.stats()["fd_writes"], bell.stats()["fd_arms"])

    def test_close_writes_the_eventfd(self):
        bell = self.Doorbell(fd=True)
        bell.close()
        self.assertEqual(select.select([bell.fileno()], [], [], 1)[0], [bell.fileno()])
        self.assertFalse(bell.arm_fd(bell.value()))

    def test_invalid_arguments(self):
        bell = self.Doorbell()
        with self.assertRaises(ValueError):
            bell.fileno()
        with self.assertRaises(ValueError):
            bell.arm_fd(0)
        bell = self.Doorbell(fd=True)
        with self.assertRaises(ValueError):
            bell.arm_fd(1 << 32)
        with self.assertRaises(OverflowError):
            bell.arm_fd(-1)

    def test_heap_type_survives_repeated_destruction(self):
        import sys

        before = sys.getrefcount(self.Doorbell)
        fds_before = len(os.listdir("/proc/self/fd"))
        for _ in range(500):
            bell = self.Doorbell(fd=True)
            bell.ring()
            del bell
        self.assertEqual(sys.getrefcount(self.Doorbell), before)
        self.assertEqual(len(os.listdir("/proc/self/fd")), fds_before)


class NewDoorbellTests(unittest.TestCase):
    """shm_doorbell.new_doorbell(backend): VLLM_SHM_WAIT_BACKEND resolved once."""

    Doorbell: ClassVar[Any]

    @classmethod
    def setUpClass(cls):
        from vllm._shm_wait import Doorbell

        cls.Doorbell = Doorbell

    def test_backend_resolution(self):
        from vllm.distributed.device_communicators.shm_doorbell import new_doorbell

        self.assertIsNone(new_doorbell("stock"))
        self.assertIsNone(new_doorbell("stock", fd=True))
        for backend in ("auto", "futex"):
            bell = new_doorbell(backend)
            assert bell is not None
            self.assertIsInstance(bell, self.Doorbell)
            with self.assertRaises(ValueError):
                bell.fileno()  # no eventfd without fd=True
            fd_bell = new_doorbell(backend, fd=True)
            assert fd_bell is not None
            self.assertGreaterEqual(fd_bell.fileno(), 0)
        self.assertIsInstance(new_doorbell(fd=True), self.Doorbell)  # auto: default


class WaitReadableTests(unittest.TestCase):
    Doorbell: ClassVar[Any]
    Endpoint: ClassVar[Any]

    @classmethod
    def setUpClass(cls):
        from vllm._shm_wait import Doorbell, Endpoint

        cls.Doorbell = Doorbell
        cls.Endpoint = Endpoint

    def setUp(self):
        self.shm = shared_memory.SharedMemory(create=True, size=128 + 128)
        self.writer = self.Endpoint(self.shm.buf, 1, 4, -1, True, 128)
        self.reader = self.Endpoint(self.shm.buf, 1, 4, 0, False, 128)
        self.bell = self.Doorbell(fd=True)

    def tearDown(self):
        del self.reader, self.writer
        self.shm.close()
        self.shm.unlink()

    def publish(self):
        self.writer.acquire(timeout=1)
        self.writer.release()

    def park_in_thread(self, timeout=5):
        result: list[Any] = []
        seen = self.bell.value()

        def run():
            try:
                result.append(self.reader.wait_readable(self.bell, seen, timeout))
            except BaseException as error:
                result.append(error)

        thread = threading.Thread(target=run)
        thread.start()
        self.assertTrue(
            wait_until(lambda: self.reader.snapshot()["reader_waiters"] == 1)
        )
        return thread, result

    def test_published_message_returns_without_parking(self):
        self.publish()
        self.assertTrue(self.reader.wait_readable(self.bell, self.bell.value(), 5))
        stats = self.reader.stats()
        self.assertEqual((stats["fast"], stats["parks"]), (1, 0))
        # Nothing was consumed.
        self.assertTrue(self.reader.readable())

    def test_rung_doorbell_returns_false_without_parking(self):
        seen = self.bell.value()
        self.bell.ring()
        self.assertFalse(self.reader.wait_readable(self.bell, seen, 5))
        stats = self.reader.stats()
        self.assertEqual((stats["parks"], stats["doorbell_returns"]), (0, 1))

    def test_publication_wakes_parked_reader(self):
        thread, result = self.park_in_thread()
        self.publish()
        thread.join(5)
        self.assertEqual(result, [True])
        self.assertEqual(self.reader.stats()["parks"], 1)
        self.assertEqual(self.writer.stats()["wakes"], 1)
        self.assertEqual(self.reader.snapshot()["reader_waiters"], 0)

    def test_ring_wakes_parked_reader(self):
        thread, result = self.park_in_thread()
        self.bell.ring()
        thread.join(5)
        self.assertEqual(result, [False])
        self.assertEqual(self.bell.stats()["wakes"], 1)
        self.assertEqual(self.reader.stats()["doorbell_returns"], 1)
        self.assertFalse(self.reader.readable())

    def test_burst_of_rings_wakes_parked_reader_once(self):
        thread, result = self.park_in_thread()
        for _ in range(100):
            self.bell.ring()
        thread.join(5)
        self.assertEqual(result, [False])
        self.assertEqual(self.bell.stats()["wakes"], 1)
        self.assertEqual(self.reader.stats()["parks"], 1)

    def test_doorbell_close_wakes_parked_reader(self):
        thread, result = self.park_in_thread()
        self.bell.close()
        thread.join(5)
        self.assertEqual(result, [False])
        # Later waits return at once.
        self.assertFalse(self.reader.wait_readable(self.bell, self.bell.value(), 5))
        self.assertEqual(self.reader.stats()["parks"], 1)

    def test_doorbell_waited_concurrently_is_rejected(self):
        thread, result = self.park_in_thread()
        try:
            with self.assertRaisesRegex(RuntimeError, "already being waited"):
                self.bell.arm_fd(self.bell.value())
        finally:
            self.bell.ring()
            thread.join(5)
        self.assertEqual(result, [False])

    def test_invalid_timeouts(self):
        for timeout in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.reader.wait_readable(self.bell, self.bell.value(), timeout)

    def test_deadline_returns_false_and_unregisters(self):
        start = time.monotonic()
        self.assertFalse(self.reader.wait_readable(self.bell, self.bell.value(), 0.05))
        self.assertGreaterEqual(time.monotonic() - start, 0.045)
        self.assertEqual(self.reader.snapshot()["reader_waiters"], 0)
        self.assertEqual(self.reader.stats()["timeouts"], 1)

    def test_writer_close_raises_in_a_parked_reader(self):
        thread, result = self.park_in_thread()
        self.writer.cancel()
        thread.join(5)
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], BrokenPipeError)

    def test_doorbell_cannot_be_waited_twice(self):
        bell = self.Doorbell(fd=True)
        self.assertTrue(bell.arm_fd(bell.value()))
        try:
            with self.assertRaisesRegex(RuntimeError, "doorbell"):
                self.reader.wait_readable(bell, bell.value(), 0)
        finally:
            bell.disarm_fd()

    def test_writer_and_busy_reader_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "idle reader"):
            self.writer.wait_readable(self.bell, 0, 0)
        self.publish()
        self.reader.acquire(timeout=0)
        try:
            with self.assertRaisesRegex(RuntimeError, "idle reader"):
                self.reader.wait_readable(self.bell, 0, 0)
        finally:
            self.reader.release()

    def test_no_wake_is_lost_under_random_interleavings(self):
        rng = random.Random(4321)
        for _ in range(200):
            ring = rng.random() < 0.5
            delay = rng.choice((0.0, 1e-5, 1e-4, 5e-4))
            seen = self.bell.value()

            def produce(ring=ring, delay=delay):
                if delay:
                    time.sleep(delay)
                if ring:
                    self.bell.ring()
                else:
                    self.publish()

            thread = threading.Thread(target=produce)
            thread.start()
            readable = self.reader.wait_readable(self.bell, seen, 5)
            thread.join(5)
            if ring:
                self.assertFalse(readable)
            else:
                self.assertTrue(readable)
                self.reader.acquire(timeout=0)
                self.reader.release()
        stats = self.reader.stats()
        self.assertEqual(stats["timeouts"], 0)
        self.assertEqual(stats["timeouts_with_work"], 0)


class WaitForPutTests(unittest.TestCase):
    """The engine core's capped wait for an input: DoorbellQueue.wait_for_put
    ends when a put arrives (the stock queue keeps a plain sleep: core.py)."""

    sd: ClassVar[Any]

    @classmethod
    def setUpClass(cls):
        from vllm.distributed.device_communicators import shm_doorbell

        cls.sd = shm_doorbell

    def doorbell_queue(self):
        bell = self.sd.new_doorbell("futex", fd=True)
        self.assertIsNotNone(bell)
        return self.sd.DoorbellQueue(bell)

    def timed_wait(self, inputs, timeout: float) -> float:
        start = time.monotonic()
        inputs.wait_for_put(timeout)
        return time.monotonic() - start

    def test_queued_input_returns_at_once_without_an_arm(self):
        inputs = self.doorbell_queue()
        inputs.put("input")
        arms = inputs.doorbell.stats()["fd_arms"]
        self.assertLess(self.timed_wait(inputs, 10.0), 1.0)
        self.assertEqual(inputs.doorbell.stats()["fd_arms"], arms)

    def test_a_put_during_the_wait_ends_it(self):
        inputs = self.doorbell_queue()
        threading.Timer(0.05, inputs.put, args=("input",)).start()
        waited = self.timed_wait(inputs, 10.0)
        self.assertGreaterEqual(waited, 0.04)
        self.assertLess(waited, 5.0)  # well under the 10 s cap
        self.assertEqual(inputs.get_nowait(), "input")

    def test_no_input_waits_about_the_cap(self):
        inputs = self.doorbell_queue()
        waited = self.timed_wait(inputs, 0.1)
        self.assertGreaterEqual(waited, 0.09)
        self.assertLess(waited, 2.0)
        self.assertTrue(inputs.empty())

    def test_a_ring_between_value_and_the_arm_returns_at_once(self):
        inputs = self.doorbell_queue()
        bell = inputs.doorbell

        class RingAfterValue:  # a put lands between the value read and the arm
            def value(self):
                seen = bell.value()
                bell.ring()
                return seen

            def __getattr__(self, name):
                return getattr(bell, name)

        inputs.doorbell = RingAfterValue()
        skipped = bell.stats()["fd_arms_skipped"]
        self.assertLess(self.timed_wait(inputs, 10.0), 1.0)
        self.assertEqual(bell.stats()["fd_arms_skipped"], skipped + 1)

    def test_a_closed_doorbell_returns_at_once(self):
        inputs = self.doorbell_queue()
        inputs.doorbell.close()
        self.assertLess(self.timed_wait(inputs, 10.0), 1.0)


if __name__ == "__main__":
    unittest.main()
