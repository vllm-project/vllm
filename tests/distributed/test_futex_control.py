# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Actual packaged process-shared Endpoint controls; no substituted queue objects."""

from __future__ import annotations

import multiprocessing
import struct
import sys
import threading
import time
import unittest
from multiprocessing import shared_memory
from typing import Any, ClassVar


def native_reader(name, readers, capacity, rank, count, connection):
    """Separate-process consumer checks publication of the shared payload ring."""
    from vllm._shm_wait import Endpoint

    shm = shared_memory.SharedMemory(name=name)
    endpoint = None
    try:
        endpoint = Endpoint(shm.buf, readers, capacity, rank, False, 128)
        connection.send("ready")
        payload = 128 + readers * 128
        for sequence in range(count):
            index = endpoint.acquire(timeout=5)
            if struct.unpack_from("Q", shm.buf, payload + index * 8)[0] != sequence:
                raise AssertionError("shared payload published out of order")
            endpoint.release()
        connection.send(("complete", count))
    except BaseException as error:
        connection.send(("error", type(error).__name__, str(error)))
    finally:
        if endpoint is not None:
            del endpoint
        shm.close()
        connection.close()


class NativeControlTests(unittest.TestCase):
    """Packaged process-shared controls; separate from MessageQueue integration."""

    Endpoint: ClassVar[Any]

    @classmethod
    def setUpClass(cls):
        from vllm._shm_wait import Endpoint

        cls.Endpoint = Endpoint

    def setUp(self):
        self.shm = shared_memory.SharedMemory(create=True, size=128 + 128 + 4 * 8)
        self.writer = self.Endpoint(self.shm.buf, 1, 4, -1, True, 128)
        self.reader = self.Endpoint(self.shm.buf, 1, 4, 0, False, 128)

    def tearDown(self):
        del self.reader, self.writer
        self.shm.close()
        self.shm.unlink()

    def round_trip(self, readers):
        ctx = multiprocessing.get_context("spawn")
        capacity = 4
        count = 64
        shm = shared_memory.SharedMemory(
            create=True, size=128 + readers * 128 + capacity * 8
        )
        writer = self.Endpoint(shm.buf, readers, capacity, -1, True, 128)
        processes = []
        pipes = []
        try:
            for rank in range(readers):
                parent, child = ctx.Pipe()
                pipes.append(parent)
                process = ctx.Process(
                    target=native_reader,
                    args=(shm.name, readers, capacity, rank, count, child),
                )
                process.start()
                child.close()
                processes.append(process)
            for pipe in pipes:
                self.assertTrue(pipe.poll(10), "reader startup did not complete")
                self.assertEqual(pipe.recv(), "ready")
            for sequence in range(count):
                index = writer.acquire(timeout=5)
                struct.pack_into(
                    "Q", shm.buf, 128 + readers * 128 + index * 8, sequence
                )
                writer.release()
            for pipe, process in zip(pipes, processes):
                self.assertTrue(pipe.poll(10), "reader completion did not arrive")
                self.assertEqual(pipe.recv(), ("complete", count))
                process.join(5)
                self.assertEqual(process.exitcode, 0)
        finally:
            writer.cancel()
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join(5)
            for pipe in pipes:
                pipe.close()
            del writer
            shm.close()
            shm.unlink()

    def test_native_one_reader_publication(self):
        self.round_trip(1)

    def test_native_eight_reader_publication(self):
        self.round_trip(8)

    def test_native_deadline_unregisters_waiter(self):
        with self.assertRaises(TimeoutError):
            self.reader.acquire(timeout=0.02)
        self.assertEqual(self.reader.snapshot()["reader_waiters"], 0)

    def test_native_aborted_write_does_not_publish(self):
        self.writer.acquire(timeout=0)
        self.writer.release(False)
        self.assertEqual(self.writer.snapshot()["published"], 0)
        with self.assertRaises(TimeoutError):
            self.reader.acquire(timeout=0)

    def test_native_writer_close_drains_committed_payload(self):
        self.writer.acquire(timeout=0)
        self.writer.release()
        self.writer.cancel()
        self.assertEqual(self.reader.acquire(timeout=0), 0)
        self.reader.release()
        with self.assertRaises(BrokenPipeError):
            self.reader.acquire(timeout=0)

    def test_native_reader_close_rejects_writer(self):
        self.reader.cancel()
        with self.assertRaises(BrokenPipeError):
            self.writer.acquire(timeout=0)

    def test_native_readable_does_not_reserve_or_consume(self):
        self.assertFalse(self.reader.readable())
        self.writer.acquire(timeout=0)
        self.writer.release(False)
        self.assertFalse(self.reader.readable())
        self.writer.acquire(timeout=0)
        self.writer.release()
        self.assertTrue(self.reader.readable())
        self.assertTrue(self.reader.readable())
        self.assertEqual(self.reader.acquire(timeout=0), 0)
        self.reader.release()
        self.assertFalse(self.reader.readable())

    def test_native_readable_preserves_close_and_drain_semantics(self):
        self.writer.acquire(timeout=0)
        self.writer.release()
        self.writer.cancel()
        self.assertTrue(self.reader.readable())
        self.reader.acquire(timeout=0)
        self.reader.release()
        with self.assertRaises(BrokenPipeError):
            self.reader.readable()
        self.reader.cancel()
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.reader.readable()

    def test_native_readable_rejects_writer_and_acquired_reader(self):
        with self.assertRaisesRegex(RuntimeError, "idle reader"):
            self.writer.readable()
        self.writer.acquire(timeout=0)
        self.writer.release()
        self.reader.acquire(timeout=0)
        try:
            with self.assertRaisesRegex(RuntimeError, "idle reader"):
                self.reader.readable()
        finally:
            self.reader.release()

    def test_native_cancel_wakes_blocked_reader(self):
        errors = []

        def wait():
            try:
                self.reader.acquire(timeout=2)
            except BaseException as error:
                errors.append(error)

        thread = threading.Thread(target=wait)
        thread.start()
        deadline = time.monotonic() + 1
        while (
            self.reader.snapshot()["reader_waiters"] == 0
            and time.monotonic() < deadline
        ):
            time.sleep(0.001)
        try:
            self.assertEqual(self.reader.snapshot()["reader_waiters"], 1)
        finally:
            self.reader.cancel()
            thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], RuntimeError)

    def test_native_invalid_geometry_cannot_reinitialize_shared_control(self):
        with self.assertRaises(ValueError):
            self.Endpoint(self.shm.buf, 1, 4, 0, True, 128)
        with self.assertRaises(ValueError):
            self.Endpoint(self.shm.buf, 1, 3, 0, False, 128)
        self.assertEqual(self.writer.snapshot()["published"], 0)

    def test_native_release_requires_acquisition(self):
        with self.assertRaises(RuntimeError):
            self.reader.release()

    def test_packaged_heap_type_survives_repeated_endpoint_destruction(self):
        before = sys.getrefcount(self.Endpoint)
        for _ in range(1000):
            endpoint = self.Endpoint(self.shm.buf, 1, 4, 0, False, 128)
            self.assertEqual(type(endpoint).__module__, "vllm._shm_wait")
            del endpoint
        self.assertEqual(sys.getrefcount(self.Endpoint), before)


class WaitCounterTests(unittest.TestCase):
    """Endpoint.stats(): the wait rules as counters of the owning thread."""

    Endpoint: ClassVar[Any]

    @classmethod
    def setUpClass(cls):
        from vllm._shm_wait import Endpoint

        cls.Endpoint = Endpoint

    def setUp(self):
        self.shm = shared_memory.SharedMemory(create=True, size=128 + 128 + 4 * 8)
        self.writer = self.Endpoint(self.shm.buf, 1, 4, -1, True, 128)
        self.reader = self.Endpoint(self.shm.buf, 1, 4, 0, False, 128)

    def tearDown(self):
        del self.reader, self.writer
        self.shm.close()
        self.shm.unlink()

    def publish(self):
        self.writer.acquire(timeout=1)
        self.writer.release()

    def test_acquire_of_a_ready_slot_keeps_the_gil_and_skips_the_kernel(self):
        self.publish()
        self.reader.acquire(timeout=1)
        self.reader.release()
        stats = self.reader.stats()
        self.assertEqual((stats["fast"], stats["parks"]), (1, 0))

    def test_publication_without_waiter_makes_no_wake(self):
        self.publish()
        stats = self.writer.stats()
        self.assertEqual((stats["wakes"], stats["wakes_skipped"]), (0, 1))

    def test_publication_wakes_a_waiting_reader(self):
        result: list[Any] = []

        def run():
            try:
                result.append(self.reader.acquire(timeout=5))
                self.reader.release()
            except BaseException as error:
                result.append(error)

        thread = threading.Thread(target=run)
        thread.start()
        deadline = time.monotonic() + 2
        while self.reader.snapshot()["reader_waiters"] != 1:
            self.assertLess(time.monotonic(), deadline, "reader never announced")
            time.sleep(0.001)
        self.publish()
        thread.join(5)
        self.assertEqual(len(result), 1)
        self.assertNotIsInstance(result[0], BaseException)
        reader, writer = self.reader.stats(), self.writer.stats()
        self.assertEqual(writer["wakes"], 1)
        self.assertEqual((reader["waits"], reader["fast"]), (1, 0))
        # Parked and woken, or saw the publication on its recheck.
        self.assertGreaterEqual(reader["parks"] + reader["recheck_ready"], 1)
        self.assertEqual(reader["woken"], reader["parks"])

    def test_acknowledgement_wakes_a_parked_writer(self):
        for _ in range(4):  # fill the ring: capacity 4, nothing consumed yet
            self.publish()
        result: list[Any] = []

        def run():
            try:
                result.append(self.writer.acquire(timeout=5))
                self.writer.release()
            except BaseException as error:
                result.append(error)

        thread = threading.Thread(target=run)
        thread.start()
        deadline = time.monotonic() + 2
        while self.writer.snapshot()["writer_waiting"] != 1:
            self.assertLess(time.monotonic(), deadline, "writer never announced")
            time.sleep(0.001)
        self.reader.acquire(timeout=1)
        self.reader.release()  # frees the oldest slot: the writer must wake now
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(result), 1)
        self.assertNotIsInstance(result[0], BaseException)
        reader, writer = self.reader.stats(), self.writer.stats()
        self.assertEqual(reader["wakes"], 1)
        self.assertEqual(writer["timeouts"], 0)
        # Parked and woken, or saw the free slot on its recheck.
        self.assertGreaterEqual(writer["parks"] + writer["recheck_ready"], 1)
        self.assertEqual(writer["woken"], writer["parks"])

    def test_deadline_counts_a_timeout_without_work(self):
        with self.assertRaises(TimeoutError):
            self.reader.acquire(timeout=0.05)
        stats = self.reader.stats()
        self.assertEqual((stats["timeouts"], stats["timeouts_with_work"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
