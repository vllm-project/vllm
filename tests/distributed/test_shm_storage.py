# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing
import random
import threading
import time
import traceback
import unittest
from multiprocessing import Lock

import torch

# Assuming these are imported from your module
from vllm.distributed.device_communicators.shm_object_storage import (
    MsgpackSerde,
    SingleWriterShmObjectStorage,
    SingleWriterShmRingBuffer,
)
from vllm.multimodal.inputs import (
    MultiModalFieldElem,
    MultiModalKwargsItem,
    MultiModalSharedField,
)


def _dummy_elem(size: int):
    return MultiModalFieldElem(
        data=torch.empty((size,), dtype=torch.int8),
        field=MultiModalSharedField(batch_size=1),
    )


def _dummy_item(size_by_key: dict[str, int]):
    return MultiModalKwargsItem(
        {key: _dummy_elem(size) for key, size in size_by_key.items()}
    )


class TestSingleWriterShmObjectStorage(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures before each test method."""
        ring_buffer = SingleWriterShmRingBuffer(
            data_buffer_size=1024 * 100,
            create=True,  # 10 MB buffer
        )
        self.storage = SingleWriterShmObjectStorage(
            max_object_size=1024 * 10,  # 10KB max object
            n_readers=2,
            ring_buffer=ring_buffer,
            serde_class=MsgpackSerde,
            reader_lock=Lock(),
        )

    def tearDown(self):
        """Clean up after each test."""
        if self.storage:
            self.storage.close()

    def test_minimal_put_get_cycle(self):
        """Test basic put and get operations."""
        key = "test_key"
        value = _dummy_item({"field1": 10, "field2": 20})

        # Put operation
        address, monotonic_id = self.storage.put(key, value)

        # Verify key is in index
        self.assertIn(key, self.storage.key_index)
        self.assertEqual(self.storage.key_index[key], (address, monotonic_id))
        self.assertEqual(self.storage.id_index[monotonic_id], key)

        # Get operation
        result = self.storage.get(address, monotonic_id)

        # Verify result
        self.assertEqual(result, value)

    def test_put_same_key_twice(self):
        """Test behavior when putting the same key multiple times."""
        key = "duplicate_key"
        value1 = "first value"
        value2 = "second value"

        # First put
        address1, id1 = self.storage.put(key, value1)
        retrieved1 = self.storage.get(address1, id1)
        self.assertEqual(retrieved1, value1)

        # should raise an error on second put
        with self.assertRaises(ValueError) as context:
            self.storage.put(key, value2)

        self.assertIn("already exists in the storage", str(context.exception))

    def test_large_object_rejection(self):
        """Test that objects exceeding max_object_size are rejected."""
        # Create an object larger than max_object_size
        large_data = "x" * (self.storage.max_object_size + 100)

        with self.assertRaises(ValueError) as context:
            self.storage.put("large_key", large_data)

        self.assertIn("exceeds max object size", str(context.exception))

    def test_buffer_overflow_and_cleanup(self):
        """Test behavior when buffer fills up and needs cleanup."""
        # Fill up the buffer with many small objects
        stored_items = []

        try:
            for i in range(1000):  # Try to store many items
                key = f"item_{i}"
                value = f"data_{i}" * 100  # Make it reasonably sized
                address, monotonic_id = self.storage.put(key, value)
                stored_items.append((key, value, address, monotonic_id))
        except MemoryError:
            print(f"Buffer filled after {len(stored_items)} items")

        # Verify that some items are still accessible
        accessible_count = 0
        for _, original_value, address, monotonic_id in stored_items:
            for _ in range(self.storage.n_readers):
                retrieved = self.storage.get(address, monotonic_id)
            if retrieved == original_value:
                accessible_count += 1

        self.assertEqual(accessible_count, len(stored_items))

        try:
            for i in range(len(stored_items), 1000):  # Try to store many items
                key = f"item_{i}"
                value = f"data_{i}" * 100  # Make it reasonably sized
                address, monotonic_id = self.storage.put(key, value)
                stored_items.append((key, value, address, monotonic_id))
        except MemoryError:
            print(f"Buffer filled after {len(stored_items)} items")

        # Verify that some items are still accessibles
        for key, original_value, address, monotonic_id in stored_items:
            try:
                for _ in range(self.storage.n_readers):
                    retrieved = self.storage.get(address, monotonic_id)
                if retrieved == original_value:
                    accessible_count += 1
            except ValueError as e:
                print(f"Error retrieving {key}: {e}")

        # some items from the first batch may still be accessible
        self.assertGreaterEqual(accessible_count, len(stored_items))

    def test_blocking_unread_object(self):
        """Test behavior when buffer fills up and needs cleanup."""
        # Fill up the buffer with many small objects
        stored_items = []

        try:
            for i in range(1000):  # Try to store many items
                key = f"item_{i}"
                value = f"data_{i}" * 100  # Make it reasonably sized
                address, monotonic_id = self.storage.put(key, value)
                stored_items.append((key, value, address, monotonic_id))
        except MemoryError:
            print(f"Buffer filled after {len(stored_items)} items")

        # read all items except the first one
        # to simulate a blocking situation
        accessible_count = 0
        for _, original_value, address, monotonic_id in stored_items[1:]:
            for _ in range(self.storage.n_readers):
                retrieved = self.storage.get(address, monotonic_id)
            if retrieved == original_value:
                accessible_count += 1

        self.assertEqual(accessible_count, len(stored_items) - 1)

        try:
            key = f"item_{len(stored_items)}"
            value = f"data_{len(stored_items)}" * 100
            address, monotonic_id = self.storage.put(key, value)
        except MemoryError:
            print(f"Buffer filled after {len(stored_items)} items")

        # read the first item
        for _ in range(self.storage.n_readers):
            key, original_value, address, monotonic_id = stored_items[0]
            retrieved = self.storage.get(address, monotonic_id)
            self.assertEqual(retrieved, original_value)

        try:
            for i in range(len(stored_items), 1000):  # Try to store many items
                key = f"item_{i}"
                value = f"data_{i}" * 100  # Make it reasonably sized
                address, monotonic_id = self.storage.put(key, value)
                stored_items.append((key, value, address, monotonic_id))
        except MemoryError:
            print(f"Buffer filled after {len(stored_items)} items")

        # some items from the first batch may still be accessible
        self.assertGreaterEqual(len(stored_items), accessible_count + 10)

    def test_invalid_get_operations(self):
        """Test various invalid get operations."""
        # Test with non-existent address
        with self.assertRaises(ValueError):  # Could be various exceptions
            self.storage.get(99999, 1)

        # Store something first
        address, monotonic_id = self.storage.put("test", "value")

        # Test with wrong monotonic_id
        with self.assertRaises(ValueError) as context:
            self.storage.get(address, monotonic_id + 100)

        self.assertIn("has been modified or is invalid", str(context.exception))

    def test_clear_storage(self):
        """Test clearing the storage."""
        # Store some items
        for i in range(5):
            self.storage.put(f"item_{i}", f"value_{i}")

        # Clear the storage
        self.storage.clear()

        # Verify that all indices are empty
        self.assertEqual(len(self.storage.key_index), 0)
        self.assertEqual(len(self.storage.id_index), 0)
        self.assertEqual(len(self.storage.ring_buffer.metadata), 0)

        # Verify that new items can be added after clearing. IDs keep
        # increasing so handles issued before the clear cannot alias new data.
        address, monotonic_id = self.storage.put("new_item", "new_value")
        self.assertIn("new_item", self.storage.key_index)
        self.assertEqual((address, monotonic_id), (0, 5))

    def _open_reader(self) -> SingleWriterShmObjectStorage:
        reader = SingleWriterShmObjectStorage.create_from_handle(self.storage.handle())
        self.addCleanup(reader.close)
        return reader

    def test_reader_get_and_touch_each_require_valid_signature(self):
        address, monotonic_id = self.storage.put("key", "value")
        signature = self.storage.get_signature("key")
        reader = self._open_reader()

        reader.touch("key", address, monotonic_id, signature)
        self.assertEqual(reader.get(address, monotonic_id, signature, "key"), "value")

        flipped = [signature[0] ^ 1, *signature[1:]]
        for bad in (None, flipped, [signature], signature[:-1], [256] * 32):
            with self.assertRaisesRegex(ValueError, "SHM handle signature"):
                reader.get(address, monotonic_id, bad, "key")
            with self.assertRaisesRegex(ValueError, "SHM handle signature"):
                reader.touch("key", address, monotonic_id, bad)

    def test_signature_is_bound_to_key_and_address(self):
        address, monotonic_id = self.storage.put("key", "value")
        signature = self.storage.get_signature("key")
        reader = self._open_reader()

        with self.assertRaisesRegex(ValueError, "SHM handle signature"):
            reader.get(address, monotonic_id, signature, "other_key")
        with self.assertRaisesRegex(ValueError, "SHM handle signature"):
            reader.get(address + 1, monotonic_id, signature, "key")

    def test_writer_rejects_handle_no_longer_in_key_index(self):
        address, monotonic_id = self.storage.put("key", "value")
        signature = self.storage.get_signature("key")
        self.storage.verify_signature("key", address, monotonic_id, signature)

        self.storage.clear()

        with self.assertRaisesRegex(ValueError, "SHM handle signature"):
            self.storage.verify_signature("key", address, monotonic_id, signature)

    def test_handle_issued_before_clear_reads_own_data_until_reused(self):
        address, monotonic_id = self.storage.put("key", "value")
        signature = self.storage.get_signature("key")
        reader = self._open_reader()

        self.storage.clear()

        # Requests still draining after a clear keep reading their own data.
        self.assertEqual(reader.get(address, monotonic_id, signature, "key"), "value")

        self.storage.put("key", "new_value")

        with self.assertRaisesRegex(ValueError, "modified or is invalid"):
            reader.get(address, monotonic_id, signature, "key")
        with self.assertRaisesRegex(ValueError, "modified or is invalid"):
            reader.touch("key", address, monotonic_id, signature)


class TestMsgpackSerdeMarkerFormat(unittest.TestCase):
    """Format-marker payloads written by the Rust frontend's shm cache."""

    def test_deserialize_marker_prefixed_msgpack_body(self):
        """A payload starting with 0x01 decodes as a raw msgpack body."""
        serde = MsgpackSerde()
        value = _dummy_item({"field1": 10, "field2": 20})

        # All tensors are small, so they stay inline as ext type 3 raw views.
        (body,) = serde.encoder.encode(value)
        payload = b"\x01" + bytes(body)

        result = serde.deserialize(memoryview(payload))
        self.assertEqual(result, value)

    def test_deserialize_legacy_pickle_format_unchanged(self):
        """Legacy payloads start with \\x80 (pickle PROTO), not the marker."""
        serde = MsgpackSerde()
        value = _dummy_item({"field1": 10})
        frames, _, metadata, _ = serde.serialize(value)
        payload = metadata + b"".join(bytes(frame) for frame in frames)
        self.assertEqual(payload[0], 0x80)

        result = serde.deserialize(memoryview(payload))
        self.assertEqual(result, value)


class TestShmObjectStorageReferenceCounting(unittest.TestCase):
    """One writer and four readers, as with tensor-parallel workers."""

    def setUp(self):
        ring_buffer = SingleWriterShmRingBuffer(
            data_buffer_size=1024 * 100, create=True
        )
        self.writer = SingleWriterShmObjectStorage(
            max_object_size=1024 * 10,
            n_readers=4,
            ring_buffer=ring_buffer,
            serde_class=MsgpackSerde,
        )
        self.addCleanup(self.writer.close)
        handle = self.writer.handle()
        handle.reader_lock = Lock()
        self.readers = [
            SingleWriterShmObjectStorage.create_from_handle(handle) for _ in range(4)
        ]
        for reader in self.readers:
            self.addCleanup(reader.close)

    def _reference(self, key: str) -> tuple[int, int, list[int], str]:
        """Take one writer reference to the key, as one request item does."""
        if self.writer.is_cached(key):
            address, monotonic_id = self.writer.get_cached(key)
        else:
            address, monotonic_id = self.writer.put(key, "value")
        return address, monotonic_id, self.writer.get_signature(key), key

    @staticmethod
    def _touch(reader: SingleWriterShmObjectStorage, reference) -> None:
        address, monotonic_id, signature, key = reference
        reader.touch(key, address, monotonic_id, signature)

    def _is_evictable(self, key: str) -> bool:
        self.writer.free_unused()
        return not self.writer.is_cached(key)

    def test_item_referenced_again_before_every_reader_fetched_it(self):
        """A second request must not leave the item unevictable forever."""
        first = self._reference("image")
        self.writer.touch("image")
        second = self._reference("image")
        self.writer.release_touches()

        # Every reader starts on the first request; the ones that finish it
        # go on to the second while the others are still fetching.
        for reader in self.readers:
            self._touch(reader, first)
        for reader in self.readers:
            reader.get(*first)
            self._touch(reader, second)
            reader.get(*second)

        self.assertTrue(self._is_evictable("image"))

    def test_new_item_twice_in_one_request_is_not_evicted_early(self):
        """The item must stay until the last reader has fetched it."""
        self.writer.touch("image")
        references = [self._reference("image"), self._reference("image")]
        self.writer.release_touches()

        for reader in self.readers[:-1]:
            for reference in references:
                self._touch(reader, reference)
            for reference in references:
                reader.get(*reference)
        for reference in references:
            self._touch(self.readers[-1], reference)
        self.assertFalse(self._is_evictable("image"))

        for reference in references:
            self.readers[-1].get(*reference)
        self.assertTrue(self._is_evictable("image"))

    def test_touch_protects_item_until_released(self):
        reference = self._reference("image")
        for reader in self.readers:
            reader.get(*reference)

        self.writer.touch("image")
        self.assertFalse(self._is_evictable("image"))
        self.writer.release_touches()
        self.assertTrue(self._is_evictable("image"))

    def test_touch_refcounted_per_thread(self):
        reference = self._reference("image")
        for reader in self.readers:
            reader.get(*reference)

        both_touched = threading.Barrier(3, timeout=5)
        a_released = threading.Event()
        allow_b_release = threading.Event()
        errors: list[BaseException] = []

        def worker_a() -> None:
            try:
                self.writer.touch("image")
                both_touched.wait()
                self.writer.release_touches()
                a_released.set()
            except BaseException as exc:
                errors.append(exc)

        def worker_b() -> None:
            try:
                self.writer.touch("image")
                both_touched.wait()
                assert allow_b_release.wait(timeout=5)
                self.writer.release_touches()
            except BaseException as exc:
                errors.append(exc)

        t_a = threading.Thread(target=worker_a)
        t_b = threading.Thread(target=worker_b)
        t_a.start()
        t_b.start()
        try:
            both_touched.wait()
            self.assertTrue(a_released.wait(timeout=5))
            # Worker A releasing its touches must not drop Worker B's pin.
            self.assertFalse(self._is_evictable("image"))
        finally:
            allow_b_release.set()
            t_a.join(timeout=5)
            t_b.join(timeout=5)

        self.assertEqual(errors, [])
        self.assertTrue(self._is_evictable("image"))

    def _fill_ring_with_read_items(self) -> int:
        """Store items that every reader reads, until the ring is full."""
        count = 0
        while True:
            try:
                reference = self._reference(f"filler_{count}")
            except MemoryError:
                return count
            for reader in self.readers:
                reader.get(*reference)
            count += 1

    def test_unread_item_blocks_reclaim_until_released(self):
        """An item no reader will ever fetch must not pin the ring forever."""
        unread = self._reference("aborted")
        self._fill_ring_with_read_items()

        # FIFO reclaim stops at the unread item, so nothing can be stored.
        with self.assertRaises(MemoryError):
            self._reference("next")

        for reader in self.readers:
            reader.release_unread(*unread[:3], key=unread[3])

        self.assertTrue(self._is_evictable("aborted"))
        self._reference("next")

    def test_release_unread_waits_for_every_reader(self):
        unread = self._reference("aborted")
        for reader in self.readers[:-1]:
            reader.release_unread(*unread[:3], key=unread[3])
        self.assertFalse(self._is_evictable("aborted"))

        self.readers[-1].release_unread(*unread[:3], key=unread[3])
        self.assertTrue(self._is_evictable("aborted"))

    def test_release_unread_requires_valid_signature(self):
        address, monotonic_id, signature, key = self._reference("aborted")
        flipped = [signature[0] ^ 1, *signature[1:]]
        for bad in (None, flipped):
            with self.assertRaisesRegex(ValueError, "SHM handle signature"):
                self.readers[0].release_unread(address, monotonic_id, bad, key)
        self.assertFalse(self._is_evictable("aborted"))

    def test_writer_cannot_release_unread(self):
        address, monotonic_id, signature, key = self._reference("aborted")
        with self.assertRaises(RuntimeError):
            self.writer.release_unread(address, monotonic_id, signature, key)

    def test_release_unsent_makes_never_read_item_evictable(self):
        self._reference("image")  # a hand-out that is never sent to a reader
        self.assertFalse(self._is_evictable("image"))

        self.assertTrue(self.writer.release_unsent("image"))
        self.assertTrue(self._is_evictable("image"))

    def test_release_unsent_cancels_exactly_one_hand_out(self):
        sent = self._reference("image")
        self._reference("image")  # a second hand-out that is never sent

        self.assertTrue(self.writer.release_unsent("image"))
        # The hand-out that was sent is still owed its reads.
        self.assertFalse(self._is_evictable("image"))
        for reader in self.readers:
            reader.get(*sent)
        self.assertTrue(self._is_evictable("image"))

    def test_release_unsent_ignores_unknown_keys_readers_and_extra_calls(self):
        self.assertFalse(self.writer.release_unsent("missing"))

        self._reference("image")
        # Readers do not own hand-outs.
        self.assertFalse(self.readers[0].release_unsent("image"))
        self.assertFalse(self._is_evictable("image"))

        self.assertTrue(self.writer.release_unsent("image"))
        # More releases than hand-outs cannot drive the count negative.
        self.assertFalse(self.writer.release_unsent("image"))


# Reader process function
def reader_process(process_id, storage_handle, items_to_read):
    """Reader process that connects to existing shared memory and reads data."""
    reader_storage = SingleWriterShmObjectStorage.create_from_handle(storage_handle)

    print(f"Reader {process_id} started")

    errors = []

    for key, original_value, address, monotonic_id, signature in items_to_read:
        time.sleep(random.random() / 100)
        try:
            # Read data from shared memory
            retrieved_value = reader_storage.get(address, monotonic_id, signature, key)

            # Verify data integrity
            assert retrieved_value == original_value
            print(f"Reader {process_id} retrieved {key}: {retrieved_value}")
        except Exception as e:
            errors.append((key, str(e), type(e).__name__))


def run_multiprocess_example():
    """Run a minimal working example with real shared memory."""
    print("=== Minimal Object Storage Example ===")

    try:
        # Create storage instance
        ring_buffer = SingleWriterShmRingBuffer(
            data_buffer_size=1024 * 100,
            create=True,  # 10 MB buffer
        )
        storage = SingleWriterShmObjectStorage(
            max_object_size=1024,
            n_readers=3,
            ring_buffer=ring_buffer,
            serde_class=MsgpackSerde,
            reader_lock=Lock(),
        )

        print(f"Created storage (writer: {storage.is_writer})")

        # Test basic data types
        test_data = [
            ("user_data", {"name": "Alice", "age": 30, "scores": [95, 87, 92]}),
            ("simple_string", "Hello, World!"),
            ("number", 42),
            ("list_data", [1, 2, 3, "four", 5.0]),
        ]

        stored_items = []

        # Store all data
        for key, value in test_data:
            print(f"Storing {key}: {value}")
            address, monotonic_id = storage.put(key, value)
            signature = storage.get_signature(key)
            stored_items.append((key, value, address, monotonic_id, signature))
            print(f"  -> Stored at address {address}, ID {monotonic_id}")

        print("\n--- Retrieving Data ---")
        processes = []
        handle = storage.handle()
        # initialize lock for reader processes
        handle.reader_lock = Lock()
        for i in range(storage.n_readers):
            p = multiprocessing.Process(
                target=reader_process, args=(i, handle, stored_items)
            )
            processes.append(p)
            p.start()

        for p in processes:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
                p.join()

    except Exception as e:
        print(f"Error in minimal example: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    # Run the minimal example first
    run_multiprocess_example()
    print("\n" + "=" * 50 + "\n")

    # Run the test suite
    print("Running comprehensive test suite...")
    unittest.main(verbosity=2, exit=False)
