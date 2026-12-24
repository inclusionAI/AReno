"""CPU tests for the experimental asynchronous training-batch queue."""

from __future__ import annotations

import threading
import unittest

from areno.api.models import TrainSequence
from areno.experimental.async_policy import AsyncTrainBatch, AsyncTrainBatchQueue, QueueClosed


def _batch(batch_id: int, *, version: int = 0) -> AsyncTrainBatch:
    return AsyncTrainBatch(
        batch_id=batch_id,
        epoch=0,
        train_sequences=[TrainSequence(tokens=[batch_id])],
        rollout_policy_version=version,
    )


class AsyncTrainBatchQueueTest(unittest.TestCase):
    def test_fifo_and_normal_close_drains_existing_batches(self):
        queue = AsyncTrainBatchQueue(capacity=2, timeout_s=0.1)
        queue.put(_batch(1, version=3))
        queue.put(_batch(2, version=3))

        queue.close()

        self.assertEqual(queue.get().batch_id, 1)
        self.assertEqual(queue.get().batch_id, 2)
        with self.assertRaises(QueueClosed):
            queue.get()

    def test_full_queue_blocks_until_consumer_frees_capacity(self):
        queue = AsyncTrainBatchQueue(capacity=1, timeout_s=1.0)
        queue.put(_batch(1))
        started = threading.Event()
        finished = threading.Event()

        def produce() -> None:
            started.set()
            queue.put(_batch(2))
            finished.set()

        producer = threading.Thread(target=produce)
        producer.start()
        self.assertTrue(started.wait(1.0))
        self.assertFalse(finished.wait(0.05))
        self.assertEqual(queue.get().batch_id, 1)
        self.assertTrue(finished.wait(1.0))
        producer.join()
        self.assertEqual(queue.get().batch_id, 2)
        self.assertGreater(queue.stats()["put_wait_s"], 0.0)

    def test_empty_and_full_operations_time_out(self):
        queue = AsyncTrainBatchQueue(capacity=1, timeout_s=0.01)
        with self.assertRaises(TimeoutError, msg="empty get must be interruptible"):
            queue.get()
        queue.put(_batch(1))
        with self.assertRaises(TimeoutError, msg="full put must be interruptible"):
            queue.put(_batch(2))

    def test_discarding_close_reports_unconsumed_batches(self):
        queue = AsyncTrainBatchQueue(capacity=2, timeout_s=0.1)
        queue.put(_batch(1))
        queue.put(_batch(2))

        queue.close(discard=True)

        self.assertEqual(queue.stats()["discarded"], 2)
        self.assertEqual(queue.stats()["depth"], 0)
        with self.assertRaises(QueueClosed):
            queue.get()

    def test_close_wakes_a_blocked_producer(self):
        queue = AsyncTrainBatchQueue(capacity=1, timeout_s=1.0)
        queue.put(_batch(1))
        started = threading.Event()
        errors: list[BaseException] = []

        def produce() -> None:
            started.set()
            try:
                queue.put(_batch(2))
            except BaseException as error:
                errors.append(error)

        producer = threading.Thread(target=produce)
        producer.start()
        self.assertTrue(started.wait(1.0))
        queue.close(discard=True)
        producer.join(1.0)

        self.assertFalse(producer.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], QueueClosed)
        self.assertEqual(queue.stats()["discarded"], 2)

    def test_failure_wakes_consumer_and_preserves_first_error(self):
        queue = AsyncTrainBatchQueue(capacity=1, timeout_s=1.0)
        started = threading.Event()
        errors: list[BaseException] = []

        def consume() -> None:
            started.set()
            try:
                queue.get()
            except BaseException as error:
                errors.append(error)

        consumer = threading.Thread(target=consume)
        consumer.start()
        self.assertTrue(started.wait(1.0))
        first_error = RuntimeError("rollout failed")
        queue.fail(first_error)
        queue.fail(RuntimeError("secondary failure"))
        consumer.join(1.0)

        self.assertFalse(consumer.is_alive())
        self.assertEqual(errors, [first_error])
        with self.assertRaises(RuntimeError) as raised:
            queue.get()
        self.assertIs(raised.exception, first_error)

    def test_constructor_rejects_unbounded_configuration(self):
        with self.assertRaises(ValueError):
            AsyncTrainBatchQueue(capacity=0, timeout_s=1.0)
        with self.assertRaises(ValueError):
            AsyncTrainBatchQueue(capacity=1, timeout_s=0.0)


if __name__ == "__main__":
    unittest.main()
