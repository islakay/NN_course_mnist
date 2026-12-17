import unittest
from unittest.mock import Mock

import numpy as np

from mnist_numpy.loss import softmax_cross_entropy
from mnist_numpy.model import MLP
from mnist_numpy.training import train_epoch


class TestTraining(unittest.TestCase):
    def test_epoch_uses_same_indices_for_inputs_and_labels(self):
        x = np.arange(7, dtype=float).reshape(-1, 1)
        labels = np.arange(len(x)) % 2
        model = Mock()
        model.forward.side_effect = lambda batch: np.column_stack(
            (batch[:, 0], np.zeros(len(batch)))
        )

        loss = train_epoch(model, x, labels, 3, 0.1, np.random.default_rng(17))

        logits = np.column_stack((x[:, 0], np.zeros(len(x))))
        expected_loss, _ = softmax_cross_entropy(logits, labels)
        self.assertAlmostEqual(loss, expected_loss)
        self.assertEqual(
            [call[0] for call in model.method_calls], ["forward", "backward", "step"] * 3
        )

        batches = [call.args[0][:, 0].astype(int) for call in model.forward.call_args_list]
        self.assertEqual([len(batch) for batch in batches], [3, 3, 1])
        visited = np.concatenate(batches)
        np.testing.assert_array_equal(np.sort(visited), np.arange(len(x)))
        self.assertFalse(np.array_equal(visited, np.arange(len(x))))
        for indices, call in zip(batches, model.backward.call_args_list):
            _, expected_gradient = softmax_cross_entropy(logits[indices], labels[indices])
            np.testing.assert_allclose(call.args[0], expected_gradient)

    def test_network_learns_small_dataset(self):
        rng = np.random.default_rng(42)
        labels = np.repeat(np.arange(3), 8)
        centers = np.array([[-1.5, -1.0], [1.5, -1.0], [0.0, 1.5]])
        x = centers[labels] + rng.normal(0, 0.15, size=(len(labels), 2))
        model = MLP(2, 8, 3, rng)
        initial_loss, _ = softmax_cross_entropy(model.forward(x), labels)

        for _ in range(40):
            train_epoch(model, x, labels, 7, 0.1, rng)

        logits = model.forward(x)
        final_loss, _ = softmax_cross_entropy(logits, labels)
        self.assertLess(final_loss, 0.3 * initial_loss)
        self.assertGreaterEqual(np.mean(logits.argmax(axis=1) == labels), 0.95)
