import unittest

import numpy as np

from mnist_numpy.loss import softmax_cross_entropy


class TestLoss(unittest.TestCase):
    def test_equal_logits(self):
        logits = np.zeros((2, 3))
        labels = np.array([0, 2])

        loss, d_logits = softmax_cross_entropy(logits, labels)

        self.assertAlmostEqual(loss, np.log(3))
        expected = [[-1 / 3, 1 / 6, 1 / 6], [1 / 6, 1 / 6, -1 / 3]]
        np.testing.assert_allclose(d_logits, expected)
        np.testing.assert_array_equal(logits, np.zeros((2, 3)))

    def test_large_logits(self):
        logits = np.array([[1000.0, -1000.0]])
        labels = np.array([1])

        with np.errstate(over="raise", divide="raise", invalid="raise"):
            loss, d_logits = softmax_cross_entropy(logits, labels)

        self.assertAlmostEqual(loss, 2000.0)
        np.testing.assert_allclose(d_logits, [[1.0, -1.0]])

    def test_gradient_against_central_difference(self):
        logits = np.array([[0.5, -0.5], [0.2, 1.0]])
        labels = np.array([0, 1])
        direction = np.array([[1.0, 0.0], [-1.0, 0.5]])
        step = 1e-5

        _, d_logits = softmax_cross_entropy(logits, labels)
        loss_plus, _ = softmax_cross_entropy(logits + step * direction, labels)
        loss_minus, _ = softmax_cross_entropy(logits - step * direction, labels)

        numerical = (loss_plus - loss_minus) / (2 * step)
        self.assertAlmostEqual(np.sum(d_logits * direction), numerical, places=7)
