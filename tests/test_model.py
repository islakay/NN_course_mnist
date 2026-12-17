import unittest

import numpy as np

from mnist_numpy.model import MLP


class TestModel(unittest.TestCase):
    def setUp(self):
        self.model = MLP(2, 2, 2, np.random.default_rng(42))
        self.model.hidden.weights = np.eye(2)
        self.model.output.weights = np.array([[1.0, -1.0], [2.0, 1.0]])
        self.model.output.bias = np.array([0.0, -1.0])
        self.x = np.array([[-1.0, 2.0], [3.0, 0.0]])

    def test_forward_returns_logits(self):
        logits = self.model.forward(self.x)
        np.testing.assert_array_equal(logits, [[4.0, 1.0], [3.0, -4.0]])

    def test_backward_and_update_for_both_layers(self):
        self.model.forward(self.x)
        d_x = self.model.backward(np.array([[1.0, -1.0], [2.0, 1.0]]))
        hidden = self.model.hidden
        output = self.model.output

        np.testing.assert_array_equal(d_x, [[0.0, 1.0], [1.0, 0.0]])
        np.testing.assert_array_equal(hidden.d_weights, [[3.0, -1.0], [0.0, 2.0]])
        np.testing.assert_array_equal(hidden.d_bias, [1.0, 1.0])
        np.testing.assert_array_equal(output.d_weights, [[6.0, 3.0], [2.0, -2.0]])
        np.testing.assert_array_equal(output.d_bias, [3.0, 0.0])

        self.model.step(0.1)
        np.testing.assert_allclose(hidden.weights, [[0.7, 0.1], [0.0, 0.8]])
        np.testing.assert_allclose(hidden.bias, [-0.1, -0.1])
        np.testing.assert_allclose(output.weights, [[0.4, -1.3], [1.8, 1.2]])
        np.testing.assert_allclose(output.bias, [-0.3, -1.0])
