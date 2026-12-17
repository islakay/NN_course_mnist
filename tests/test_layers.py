import unittest

import numpy as np

from mnist_numpy.layers import Dense, Neuron, ReLU


class TestLayers(unittest.TestCase):
    def setUp(self):
        self.dense = Dense(2, 2, np.random.default_rng(42))
        self.dense.weights = np.array([[1.0, -1.0], [2.0, 1.0]])
        self.dense.bias = np.array([0.0, -1.0])
        self.relu = ReLU()
        self.x = np.array([[2.0, 1.0], [0.0, 2.0]])

    def test_batch_matches_individual_neurons(self):
        first = Neuron(self.dense.weights[:, 0], self.dense.bias[0])
        second = Neuron(self.dense.weights[:, 1], self.dense.bias[1])
        individual_outputs = [
            [first.forward(row), second.forward(row)] for row in self.x
        ]

        z = self.dense.forward(self.x)
        a = self.relu.forward(z)

        np.testing.assert_array_equal(z, [[4.0, -2.0], [4.0, 1.0]])
        np.testing.assert_array_equal(a, individual_outputs)

    def test_backward_through_both_layers(self):
        self.relu.forward(self.dense.forward(self.x))

        d_a = np.array([[1.0, 1.0], [2.0, 3.0]])
        d_z = self.relu.backward(d_a)
        d_x = self.dense.backward(d_z)

        np.testing.assert_array_equal(d_z, [[1.0, 0.0], [2.0, 3.0]])
        np.testing.assert_array_equal(self.dense.d_weights, [[2.0, 0.0], [5.0, 6.0]])
        np.testing.assert_array_equal(self.dense.d_bias, [3.0, 3.0])
        np.testing.assert_array_equal(d_x, [[1.0, 2.0], [-1.0, 7.0]])

    def test_relu_uses_zero_derivative_at_zero(self):
        self.relu.forward(np.array([[-1.0, 0.0, 1.0]]))
        d_z = self.relu.backward(np.array([[2.0, 3.0, 4.0]]))
        np.testing.assert_array_equal(d_z, [[0.0, 0.0, 4.0]])
