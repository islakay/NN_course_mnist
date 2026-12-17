import unittest

import numpy as np

from mnist_numpy.layers import Neuron, relu


class TestNeuron(unittest.TestCase):
    def test_relu_preserves_array_shape(self):
        values = np.array([[-2.0, 0.0], [1.0, 4.0]])
        expected = np.array([[0.0, 0.0], [1.0, 4.0]])
        np.testing.assert_array_equal(relu(values), expected)

    def test_neuron_with_one_input(self):
        neuron = Neuron([1.2], bias=-0.5)
        self.assertAlmostEqual(neuron.forward([-1.0]), 0.0)
        self.assertAlmostEqual(neuron.forward([1.0]), 0.7)

    def test_manual_example(self):
        neuron = Neuron([0.5, 1, -0.5], bias=2)
        positive = neuron.forward(np.array([2, -1, 3]))
        negative = neuron.forward(np.array([0, -1, 3]))
        self.assertEqual(np.shape(positive), ())
        self.assertEqual(np.shape(negative), ())
        self.assertAlmostEqual(positive, 0.5)
        self.assertAlmostEqual(negative, 0.0)
