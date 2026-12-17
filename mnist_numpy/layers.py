"""Вычисления нейрона и слоёв сети."""

import numpy as np


def relu(z):
    """Применяет ReLU к скаляру или поэлементно к массиву."""
    return np.maximum(0, z)


class Neuron:
    def __init__(self, weights, bias):
        self.weights = np.asarray(weights)
        self.bias = bias

    def forward(self, x):
        """Принимает вектор формы (D,) и возвращает скаляр."""
        z = np.dot(x, self.weights) + self.bias
        return relu(z)
