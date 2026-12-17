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


class Dense:
    def __init__(self, n_inputs, n_outputs, rng):
        scale = np.sqrt(2 / n_inputs)
        self.weights = rng.normal(0, scale, size=(n_inputs, n_outputs)).astype(np.float32)
        self.bias = np.zeros(n_outputs, dtype=np.float32)

    def forward(self, x):
        """Принимает батч (B, D) и возвращает взвешенные суммы (B, H)."""
        self.x = np.asarray(x)
        return self.x @ self.weights + self.bias

    def backward(self, d_z):
        """Сохраняет градиенты параметров и возвращает градиент по входу."""
        self.d_weights = self.x.T @ d_z
        self.d_bias = d_z.sum(axis=0)
        return d_z @ self.weights.T


class ReLU:
    def forward(self, z):
        """Запоминает положительные элементы и применяет ReLU."""
        self.positive = z > 0
        return relu(z)

    def backward(self, d_a):
        """Пропускает градиент только там, где z было положительным."""
        return d_a * self.positive
