"""Полносвязная сеть с одним скрытым слоем."""

from .layers import Dense, ReLU


class MLP:
    def __init__(self, n_inputs, hidden_size, n_classes, rng):
        self.hidden = Dense(n_inputs, hidden_size, rng)
        self.activation = ReLU()
        self.output = Dense(hidden_size, n_classes, rng)

    def forward(self, x):
        """Принимает батч объектов и возвращает логиты классов."""
        hidden = self.hidden.forward(x)
        activated = self.activation.forward(hidden)
        return self.output.forward(activated)

    def backward(self, d_logits):
        """Вычисляет градиенты обоих слоёв и возвращает градиент по входу."""
        d_activated = self.output.backward(d_logits)
        d_hidden = self.activation.backward(d_activated)
        return self.hidden.backward(d_hidden)

    def step(self, learning_rate):
        """Обновляет параметры обоих слоёв по вычисленным градиентам."""
        for layer in (self.hidden, self.output):
            layer.weights -= learning_rate * layer.d_weights
            layer.bias -= learning_rate * layer.d_bias
