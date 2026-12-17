"""Обучение сети на мини-батчах."""

from .loss import softmax_cross_entropy


def train_epoch(model, x, labels, batch_size, learning_rate, rng):
    """Перемешивает объекты, обучает модель одну эпоху и усредняет потери."""
    indices = rng.permutation(len(x))
    total_loss = 0.0

    for start in range(0, len(x), batch_size):
        batch_indices = indices[start:start + batch_size]
        logits = model.forward(x[batch_indices])
        loss, d_logits = softmax_cross_entropy(logits, labels[batch_indices])
        model.backward(d_logits)
        model.step(learning_rate)
        total_loss += float(loss) * len(batch_indices)

    return total_loss / len(x)
