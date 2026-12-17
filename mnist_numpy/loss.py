"""Кросс-энтропия для многоклассовой классификации."""

import numpy as np


def softmax_cross_entropy(logits, labels):
    """Возвращает среднюю потерю и её градиент по логитам.

    Логиты имеют форму (B, C), а целые метки классов — (B,).
    """
    batch_size = logits.shape[0]
    rows = np.arange(batch_size)

    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_shifted = np.exp(shifted)
    sum_exp = exp_shifted.sum(axis=1, keepdims=True)
    log_probs = shifted - np.log(sum_exp)
    loss = -log_probs[rows, labels].mean()

    d_logits = exp_shifted / sum_exp
    d_logits[rows, labels] -= 1
    d_logits /= batch_size
    return loss, d_logits
