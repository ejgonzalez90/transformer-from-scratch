"""Feed-forward (FFN): una red neuronal de dos capas, aplicada a cada token por separado.

    FFN(x) = ReLU(x · W1 + b1) · W2 + b2

    x  (n × d_model)
    W1 (d_model × d_ff),  b1 (d_ff,)     d_ff = 4 · d_model  (paper: 512 → 2048)
    W2 (d_ff × d_model),  b2 (d_model,)

Cada columna de W1 es una neurona ("detector"). La ReLU apaga las que dan negativo.
Sin la ReLU, W1 · W2 sería una sola matriz (d_model × d_model) y la capa oculta no aportaría nada.
"""

import numpy as np


def relu(x: np.ndarray) -> np.ndarray:
    """max(0, x) elemento a elemento: los negativos pasan a 0, el resto queda igual.

    relu([[-1, 0, 2]]) == [[0, 0, 2]]
    """
    return np.maximum(0, x)


def feed_forward(
    x: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> np.ndarray:
    """(n × d_model) → (n × d_model): ReLU(x · W1 + b1) · W2 + b2."""
    return relu(x @ W1 + b1) @ W2 + b2
