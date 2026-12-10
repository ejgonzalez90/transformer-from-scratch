"""Un bloque del codificador (pre-norm), armado con las piezas del módulo 3.

    x → [LN → multihead → +x] → [LN → FFN → +x] → salida

    x = x + multihead(LN1(x))
    x = x + FFN(LN2(x))

Entra (n × d_model) y sale (n × d_model): por eso los bloques se pueden apilar.
"""

from dataclasses import dataclass

import numpy as np

from feedforward import feed_forward
from multihead import multihead
from normalizacion import subcapa_residual


@dataclass
class ParametrosBloque:
    """Los pesos de UN bloque. Cada bloque del modelo tiene los suyos.

    Es como un `record` de C#: el decorador genera __init__, __repr__ y __eq__.
    Se usa así: p.WQ, p.gamma1, etc.
    """

    # Atención: (d_model × d_model)
    WQ: np.ndarray
    WK: np.ndarray
    WV: np.ndarray
    WO: np.ndarray
    # Layer norm antes de la atención: (d_model,)
    gamma1: np.ndarray
    beta1: np.ndarray
    # Feed-forward: W1 (d_model × d_ff), b1 (d_ff,), W2 (d_ff × d_model), b2 (d_model,)
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    # Layer norm antes de la FFN: (d_model,)
    gamma2: np.ndarray
    beta2: np.ndarray


def bloque_codificador(
    x: np.ndarray,
    p: ParametrosBloque,
    h: int,
    mascara: np.ndarray | None = None,
) -> np.ndarray:
    """(n × d_model) → (n × d_model): las dos subcapas residuales, en orden.

    Usá subcapa_residual dos veces. Para pasarle multihead y feed_forward como
    `f` de un solo argumento, capturá el resto con una lambda (closure).
    """
    x = subcapa_residual(
        x,
        lambda z: multihead(z, p.WQ, p.WK, p.WV, p.WO, h, mascara),
        p.gamma1,
        p.beta1,
    )

    return subcapa_residual(
        x,
        lambda z: feed_forward(z, p.W1, p.b1, p.W2, p.b2),
        p.gamma2,
        p.beta2,
    )
