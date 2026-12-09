"""Positional encoding sinusoidal (sección 8 del paper / notas).

La atención no ve el orden: si permutás los tokens, la salida sale con la
misma permutación. Para que la posición importe, a cada embedding se le suma
un vector que depende de su posición:

    x'_pos = x_pos + PE[pos]

    PE[pos, 2k]   = sin(pos / 10000^(2k/d_model))
    PE[pos, 2k+1] = cos(pos / 10000^(2k/d_model))

pos = fila (qué token), k = par de columnas. La frecuencia depende solo de k:
las primeras columnas giran rápido (segundos) y las últimas, lento (horas).
"""

import numpy as np


def codificacion_posicional(n: int, d_model: int) -> np.ndarray:
    """Matriz PE (n × d_model): la fila pos es el vector de la posición pos.

    codificacion_posicional(2, 4) ==
        [[sin(0), cos(0), sin(0/100), cos(0/100)],     ← pos 0
         [sin(1), cos(1), sin(1/100), cos(1/100)]]     ← pos 1

    Si d_model es impar, lanzá ValueError (cada sin necesita su cos).
    """
    if d_model % 2 != 0:
        raise ValueError("d_model es impar (cada sin necesita su cos)")

    PE = np.empty((n, d_model))

    # Broadcasting: (n, 1) / (d_model/2,) → (n, d_model/2), todos los ángulos de una.
    pos = np.arange(0, n).reshape((n, 1))
    angulos = pos / np.power(10000, np.arange(0, d_model, 2) / d_model)

    PE[:, ::2] = np.sin(angulos)     # columnas pares: 0, 2, 4, …
    PE[:, 1::2] = np.cos(angulos)    # columnas impares: 1, 3, 5, …

    # Versión con for (equivalente, para comparar). Con (2048, 512) tarda ~5 s;
    # la vectorizada de arriba, ~28 ms (~180× más rápida):
    #
    #     for pos in range(n):
    #         for k in range(d_model // 2):
    #             angulo = pos / np.power(10000, 2 * k / d_model)
    #             PE[pos, 2 * k] = np.sin(angulo)
    #             PE[pos, 2 * k + 1] = np.cos(angulo)

    return PE


def sumar_posiciones(X: np.ndarray) -> np.ndarray:
    """X (n × d_model) → X + PE (n × d_model): el embedding con la posición sumada."""
    return X + codificacion_posicional(*X.shape)
