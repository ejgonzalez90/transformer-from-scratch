"""Layer norm y conexión residual (pre-norm).

Layer norm, por fila (cada token por separado, axis=-1):

    LN(x) = γ · (x − μ) / √(σ² + ε)  +  β

    μ  = media de la fila
    σ² = varianza de la fila (promedio de (x − μ)²)
    ε  = número chico para no dividir por 0
    γ, β = vectores aprendidos (d_model,), uno por dimensión

Conexión residual con pre-norm (la que usan GPT y Llama):

    x + f(LN(x))

El token conserva lo que era (x) y le suma lo que aporta la subcapa f
(multihead o feed-forward), calculada sobre una versión normalizada.
"""

from collections.abc import Callable

import numpy as np


def layer_norm(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    """(n × d_model) → (n × d_model): cada fila con media β y desvío γ.

    layer_norm([[1, 2, 3]], γ=[1, 1, 1], β=[0, 0, 0]) ≈ [[-1.22, 0, 1.22]]
    """
    # LN(x) = γ · (x − μ) / √(σ² + ε) + β
    #
    #   μ  = media de la fila           (no la mediana: [1, 2, 30] → media 11, mediana 2)
    #   σ² = varianza = media de (x − μ)²
    #
    # keepdims=True deja (n, 1) en vez de (n,), así el broadcasting resta y divide
    # cada fila por su propio μ y σ. Sirve igual con 1D (un token) o 3D (un batch).
    #
    # [1, 2, 3]:  μ = 2,  σ² = (1 + 0 + 1)/3 = 0.667,  σ = 0.8165
    #             (x − μ)/σ = [-1.22, 0, 1.22]   ← media 0, desvío 1
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)

    return gamma * (x - mu) / np.sqrt(var + eps) + beta


def subcapa_residual(
    x: np.ndarray,
    f: Callable[[np.ndarray], np.ndarray],
    gamma: np.ndarray,
    beta: np.ndarray,
) -> np.ndarray:
    """Pre-norm: x + f(LN(x)). f recibe y devuelve (n × d_model)."""
    return x + f(layer_norm(x, gamma, beta))
