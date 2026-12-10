import numpy as np

from normalizacion import layer_norm, subcapa_residual

UNOS = np.ones(3)
CEROS = np.zeros(3)
ESPERADO = [[-1.224744, 0.0, 1.224744]]  # (x − 2) / 0.8165


# --- layer_norm ---------------------------------------------------------


def test_a_mano():
    assert np.allclose(layer_norm(np.array([[1.0, 2.0, 3.0]]), UNOS, CEROS), ESPERADO)


def test_ignora_la_escala():
    # [1000, 2000, 3000] = 1000 · [1, 2, 3] → mismo resultado
    assert np.allclose(
        layer_norm(np.array([[1000.0, 2000.0, 3000.0]]), UNOS, CEROS), ESPERADO
    )


def test_ignora_sumar_una_constante():
    assert np.allclose(
        layer_norm(np.array([[11.0, 12.0, 13.0]]), UNOS, CEROS), ESPERADO
    )


def test_cada_fila_queda_con_media_0_y_desvio_1():
    # Normaliza por token (fila), no toda la matriz junta
    X = np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 0.0, -10.0, 5.0], [3.0, 6.0, 3.0, 6.0]])
    Y = layer_norm(X, np.ones(4), np.zeros(4))
    assert np.allclose(Y.mean(axis=-1), 0)
    assert np.allclose(Y.std(axis=-1), 1, atol=1e-3)


def test_gamma_escala_y_beta_corre():
    # γ multiplica y β suma, dimensión por dimensión
    gamma = np.array([2.0, 1.0, 0.0])
    beta = np.array([0.0, 5.0, 7.0])
    esperado = [[-1.224744 * 2, 0.0 + 5, 7.0]]
    assert np.allclose(layer_norm(np.array([[1.0, 2.0, 3.0]]), gamma, beta), esperado)


def test_fila_constante_no_da_nan():
    # σ = 0: sin ε sería 0/0 = nan
    Y = layer_norm(np.array([[4.0, 4.0, 4.0]]), UNOS, CEROS)
    assert not np.isnan(Y).any()
    assert np.allclose(Y, 0)


# --- subcapa_residual (pre-norm) ----------------------------------------

X = np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 8.0]])


def test_si_la_subcapa_no_aporta_nada_queda_x():
    # f = 0 → x + 0 = x: el token conserva lo que era
    assert np.allclose(subcapa_residual(X, lambda z: np.zeros_like(z), UNOS, CEROS), X)


def test_la_subcapa_recibe_x_normalizada():
    # f = identidad → x + LN(x)
    esperado = X + layer_norm(X, UNOS, CEROS)
    assert np.allclose(subcapa_residual(X, lambda z: z, UNOS, CEROS), esperado)
