from dataclasses import replace

import numpy as np

from bloque import ParametrosBloque, bloque_codificador
from mascara import mascara_causal


def parametros_random(d_model: int, d_ff: int, seed: int = 0) -> ParametrosBloque:
    rng = np.random.default_rng(seed)
    m = lambda *shape: rng.standard_normal(shape) * 0.5   # noqa: E731
    return ParametrosBloque(
        WQ=m(d_model, d_model), WK=m(d_model, d_model),
        WV=m(d_model, d_model), WO=m(d_model, d_model),
        gamma1=np.ones(d_model), beta1=np.zeros(d_model),
        W1=m(d_model, d_ff), b1=m(d_ff), W2=m(d_ff, d_model), b2=m(d_model),
        gamma2=np.ones(d_model), beta2=np.zeros(d_model),
    )


P = parametros_random(d_model=4, d_ff=16)
X = np.random.default_rng(42).standard_normal((3, 4))


def test_shape_entra_y_sale_igual():
    assert bloque_codificador(X, P, h=2).shape == (3, 4)


def test_se_puede_apilar():
    # Como entra y sale (n × d_model), la salida de un bloque es la entrada del siguiente
    P2 = parametros_random(4, 16, seed=1)
    y = bloque_codificador(bloque_codificador(X, P, h=2), P2, h=2)
    assert y.shape == (3, 4)


def test_si_las_subcapas_no_aportan_queda_x():
    # WO = 0 → multihead da 0;  W2 = 0 y b2 = 0 → FFN da 0.  Solo quedan los residuales.
    p = replace(P, WO=np.zeros((4, 4)), W2=np.zeros((16, 4)), b2=np.zeros(4))
    assert np.allclose(bloque_codificador(X, p, h=2), X)


def test_solo_la_ffn_aporta():
    # Sin atención (WO = 0), el bloque es x + FFN(LN2(x)), token por token
    p = replace(P, WO=np.zeros((4, 4)))
    y = bloque_codificador(X, p, h=2)
    otra_fila = X.copy()
    otra_fila[2] = [9.0, 9.0, 9.0, 9.0]
    # Cambiar el token 2 no afecta al token 0: la FFN no mezcla tokens
    assert np.allclose(bloque_codificador(otra_fila, p, h=2)[0], y[0])


def test_con_atencion_los_tokens_se_mezclan():
    y = bloque_codificador(X, P, h=2)
    otra_fila = X.copy()
    otra_fila[2] = [9.0, 9.0, 9.0, 9.0]
    assert not np.allclose(bloque_codificador(otra_fila, P, h=2)[0], y[0])


def test_con_mascara_el_futuro_no_afecta():
    # Con máscara causal, el token 0 no ve al token 2: cambiarlo no altera la fila 0
    M = mascara_causal(3)
    y = bloque_codificador(X, P, h=2, mascara=M)
    otra_fila = X.copy()
    otra_fila[2] = [9.0, 9.0, 9.0, 9.0]
    assert np.allclose(bloque_codificador(otra_fila, P, h=2, mascara=M)[0], y[0])


def test_sin_posiciones_sigue_siendo_equivariante():
    # El bloque entero (sin PE) sigue sin ver el orden
    orden = [2, 0, 1]
    assert np.allclose(bloque_codificador(X[orden], P, h=2), bloque_codificador(X, P, h=2)[orden])
