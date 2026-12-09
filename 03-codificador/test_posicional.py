import numpy as np
import pytest

from multihead import multihead
from posicional import codificacion_posicional, sumar_posiciones


# --- La matriz PE -------------------------------------------------------

def test_shape_n_por_d_model():
    assert codificacion_posicional(3, 4).shape == (3, 4)
    assert codificacion_posicional(10, 512).shape == (10, 512)


def test_posicion_0_es_sin0_cos0():
    # sin(0) = 0 y cos(0) = 1 en todos los pares, sea cual sea la frecuencia
    assert np.allclose(codificacion_posicional(1, 6), [[0, 1, 0, 1, 0, 1]])


def test_tabla_d_model_4_a_mano():
    # k = 0 → frecuencia 1;  k = 1 → frecuencia 1/10000^(2/4) = 1/100
    esperado = np.array([
        [np.sin(0), np.cos(0), np.sin(0 / 100), np.cos(0 / 100)],   # pos 0
        [np.sin(1), np.cos(1), np.sin(1 / 100), np.cos(1 / 100)],   # pos 1
        [np.sin(2), np.cos(2), np.sin(2 / 100), np.cos(2 / 100)],   # pos 2
    ])
    assert np.allclose(codificacion_posicional(3, 4), esperado)


def test_valores_acotados_aunque_haya_muchas_posiciones():
    PE = codificacion_posicional(2000, 64)
    assert PE.min() >= -1 and PE.max() <= 1


def test_todas_las_posiciones_son_distintas():
    # Por el "reloj" de varias agujas, ninguna fila se repite
    PE = codificacion_posicional(500, 16)
    assert len(np.unique(PE.round(6), axis=0)) == 500


def test_d_model_impar():
    with pytest.raises(ValueError):
        codificacion_posicional(3, 5)


# --- Sumarla al embedding -----------------------------------------------

def test_sumar_posiciones():
    X = np.ones((3, 4))
    assert np.allclose(sumar_posiciones(X), X + codificacion_posicional(3, 4))


def test_con_posiciones_el_orden_importa():
    # Sin PE: permutar la entrada solo permuta la salida (bolsa de palabras).
    # Con PE: el mismo token en otra posición da otro z.
    rng = np.random.default_rng(0)
    X = rng.random((3, 4))
    WQ, WK, WV, WO = (rng.random((4, 4)) for _ in range(4))
    orden = [2, 0, 1]

    sin_pe = multihead(X, WQ, WK, WV, WO, 2)
    sin_pe_perm = multihead(X[orden], WQ, WK, WV, WO, 2)
    assert np.allclose(sin_pe_perm, sin_pe[orden])

    con_pe = multihead(sumar_posiciones(X), WQ, WK, WV, WO, 2)
    con_pe_perm = multihead(sumar_posiciones(X[orden]), WQ, WK, WV, WO, 2)
    assert not np.allclose(con_pe_perm, con_pe[orden])
