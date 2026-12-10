import numpy as np

from feedforward import feed_forward, relu

# Ejemplo a mano con d_model = 2 y d_ff = 2 (2 detectores)
X = np.array([[2.0, -1.0]])
W1 = np.array([[1.0, -1.0], [1.0, 1.0]])
W2 = np.array([[1.0, 2.0], [3.0, 4.0]])
CEROS = np.zeros(2)


# --- relu ---------------------------------------------------------------


def test_relu_apaga_los_negativos():
    assert np.array_equal(relu(np.array([[-1.0, 0.0, 2.0]])), [[0.0, 0.0, 2.0]])


def test_relu_no_modifica_la_entrada():
    x = np.array([-1.0, 3.0])
    relu(x)
    assert np.array_equal(x, [-1.0, 3.0])


# --- feed_forward -------------------------------------------------------


def test_a_mano_sin_sesgos():
    # h = x · W1 = [2 - 1, -2 - 1] = [1, -3]
    # ReLU(h)    = [1, 0]          ← se enciende solo el detector 0
    # · W2       = fila 0 de W2 = [1, 2]
    assert np.allclose(feed_forward(X, W1, CEROS, W2, CEROS), [[1.0, 2.0]])


def test_b2_se_suma_al_final():
    assert np.allclose(
        feed_forward(X, W1, CEROS, W2, np.array([0.5, 0.5])), [[1.5, 2.5]]
    )


def test_b1_puede_encender_un_detector():
    # h + b1 = [1, -3] + [0, 4] = [1, 1] → los dos encendidos → [1, 1] · W2 = [4, 6]
    assert np.allclose(
        feed_forward(X, W1, np.array([0.0, 4.0]), W2, CEROS), [[4.0, 6.0]]
    )


def test_sin_relu_seria_una_sola_matriz():
    # Si la ReLU no hiciera nada, daría x · (W1 · W2). Con este x no da lo mismo.
    assert not np.allclose(feed_forward(X, W1, CEROS, W2, CEROS), X @ (W1 @ W2))


def test_shape_expande_y_vuelve():
    # d_model = 4, d_ff = 16
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 4))
    W1, W2 = rng.standard_normal((4, 16)), rng.standard_normal((16, 4))
    y = feed_forward(x, W1, np.zeros(16), W2, np.zeros(4))
    assert y.shape == (3, 4)


def test_cada_token_por_separado():
    # A diferencia de la atención, la FFN no mezcla tokens:
    # la fila i de la salida depende solo de la fila i de la entrada.
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 4))
    W1, b1 = rng.standard_normal((4, 16)), rng.standard_normal(16)
    W2, b2 = rng.standard_normal((16, 4)), rng.standard_normal(4)
    todo = feed_forward(x, W1, b1, W2, b2)
    for i in range(3):
        assert np.allclose(todo[i], feed_forward(x[i : i + 1], W1, b1, W2, b2)[0])
