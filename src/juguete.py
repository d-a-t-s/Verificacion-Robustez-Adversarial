"""Red de prueba 2-2-2 hecha a mano (arreglos NumPy, no entrenada).

Se usa en las pruebas de las etapas 3 a 7: sus cotas y su adversarial óptimo
se conocen a mano (infactible con ε = 0.05; óptimo t* = 0.1 con ε = 0.2,
con x' = (0.2, 0.2) donde los dos logits empatan).

Red artificial mínima para probar el código.
"""

import numpy as np

# Capa 1 (oculta, 2 neuronas ReLU): s1 = W1 @ x + b1
W1 = np.array([[1.0, -1.0],
               [1.0,  1.0]], dtype=np.float64)
b1 = np.array([0.0, -0.5], dtype=np.float64)

# Capa 2 (final, lineal): z = W2 @ y1 + b2
W2 = np.array([[ 1.0, -1.0],
               [-1.0,  1.0]], dtype=np.float64)
b2 = np.array([0.0, 0.0], dtype=np.float64)

# Con el mismo formato que extraer_pesos, para propagar_cotas y construir_milp.
Ws = [W1, W2]
bs = [b1, b2]

X_PRUEBA = np.array([0.3, 0.1], dtype=np.float64)   # imagen de prueba x = (0.3, 0.1)
LAMBDA = 0                                          # clase verdadera de X_PRUEBA


def forward_juguete(x):
    """
    Logits float64 de la red de juguete para x (forma (2,) o (n, 2)).

    s1 = W1 x + b1, y1 = max(s1, 0), z = W2 y1 + b2.
    """

    x = np.asarray(x, dtype=np.float64)
    unidimensional = x.ndim == 1
    h = np.atleast_2d(x)

    s1 = h @ W1.T + b1
    y1 = np.maximum(s1, 0.0)
    z = y1 @ W2.T + b2
    
    return z[0] if unidimensional else z
