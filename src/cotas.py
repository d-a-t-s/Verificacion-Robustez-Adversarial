"""Cotas por neurona con aritmética de intervalos.

Calcula, para cada capa, cotas [l, u] de la pre-activación válidas para TODO
x' de la caja de entrada, y clasifica cada neurona oculta como estable
inactiva (-1), estable activa (+1) o inestable (0).

Para efectos del proyecto solo se aplica aritmética de intervalos, sin progressive
bounds tightening por LP (simplificacion en comparacion al paper).
"""

import numpy as np

import config

def cotas_entrada(x, eps):
    """Cotas de la caja de entrada: x' ∈ [x-ε, x+ε] ∩ [0,1].

    La caja corresponde a un parámetro de instancia (no forma parte
    de la formulación original del paper). Devuelve (lx, ux), arreglos NumPy
    float64 con lx = clip(x-eps, 0, 1) y ux = clip(x+eps, 0, 1).
    """
    x = np.asarray(x, dtype=np.float64)
    lx = np.clip(x - eps, 0.0, 1.0)
    ux = np.clip(x + eps, 0.0, 1.0)
    return lx, ux


def propagar_cotas(Ws, bs, lx, ux):
    """
    Propaga las cotas capa por capa con aritmética de intervalos.

    Para una neurona con entradas h ∈ [h_min, h_max], con
    W+ = max(W, 0) y W- = min(W, 0) elemento a elemento:

        l = W+ · h_min + W- · h_max + b
        u = W+ · h_max + W- · h_min + b

    y tras la ReLU las cotas pasan a [max(l, 0), max(u, 0)].

    Ws y bs son las listas de extraer_pesos() (o las de juguete); la capa
    l = 1..L usa Ws[l-1], bs[l-1].
    
    La funcion devuelve un dict con:

    - pre_l[l], pre_u[l]: cotas de la pre-activación s^l (para l = 1..L; los logits son las cotas de la capa L).
    - post_l[l], post_u[l]: cotas tras ReLU (solo capas ocultas l < L).
    - estado[l]: arreglo con -1 (estable inactiva), +1 (estable activa), 0 (inestable) (solo capas ocultas).

    Clasificación con las cotas [l, u] de la pre-activación:
    inactiva estable si u ≤ TOL_ESTABLE; activa estable si l ≥ -TOL_ESTABLE;
    inestable en otro caso (TOL_ESTABLE es la tolerancia de config.py).
    """

    n_capas = len(Ws)
    cotas = {"pre_l": {}, "pre_u": {}, "post_l": {}, "post_u": {}, "estado": {}}

    # Entradas de la capa
    h_min, h_max = np.asarray(lx, dtype=np.float64), np.asarray(ux, dtype=np.float64)

    # Iteracion por capas
    for l in range(1, n_capas + 1):

        W = np.asarray(Ws[l - 1], dtype=np.float64)
        b = np.asarray(bs[l - 1], dtype=np.float64)
        W_pos = np.maximum(W, 0.0)
        W_neg = np.minimum(W, 0.0)
        pre_l = W_pos @ h_min + W_neg @ h_max + b
        pre_u = W_pos @ h_max + W_neg @ h_min + b
        cotas["pre_l"][l] = pre_l
        cotas["pre_u"][l] = pre_u

        if l < n_capas:   # capas ocultas: ReLU y clasificación
            h_min = np.maximum(pre_l, 0.0)   # entradas de la capa siguiente
            h_max = np.maximum(pre_u, 0.0)
            cotas["post_l"][l] = h_min
            cotas["post_u"][l] = h_max
            estado = np.zeros(len(pre_l), dtype=int)
            estado[pre_u <= config.TOL_ESTABLE] = -1            # estable inactiva
            estado[pre_l >= -config.TOL_ESTABLE] = +1           # estable activa
            cotas["estado"][l] = estado

    return cotas


def resumen_cotas(cotas):
    """Imprime, por capa oculta, cuántas neuronas hay de cada estado."""
    n_capas = len(cotas["pre_l"])
    for l in range(1, n_capas):
        estado = cotas["estado"][l]
        n_inactivas = int((estado == -1).sum())
        n_activas = int((estado == +1).sum())
        n_inestables = int((estado == 0).sum())
        print(f"  Capa oculta {l}: {len(estado)} neuronas -> "
              f"{n_inactivas} estables inactivas, {n_activas} estables activas, "
              f"{n_inestables} inestables")
