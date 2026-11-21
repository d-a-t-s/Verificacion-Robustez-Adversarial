"""Constructor del MILP de verificación de robustez y exportación a .lp.

Construye con gurobipy el MILP de la formulación (norma infinito, capas
lineales, ReLU de Tjeng et al. 2019 con cotas por neurona y cambio de clase)
y lo exporta a .lp para que CPLEX lea el mismo modelo.

El MILP se construye una vez con gurobipy, se exporta
a .lp y CPLEX lee ese mismo archivo: un único modelo para ambos solvers.
Este módulo no fija ningún parámetro de Gurobi (los fija la etapa 5 al
resolver). Nombres de variable simples (xp_<i>, t, s<l>_<j>, y<l>_<j>,
a<l>_<j>, z_<i>, c_<k>) para que CPLEX lea el .lp sin problemas.
"""

import time
from pathlib import Path

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from src.cotas import cotas_entrada


def construir_milp(Ws, bs, x, lam, eps, cotas, nombre="modelo"):
    """Construye el MILP del problema adversarial y devuelve (modelo, info).

    Formulación:
    - variables: x' en la caja, t ∈ [0, ε], s^l y y^l por neurona oculta,
    a^l binaria solo para neuronas inestables, z logits, c_k binaria
    solo para k ≠ λ;
    - objetivo: min t;
    - norma infinito: -t ≤ x'_i - x_i ≤ t;
    - capas lineales: s^l = W^l y^{l-1} + b^l (con y^0 = x') y
    z = W^L y^{L-1} + b^L;
    - ReLU según la clasificación con las cotas: estable inactiva fija
    y = 0 (cota superior 0, sin binaria); estable activa y = s (sin
    binaria); inestable con las 4 restricciones y la binaria a;
    - cambio de clase (el empate cuenta como adversarial):
    Σ_{k≠λ} c_k = 1 y z_k - z_λ ≥ (ℓ^L_k - u^L_λ)(1 - c_k).

    cotas: dict devuelto por cotas.propagar_cotas (claves pre_l, pre_u,
    post_l, post_u y estado por capa). La caja de x' se recalcula aquí con
    cotas_entrada(x, eps) para que coincida siempre con las cotas usadas.

    info: dict con n_variables, n_binarias, n_restricciones,
    n_inestables_por_capa, n_inestables_total y tiempo_construccion.
    """
    inicio = time.perf_counter()

    Ws = [np.asarray(W, dtype=np.float64) for W in Ws] # Pesos por capa
    bs = [np.asarray(b, dtype=np.float64) for b in bs] # Sesgo por capa
    x = np.asarray(x, dtype=np.float64)                # Entrada
    L = len(Ws)                                        # Numero de capas lineales; la capa L da los logits
    n_entrada = Ws[0].shape[1]                         # Numero de lementos de entrada
    n_salida = bs[L - 1].shape[0]                      # Numero de elementos de salida

    # Caja de x': [x-ε, x+ε] ∩ [0,1].
    lx, ux = cotas_entrada(x, eps)

    # ------- Declaracion del modelo -------
    modelo = gp.Model(nombre)

    # ------- Variables -------

    # Variables correspondientes a los elementos de entrada de la red
    
    xp = [modelo.addVar(lb=float(lx[i]), ub=float(ux[i]), name=f"xp_{i}") for i in range(n_entrada)]
    # Resultado de la norma infinito, es decir, la perturbacion
    t = modelo.addVar(lb=0.0, ub=float(eps), name="t")

    # preactivacion, activacion, binario de variable inestable 
    s, y, a = {}, {}, {}

    # Iteracion sobre las capas
    for l in range(1, L):
        pre_l = np.asarray(cotas["pre_l"][l], dtype=np.float64)     # Cota inferior para preactivacion
        pre_u = np.asarray(cotas["pre_u"][l], dtype=np.float64)     # Cota superior para preactivacion
        post_l = np.asarray(cotas["post_l"][l], dtype=np.float64)   # Cota inferior luego de la activacion
        post_u = np.asarray(cotas["post_u"][l], dtype=np.float64)   # Cota superior luego de la activacion
        estado = np.asarray(cotas["estado"][l])                     # Estado por neurona (activa, inactiva, inestable)

        n_neuronas = len(estado)

        # Variables para la preactivacion, activacion y binaria de variable inestable
        s[l] = [modelo.addVar(lb=float(pre_l[j]), ub=float(pre_u[j]), name=f"s{l}_{j}") for j in range(n_neuronas)]
        y[l] = []
        a[l] = [None] * n_neuronas

        # Iteracion sobre las neuronas
        for j in range(n_neuronas):

            # Estable inactiva: fijar y = 0 con la cota superior 0 (sin binaria).
            if estado[j] == -1:
                y[l].append(modelo.addVar(lb=0.0, ub=0.0, name=f"y{l}_{j}"))

            # Para estable activa (o inestable) se acota normalmente
            else:
                y[l].append(modelo.addVar(lb=float(post_l[j]), ub=float(post_u[j]), name=f"y{l}_{j}"))

            # Si la variable es inestable entonces se le añade una binaria de ReLU
            if estado[j] == 0:
                a[l][j] = modelo.addVar(vtype=GRB.BINARY, name=f"a{l}_{j}")

    # Variables para los elementos de salida/logits
    z = [modelo.addVar(lb=float(cotas["pre_l"][L][i]), ub=float(cotas["pre_u"][L][i]), name=f"z_{i}") for i in range(n_salida)]

    # Variables para Big-M de cambio de clase
    c = {k: modelo.addVar(vtype=GRB.BINARY, name=f"c_{k}") for k in range(n_salida) if k != int(lam)}

    # ------- Objetivo -------
    modelo.setObjective(t, GRB.MINIMIZE)

    # ------- Restricciones -------
    # Norma infinito: -t ≤ x'_i - x_i ≤ t.
    for i in range(n_entrada):
        modelo.addConstr(xp[i] - x[i] <= t, name=f"norma_sup_{i}")
        modelo.addConstr(x[i] - xp[i] <= t, name=f"norma_inf_{i}")

    # Capas lineales: s^l = W^l y^{l-1} + b^l (y^0 = x') y z = W^L y^{L-1} + b^L.
    for l in range(1, L + 1):
        entrada = xp if l == 1 else y[l - 1]
        salida = s[l] if l < L else z
        W, b = Ws[l - 1], bs[l - 1]
        for j in range(len(salida)):
            modelo.addConstr(gp.quicksum(float(W[j][m]) * entrada[m] for m in range(len(entrada))) + float(b[j]) == salida[j], name=f"lineal{l}_{j}")

    # ReLU por neurona según su clasificación con las cotas.
    for l in range(1, L):
        estado = np.asarray(cotas["estado"][l])
        pre_l = np.asarray(cotas["pre_l"][l], dtype=np.float64)
        pre_u = np.asarray(cotas["pre_u"][l], dtype=np.float64)
        for j in range(len(estado)):
            if estado[j] == +1:
                # Estable activa: y = s (sin binaria).
                modelo.addConstr(y[l][j] == s[l][j], name=f"relu_identidad{l}_{j}")
            elif estado[j] == 0:
                # Inestable: las 4 restricciones de la formulación + binaria a.
                # aj = a[l][j]
                modelo.addConstr(y[l][j] >= s[l][j],                                     name=f"relu_inf{l}_{j}")
                modelo.addConstr(y[l][j] >= 0.0,                                         name=f"relu_no_neg{l}_{j}")
                modelo.addConstr(y[l][j] <= s[l][j] - float(pre_l[j]) * (1.0 - a[l][j]), name=f"relu_sup_activa{l}_{j}")
                modelo.addConstr(y[l][j] <= float(pre_u[j]) * a[l][j],                   name=f"relu_sup_inactiva{l}_{j}")

    # Cambio de clase (empate cuenta como adversarial).
    modelo.addConstr(gp.quicksum(c.values()) == 1, name="una_clase_adversarial")
    l_logits = np.asarray(cotas["pre_l"][L], dtype=np.float64)
    u_logits = np.asarray(cotas["pre_u"][L], dtype=np.float64)
    for k in c:
        modelo.addConstr(z[k] - z[int(lam)] >= (float(l_logits[k]) - float(u_logits[int(lam)])) * (1.0 - c[k]), name=f"cambio_{k}")

    modelo.update()

    n_inestables_por_capa = {l: int((np.asarray(cotas["estado"][l]) == 0).sum()) for l in range(1, L)}

    info = {
        "n_variables": modelo.NumVars,
        "n_binarias": modelo.NumBinVars,
        "n_restricciones": modelo.NumConstrs,
        "n_inestables_por_capa": n_inestables_por_capa,
        "n_inestables_total": sum(n_inestables_por_capa.values()),
        "tiempo_construccion": time.perf_counter() - inicio,
    }
    return modelo, info


def extraer_xp(modelo):
    """
    Arreglo NumPy float64 con x' leído por nombre (variables xp_<i>).

    Llamar solo con el modelo resuelto y con solución; devuelve None si el
    modelo no tiene variables xp_.
    """

    valores = {}
    for v in modelo.getVars():
        nombre = v.VarName
        if nombre.startswith("xp_"):
            valores[int(nombre[len("xp_"):])] = v.X
    if not valores:
        return None
    return np.array([valores[i] for i in sorted(valores)], dtype=np.float64)


def exportar_lp(modelo, ruta):
    """Escribe el modelo en formato .lp en `ruta` y devuelve la ruta (Path)."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    modelo.write(str(ruta))
    return ruta
