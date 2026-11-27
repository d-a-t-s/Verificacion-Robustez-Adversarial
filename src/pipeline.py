"""Pipeline completo de una instancia: cotas -> MILP -> .lp -> solvers -> validación.

`resolver_instancia(...)` encadena los módulos de las etapas anteriores para
UNA instancia (modelo, ε, imagen) y devuelve el resultado de cada solver con
su validación. La usan las etapas 7 (prueba), 8 (calibración) y 9
(experimento final).

El MILP se construye una vez con gurobipy y se exporta a .lp; ambos solvers
leen el mismo archivo desde disco.
"""

import json

import numpy as np

import config
from src import cotas, datos, juguete, milp, modelos, solvers, validacion

NOMBRE_JUGUETE_2D = "juguete2d"

_X_TEST = None


def _x_test_cargado():
    """Test de MNIST en NumPy float64, cargado una sola vez por proceso.

    Evita volver a cargar (y convertir) las 10.000 imágenes en cada
    instancia de las etapas 8 y 9.
    """
    global _X_TEST
    if _X_TEST is None:
        _, _, X_test, _ = datos.cargar_mnist(1.0)
        _X_TEST = X_test.numpy().astype(np.float64)
    return _X_TEST


def resolver_instancia(modelo, eps, posicion, limite_s, threads, semilla, juguete_2d=False, solvers_nombres=("gurobi", "cplex"), nombre_base=None):
    """
    Ejecuta el pipeline completo para una instancia y devuelve sus resultados.

    - modelo: nombre del MLP en modelos/ (p. ej. "juguete", "c64x2"); se ignora si juguete_2d=True.
    - posicion: posición en modelos/imagenes_seleccionadas.json; se ignora si juguete_2d=True (se usa la imagen de prueba del juguete 2-2-2).
    - solvers_nombres: solvers a usar, en el orden pedido (p. ej. ("gurobi",) para la calibración o el orden alternado de la etapa 9).
    - nombre_base: prefijo de los archivos .lp y de los logs nativos; por defecto "juguete2d_eps<eps>" o "<modelo>_eps<eps>_img<pos>".

    Flujo: cargar modelo -> extraer_pesos -> cargar imagen -> cotas_entrada + propagar_cotas -> construir_milp -> exportar_lp -> resolver con cada solver -> validar_adversarial de cada solución.

    Devuelve un dict con:
    - nombre
    - eps
    - posicion
    - indice_test
    - clase
    - ruta_lp
    - info (dict de construir_milp)
    - resultados (dict solver -> dict de src.solvers)
    - validaciones (dict solver -> dict de validar_adversarial, o None si el solver no dejó solución).
    """

    # Flujo de ejemplo de juguete para las validaciones
    if juguete_2d:
        nombre = NOMBRE_JUGUETE_2D
        x = juguete.X_PRUEBA
        lam = juguete.LAMBDA
        Ws, bs = juguete.Ws, juguete.bs
        f_logits = juguete.forward_juguete
        indice_test = None
        posicion = None
        if nombre_base is None:
            nombre_base = f"juguete2d_eps{eps}"

    # Flujo verdadero para ejecuciones reales
    else:
        nombre = modelo
        with open(config.RUTA_MODELOS / "imagenes_seleccionadas.json", encoding="utf-8") as f:
            imagen = json.load(f)[posicion]
        x = _x_test_cargado()[imagen["indice_test"]]
        lam = int(imagen["clase"])
        indice_test = int(imagen["indice_test"])
        red = modelos.cargar_modelo(nombre)
        Ws, bs = modelos.extraer_pesos(red)
        f_logits = red
        if nombre_base is None:
            nombre_base = f"{nombre}_eps{eps}_img{posicion}"

    # Caja de entrada y cotas por intervalos.
    lx, ux = cotas.cotas_entrada(x, eps)
    c = cotas.propagar_cotas(Ws, bs, lx, ux)

    modelo_gurobi, info = milp.construir_milp(Ws, bs, x, lam, eps, c, nombre=nombre_base)
    ruta_lp = milp.exportar_lp(modelo_gurobi, config.RUTA_LP / f"{nombre_base}.lp")

    funciones = {"gurobi": solvers.resolver_gurobi, "cplex": solvers.resolver_cplex}
    resultados, validaciones = {}, {}
    for nombre_solver in solvers_nombres:
        ruta_log = config.RUTA_LOGS_SOLVER / f"{nombre_base}_{nombre_solver}.log"
        resultado = funciones[nombre_solver](ruta_lp, limite_s, threads, semilla, ruta_log)
        resultados[nombre_solver] = resultado
        if resultado["xp"] is not None:
            validaciones[nombre_solver] = validacion.validar_adversarial(f_logits, x, lam, resultado["xp"], eps)
        else:
            validaciones[nombre_solver] = None

    return {
        "nombre": nombre,
        "eps": eps,
        "posicion": posicion,
        "indice_test": indice_test,
        "clase": lam,
        "ruta_lp": ruta_lp,
        "info": info,
        "resultados": resultados,
        "validaciones": validaciones,
    }
