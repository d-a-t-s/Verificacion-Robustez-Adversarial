"""Wrappers de resolución: Gurobi y CPLEX sobre el mismo archivo .lp.

Ambos leen el .lp desde disco, aplican exactamente los mismos parámetros
(límite de tiempo de reloj de pared, threads, semilla y log a archivo) y
devuelven un dict con las mismas claves, para una comparación justa
Todo lo demás queda en los valores por defecto de cada solver; 
al inicio de cada resolución se registran los parámetros efectivos
para dejar constancia de las diferencias por defecto.

La traza de evolución (tiempo, incumbente, mejor cota) se registra con
callbacks pasivos: el callback MIP de Gurobi y los callbacks genéricos de
CPLEX en el contexto global_progress (no se usan los callbacks legacy, que
pueden alterar el comportamiento del solver). El tiempo se mide con reloj
de pared (time.perf_counter) alrededor de la llamada de resolución, sin
contar la lectura del .lp.
"""

import time

import numpy as np
import gurobipy as gp
from gurobipy import GRB
import cplex
from cplex.callbacks import Context
from cplex.exceptions import CplexError, CplexSolverError

from src import milp

# Códigos de estado de CPLEX (documentados en el Callable Library):
CPX_MIP_OPTIMAL = 101          # MIP óptimo
CPX_MIP_OPTIMAL_TOL = 102      # MIP óptimo dentro de las tolerancias de gap
CPX_MIP_INFEASIBLE = 103       # infactible entero
CPX_MIP_TIME_LIM_FEAS = 107    # límite de tiempo con solución entera
CPX_MIP_TIME_LIM_INFEAS = 108  # límite de tiempo sin solución entera
CPX_MIP_INFORUNBD = 119        # infactible o no acotado

# Nombres de los códigos de estado de Gurobi (GRB.Status), para estado_crudo.
NOMBRE_ESTADO_GUROBI = {
    2: "OPTIMAL", 3: "INFEASIBLE", 4: "INF_OR_UNBD", 5: "UNBOUNDED",
    6: "CUTOFF", 7: "ITERATION_LIMIT", 8: "NODE_LIMIT", 9: "TIME_LIMIT",
    10: "SOLUTION_LIMIT", 11: "INTERRUPTED", 12: "NUMERIC", 13: "SUBOPTIMAL",
    14: "INPROGRESS", 15: "USER_OBJ_LIMIT", 16: "WORK_LIMIT", 17: "MEM_LIMIT",
}

# Valores con magnitud >= este umbral se tratan como infinito (sin solución
# o sin cota); los valores legítimos del problema son órdenes de magnitud
# menores (t <= 3600, cotas de logits <= ~1e3).
UMBRAL_INF = 1e30


def _resultado_vacio(solver):
    """Dict de resultado con las claves comunes de ambos solvers."""
    return {
        "solver": solver,
        "estado": "OTRO",
        "estado_crudo": None,
        "tiempo_s": None,
        "objetivo": None,
        "mejor_cota": None,
        "mipgap_pct": None,
        "nodos": None,
        "xp": None,
        "traza": [],
        "parametros": {},
    }


class _ColectorTraza:
    """
    Acumula la traza (tiempo_s, incumbente, mejor_cota) de una resolución.

    Registra un punto solo cuando cambia el incumbente o la cota respecto
    del último punto registrado (o en la primera observación) y como máximo
    una vez por segundo. `finalizar` agrega el punto final al terminar, para
    que la traza cubra también las resoluciones instantáneas.
    """

    INTERVALO_S = 1.0

    def __init__(self):
        self.puntos = []
        self._t_ultimo = -UMBRAL_INF
        self._inc_ultimo = None
        self._cota_ultima = None

    def registrar(self, tiempo, incumbente, cota):
        """Considera un punto observado por el callback del solver."""

        cambio = (not self.puntos or incumbente != self._inc_ultimo or cota != self._cota_ultima)
        if cambio and tiempo - self._t_ultimo >= self.INTERVALO_S:
            self._agregar(tiempo, incumbente, cota)

    def finalizar(self, tiempo, incumbente, cota):
        """Cierra la traza con el estado final (si aporta un punto nuevo)."""
        if incumbente is None:
            return
        punto = (round(tiempo, 3), incumbente, cota)
        if not self.puntos or punto != self.puntos[-1]:
            self._agregar(tiempo, incumbente, cota)

    def _agregar(self, tiempo, incumbente, cota):
        self.puntos.append((round(tiempo, 3), incumbente, cota))
        self._t_ultimo = tiempo
        self._inc_ultimo = incumbente
        self._cota_ultima = cota


class _TrazaCPLEX:
    """
    Callback genérico de CPLEX: registra la traza (uso pasivo).

    Solo consulta información del contexto global_progress (incumbente y
    mejor cota); no altera el comportamiento del solver.
    """

    def __init__(self, colector, t0):
        self.colector = colector
        self.t0 = t0

    def invoke(self, contexto):
        if not contexto.in_global_progress():
            return
        incumbente = None
        if contexto.get_int_info(contexto.info.feasible):
            valor = contexto.get_double_info(contexto.info.best_solution)
            if valor < UMBRAL_INF:
                incumbente = float(valor)
        cota = contexto.get_double_info(contexto.info.best_bound)
        cota = None if abs(cota) >= UMBRAL_INF else float(cota)
        self.colector.registrar(time.perf_counter() - self.t0, incumbente, cota)


def resolver_gurobi(ruta_lp, limite_s, threads, semilla, ruta_log):
    """
    Lee `ruta_lp` con Gurobi, aplica los parámetros comunes y resuelve.

    Lo único que se toca: TimeLimit (reloj de pared), Threads, Seed y
    LogFile; LogToConsole=0 solo silencia el log nativo en la consola (el
    log completo sigue escribiéndose en `ruta_log`). Devuelve el dict de
    resultado con las claves comunes de ambos solvers.
    """
    resultado = _resultado_vacio("gurobi")
    t0 = time.perf_counter()
    try:
        # Silencia el log nativo en consola desde el nivel del entorno (así
        # también la lectura del .lp queda en silencio).
        gp.setParam("LogToConsole", 0)
        modelo = gp.read(str(ruta_lp))
        modelo.Params.TimeLimit = float(limite_s)
        modelo.Params.Threads = int(threads)
        modelo.Params.Seed = int(semilla)
        modelo.Params.LogFile = str(ruta_log)

        resultado["parametros"] = {
            "timelimit_s": float(modelo.Params.TimeLimit),
            "threads": int(modelo.Params.Threads),
            "semilla": int(modelo.Params.Seed),
            "mipgap": float(modelo.Params.MIPGap),
            "mipgap_abs": float(modelo.Params.MIPGapAbs),
            "tol_integralidad": float(modelo.Params.IntFeasTol),
            "tol_factibilidad": float(modelo.Params.FeasibilityTol),
        }

        texto = ", ".join(f"{clave}={valor}" for clave, valor in resultado["parametros"].items())
        print(f"[Gurobi] Parámetros efectivos: {texto}")

        colector = _ColectorTraza()

        def callback(m, donde):
            """Callback MIP: incumbente y cota, como máximo 1 punto/segundo."""
            if donde == GRB.Callback.MIP:
                inc = m.cbGet(GRB.Callback.MIP_OBJBST)
                cota = m.cbGet(GRB.Callback.MIP_OBJBND)
                inc = None if inc >= UMBRAL_INF else float(inc)
                cota = None if abs(cota) >= UMBRAL_INF else float(cota)
                colector.registrar(time.perf_counter() - t0, inc, cota)

        # El reloj parte justo antes de resolver: no cuenta la lectura del .lp ni
        # el arranque del entorno (el callback usa este mismo t0).
        t0 = time.perf_counter()
        modelo.optimize(callback)
        tiempo = time.perf_counter() - t0

        codigo = int(modelo.Status)
        resultado["estado_crudo"] = NOMBRE_ESTADO_GUROBI.get(codigo, str(codigo))

        if codigo == GRB.OPTIMAL:
            resultado["estado"] = "OPTIMO"
        elif codigo in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            # Justificación INF_OR_UNBD: t >= 0 acota el objetivo, no puede
            # ser no acotado; luego el modelo es infactible, pues intentamos minimizar.
            resultado["estado"] = "INFACTIBLE"
        elif codigo == GRB.TIME_LIMIT:
            resultado["estado"] = ("LIMITE_TIEMPO_CON_SOLUCION" if modelo.SolCount > 0 else "LIMITE_TIEMPO_SIN_SOLUCION")
        else:
            resultado["estado"] = "OTRO"

        resultado["tiempo_s"] = round(tiempo, 3)
        resultado["nodos"] = int(modelo.NodeCount)
        if modelo.SolCount > 0:
            resultado["objetivo"] = float(modelo.ObjVal)
            resultado["mejor_cota"] = float(modelo.ObjBound)
            resultado["mipgap_pct"] = float(modelo.MIPGap) * 100.0
            resultado["xp"] = milp.extraer_xp(modelo)
        colector.finalizar(tiempo, resultado["objetivo"], resultado["mejor_cota"])
        resultado["traza"] = colector.puntos
        return resultado
    
    except gp.GurobiError as error:
        resultado["estado"] = "OTRO"
        resultado["estado_crudo"] = f"GurobiError: {error}"
        resultado["tiempo_s"] = round(time.perf_counter() - t0, 3)
        return resultado


def resolver_cplex(ruta_lp, limite_s, threads, semilla, ruta_log):
    """Lee `ruta_lp` con CPLEX, aplica los parámetros comunes y resuelve.

    Lo único que se toca: timelimit con clocktype=wall (reloj de pared),
    threads, randomseed y los streams de log/resultados/errores hacia
    `ruta_log`. La traza se registra con un callback genérico pasivo en el
    contexto global_progress. Devuelve el dict de resultado con las claves
    comunes de ambos solvers.
    """
    resultado = _resultado_vacio("cplex")
    t0 = time.perf_counter()
    archivo_log = None
    try:
        modelo = cplex.Cplex()
        # Log nativo a archivo: se pasa un objeto de archivo (pasar el nombre
        # de archivo está marcado como obsoleto desde CPLEX 12.9).
        archivo_log = open(str(ruta_log), "w", encoding="utf-8")
        modelo.set_log_stream(archivo_log)
        modelo.set_results_stream(archivo_log)
        modelo.set_error_stream(archivo_log)
        modelo.set_warning_stream(archivo_log) 

        modelo.parameters.timelimit.set(float(limite_s))
        modelo.parameters.clocktype.set(modelo.parameters.clocktype.values.wall)
        modelo.parameters.threads.set(int(threads))
        modelo.parameters.randomseed.set(int(semilla))

        resultado["parametros"] = {
            "timelimit_s": float(modelo.parameters.timelimit.get()),
            "clocktype": "wall",
            "threads": int(modelo.parameters.threads.get()),
            "semilla": int(modelo.parameters.randomseed.get()),
            "mipgap": float(modelo.parameters.mip.tolerances.mipgap.get()),
            "mipgap_abs": float(modelo.parameters.mip.tolerances.absmipgap.get()),
            "tol_integralidad": float(modelo.parameters.mip.tolerances.integrality.get()),
            "tol_factibilidad": float(modelo.parameters.simplex.tolerances.feasibility.get()),
        }
        texto = ", ".join(f"{clave}={valor}" for clave, valor in resultado["parametros"].items())
        print(f"[CPLEX] Parámetros efectivos: {texto}")

        modelo.read(str(ruta_lp))

        colector = _ColectorTraza()
        # El reloj parte justo antes de resolver: no cuenta la creación del
        # objeto CPLEX ni la lectura del .lp.
        t0 = time.perf_counter()
        modelo.set_callback(_TrazaCPLEX(colector, t0), Context.id.global_progress)

        modelo.solve()
        tiempo = time.perf_counter() - t0

        codigo = int(modelo.solution.get_status())
        resultado["estado_crudo"] = modelo.solution.get_status_string()
        if codigo in (CPX_MIP_OPTIMAL, CPX_MIP_OPTIMAL_TOL):
            # 102 = óptimo dentro de las tolerancias de gap por defecto.
            resultado["estado"] = "OPTIMO"
        elif codigo in (CPX_MIP_INFEASIBLE, CPX_MIP_INFORUNBD):
            # Justificación INForUNBD: t >= 0 acota el objetivo, no puede ser
            # no acotado; luego el modelo es infactible.
            resultado["estado"] = "INFACTIBLE"
        elif codigo == CPX_MIP_TIME_LIM_FEAS:
            resultado["estado"] = "LIMITE_TIEMPO_CON_SOLUCION"
        elif codigo == CPX_MIP_TIME_LIM_INFEAS:
            resultado["estado"] = "LIMITE_TIEMPO_SIN_SOLUCION"
        else:
            resultado["estado"] = "OTRO"

        resultado["tiempo_s"] = round(tiempo, 3)
        resultado["nodos"] = int(modelo.solution.progress.get_num_nodes_processed())
        if codigo in (CPX_MIP_OPTIMAL, CPX_MIP_OPTIMAL_TOL, CPX_MIP_TIME_LIM_FEAS):
            resultado["objetivo"] = float(modelo.solution.get_objective_value())
            resultado["mejor_cota"] = float(modelo.solution.MIP.get_best_objective())
            resultado["mipgap_pct"] = float(modelo.solution.MIP.get_mip_relative_gap()) * 100.0
            resultado["xp"] = _extraer_xp_cplex(modelo)
        colector.finalizar(tiempo, resultado["objetivo"], resultado["mejor_cota"])
        resultado["traza"] = colector.puntos
        return resultado
    
    except CplexError as error:
        resultado["estado"] = "OTRO"
        resultado["estado_crudo"] = f"CplexError: {error}"
        resultado["tiempo_s"] = round(time.perf_counter() - t0, 3)

        return resultado
    
    finally:
        if archivo_log is not None:
            archivo_log.close()


def _extraer_xp_cplex(modelo):
    """Arreglo NumPy float64 con x' del modelo CPLEX resuelto (xp_<i>).

    Devuelve None si el modelo no tiene variables xp_. Llamar solo con
    solución entera disponible.
    """
    nombres = modelo.variables.get_names()
    indices = {}  # {valor_pixel: posicion_CPLEX}
    for indice, nombre in enumerate(nombres):
        if nombre.startswith("xp_"):
            indices[int(nombre[len("xp_"):])] = indice
    if not indices:
        return None
    lista = [nombres[indices[i]] for i in sorted(indices)]
    return np.array(modelo.solution.get_values(lista), dtype=np.float64)
