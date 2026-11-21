"""ETAPA 0: verificación del entorno y de las licencias.

Comprueba que Python, PyTorch, Gurobi y CPLEX completos funcionan y que el
.lp generado por Gurobi se puede leer y resolver con CPLEX (interoperabilidad).

Se realiza lo siguiente:
  - Información del entorno (Python, SO, CPU, RAM, torch, CUDA/GPU).
  - Prueba de Gurobi: MILP de 3000 variables binarias y 2999 restricciones
     x_i + x_{i+1} <= 1, maximizar la suma (óptimo conocido = 1500). Este
     tamaño supera los límites de las licencias de tamaño restringido.
  - Exportación del modelo a resultados/lp/prueba_entorno.lp.
  - Prueba de CPLEX: leer ese mismo .lp, resolver y verificar el objetivo.
     Si aparece el error 1016 (edición limitada), se imprime cómo instalar
     la edición completa.
  - Número de threads que se usará en todo el proyecto (núcleos físicos).

Uso:  python scripts/etapa00_entorno.py
"""

import platform
import sys
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

try:
    import config
    from src import utilidades
except ModuleNotFoundError as error:
    print(f"[ERROR] Faltan dependencias: {error}")
    sys.exit(1)

N_VARIABLES = 3000
N_RESTRICCIONES = 2999
OPTIMO_ESPERADO = 1500.0
TOL_OBJETIVO = 1e-6

MENSAJE_EDICION_LIMITADA = (
    'CPLEX está en edición limitada. Instala IBM CPLEX Optimization Studio '
    '<CPLEX_Studio version> y ejecuta: docplex config --upgrade "<ruta de instalación de CPLEX_Studio>"'
)


def imprimir_entorno():
    """Imprime la información de Python, SO, CPU, RAM, torch y GPU."""
    info = utilidades.detectar_hardware()
    print("-" * 64)
    print("ENTORNO")
    print("-" * 64)
    print(f"Versión de Python       : {sys.version.split()[0]}")
    print(f"Sistema operativo       : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"CPU                     : {info['cpu']}")
    print(f"Núcleos físicos/lógicos : {info['nucleos_fisicos']} / {info['nucleos_logicos']}")
    print(f"RAM total               : {info['ram_gb']} GB")
    print(f"Versión de torch        : {info['torch_version']}")
    print(f"CUDA disponible         : {info['cuda_disponible']}")
    if info["gpu"] is not None:
        print(f"GPU                     : {info['gpu']}")
    else:
        print("GPU                     : no hay (se trabajará en CPU)")


def prueba_gurobi(verificaciones):
    """Construye, resuelve y exporta el MILP de prueba con Gurobi.

    Devuelve (objetivo_gurobi, ruta_lp): el objetivo alcanzado (o None) y la
    ruta del .lp exportado (o None).
    """
    print("")
    print("-" * 64)
    print("PRUEBA DE GUROBI: MILP con 3000 binarias y 2999 restricciones")
    print("-" * 64)
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except Exception as error:
        print(f"[ERROR] No se pudo importar gurobipy: {error}")
        verificaciones.append(("Gurobi resuelve el MILP de prueba (estado óptimo)", False))
        return None, None

    version = ".".join(str(v) for v in gp.gurobi.version())
    print(f"Versión de gurobipy: {version}")

    try:
        modelo = gp.Model("prueba_entorno")
        modelo.Params.OutputFlag = 0  # silencia el log nativo en pantalla (no altera la resolución)

        # Nombres simples (x0..x2999, vecinos_i) para que CPLEX pueda leer el .lp
        nombres = [f"x{i}" for i in range(N_VARIABLES)]
        x = modelo.addVars(nombres, vtype=GRB.BINARY)

        for i in range(N_RESTRICCIONES):
            modelo.addConstr(x[nombres[i]] + x[nombres[i + 1]] <= 1, name=f"vecinos_{i}")

        modelo.setObjective(gp.quicksum(x[n] for n in nombres), GRB.MAXIMIZE)

        modelo.update()

        print(f"Modelo construido: {modelo.NumVars} variables, {modelo.NumConstrs} restricciones.")

        modelo.optimize()

    except Exception as error:
        print(f"[ERROR] Gurobi no pudo construir o resolver el modelo: {error}")

        if "license" in str(error).lower():
            print("Pista: parece una licencia limitada de Gurobi; para 3000 variables")

        verificaciones.append(("Gurobi resuelve el MILP de prueba (estado óptimo)", False))
        return None, None

    estado_optimo = modelo.Status == GRB.OPTIMAL
    objetivo = modelo.ObjVal if modelo.SolCount > 0 else None
    print(f"Estado de Gurobi   : {modelo.Status} (2 = OPTIMAL)")
    print(f"Objetivo de Gurobi : {objetivo} (esperado: {OPTIMO_ESPERADO})")
    print(f"Tiempo de Gurobi   : {modelo.Runtime:.3f} s")
    verificaciones.append(("Gurobi resuelve el MILP de prueba (estado óptimo)", estado_optimo))

    ruta_lp = config.RUTA_LP / "prueba_entorno.lp"
    try:
        modelo.write(str(ruta_lp))
        print(f"Modelo exportado a : {ruta_lp}")
    except Exception as error:
        print(f"[ERROR] No se pudo exportar el .lp: {error}")
        ruta_lp = None

    return objetivo, ruta_lp


def prueba_cplex(verificaciones, ruta_lp, objetivo_gurobi):
    """Lee el .lp exportado por Gurobi con CPLEX, lo resuelve y verifica.

    Si CPLEX está en edición limitada (error 1016), imprime el mensaje con las
    instrucciones para instalar la edición completa.
    """
    print("")
    print("-" * 64)
    print("PRUEBA DE CPLEX: leer el .lp de Gurobi y resolverlo")
    print("-" * 64)

    def registrar_fallas_cplex():
        verificaciones.append(("CPLEX lee el .lp exportado por Gurobi (3000 variables, 2999 restricciones)", False))
        verificaciones.append(("CPLEX resuelve en edición completa (sin error 1016)", False))
        verificaciones.append(("Ambos objetivos = 1500 (Gurobi y CPLEX)", False))

    try:
        import cplex
    except Exception as error:
        print(f"[ERROR] No se pudo importar cplex: {error}")
        registrar_fallas_cplex()
        return

    version_cplex = getattr(cplex, "__version__", None)
    if version_cplex is None:
        try:
            version_cplex = cplex.Cplex().get_version()
        except Exception:
            version_cplex = "desconocida"
    print(f"Versión de CPLEX: {version_cplex}")

    if ruta_lp is None:
        print("[ERROR] No hay .lp disponible (la prueba de Gurobi no lo exportó).")
        registrar_fallas_cplex()
        return

    prob = cplex.Cplex()
    prob.set_log_stream(None)      # silencia el log nativo en pantalla
    prob.set_warning_stream(None)
    prob.set_results_stream(None)

    error_edicion = False
    leyo_bien = False
    try:
        prob.read(str(ruta_lp))
        n_vars = prob.variables.get_num()
        n_cons = prob.linear_constraints.get_num()
        print(f"CPLEX leyó el .lp: {n_vars} variables, {n_cons} restricciones (esperado: {N_VARIABLES} y {N_RESTRICCIONES}).")
        leyo_bien = (n_vars == N_VARIABLES and n_cons == N_RESTRICCIONES)
    except Exception as error:
        print(f"[ERROR] CPLEX no pudo leer el .lp: {error}")
        if "1016" in str(error):
            error_edicion = True

    verificaciones.append(
        ("CPLEX lee el .lp exportado por Gurobi (3000 variables, 2999 restricciones)", leyo_bien))

    objetivo_cplex = None
    resolvio = False
    if leyo_bien:
        try:
            prob.solve()
            estado_cplex = prob.solution.get_status()
            nombre_estado = prob.solution.get_status_string()
            print(f"Estado de CPLEX    : {estado_cplex} ({nombre_estado})")
            if estado_cplex in (101, 102):  # 101 óptimo, 102 óptimo dentro de tolerancia
                objetivo_cplex = prob.solution.get_objective_value()
                resolvio = True
                print(f"Objetivo de CPLEX  : {objetivo_cplex} (esperado: {OPTIMO_ESPERADO})")
        except Exception as error:
            print(f"[ERROR] CPLEX no pudo resolver: {error}")
            if "1016" in str(error):
                error_edicion = True

    if error_edicion:
        print("")
        print("!" * 64)
        print(MENSAJE_EDICION_LIMITADA)
        print("!" * 64)

    verificaciones.append(
        ("CPLEX resuelve en edición completa (sin error 1016)", (not error_edicion) and resolvio))

    ok_objetivos = (
        objetivo_gurobi is not None
        and objetivo_cplex is not None
        and abs(objetivo_gurobi - OPTIMO_ESPERADO) < TOL_OBJETIVO
        and abs(objetivo_cplex - OPTIMO_ESPERADO) < TOL_OBJETIVO
    )
    verificaciones.append(("Ambos objetivos = 1500 (Gurobi y CPLEX)", ok_objetivos))


def main():
    utilidades.crear_carpetas()
    utilidades.iniciar_log("etapa00_entorno")
    utilidades.fijar_semillas(config.SEMILLA)

    print("=" * 64)
    print("ETAPA 0: VERIFICACIÓN DEL ENTORNO Y DE LAS LICENCIAS")
    print(f"Fecha y hora: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print("=" * 64)

    imprimir_entorno()

    threads = utilidades.obtener_threads()
    print(f"Threads para los solvers en todo el proyecto: {threads} (núcleos físicos)")

    verificaciones = []
    objetivo_gurobi, ruta_lp = prueba_gurobi(verificaciones)
    prueba_cplex(verificaciones, ruta_lp, objetivo_gurobi)

    fallas = utilidades.reporte_validacion(verificaciones)
    if fallas > 0:
        print("")
        print("Hay fallas: corregir antes de continuar con la etapa 1.")
    utilidades.cerrar_log()
    return 1 if fallas > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
