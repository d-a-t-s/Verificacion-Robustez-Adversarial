"""ETAPA 5: wrappers de solvers (Gurobi y CPLEX) sobre el mismo .lp.

Construye con el código de la etapa 4 el MILP de la red de juguete 2-2-2
para eps = 0.2 y eps = 0.05, lo exporta a .lp y lo resuelve con AMBOS
solvers (óptimo t* = 0.1 con x' = (0.2, 0.2) en el primer caso, e
infactibilidad en el segundo). Verifica que ambos solvers cargan el mismo
tamaño del .lp y prueba el límite de tiempo con el MLP c64x2.

Uso:
  python scripts/etapa05_solvers.py
  python scripts/etapa05_solvers.py --modelo_limite c64x2 --limite 1
"""

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

try:
    import numpy as np
    import gurobipy as gp
    import cplex
    import config
    from src import cotas, datos, juguete, milp, modelos, solvers, utilidades
except ModuleNotFoundError as error:
    print(f"[ERROR] Faltan dependencias: {error}")
    sys.exit(1)

LIMITE_JUGUETE_S = 60.0   # límite de tiempo (s) para los MILPs del juguete


def _fmt(valor):
    """Formatea un valor para el reporte: None se muestra como NA."""
    if valor is None:
        return "NA"
    if isinstance(valor, float):
        return f"{valor:.6g}"
    return str(valor)


def construir_y_exportar_juguete(eps):
    """Construye el MILP del juguete 2-2-2 con eps y lo exporta a .lp."""

    lx, ux = cotas.cotas_entrada(juguete.X_PRUEBA, eps)
    c = cotas.propagar_cotas(juguete.Ws, juguete.bs, lx, ux)
    nombre = f"juguete2d_eps{eps}"
    modelo, info = milp.construir_milp(juguete.Ws, juguete.bs, juguete.X_PRUEBA, juguete.LAMBDA, eps, c, nombre=nombre)
    ruta_lp = config.RUTA_LP / f"{nombre}.lp"
    milp.exportar_lp(modelo, ruta_lp)
    print(f".lp de {nombre}: {info['n_variables']} variables, {info['n_binarias']} binarias, {info['n_restricciones']} restricciones -> {ruta_lp.name}")
    return ruta_lp


def imprimir_resultado(r):
    """Imprime el resumen de un dict de resultado de solver."""
    print(f"  estado: {r['estado']} (crudo: {r['estado_crudo']}) | tiempo_s: {_fmt(r['tiempo_s'])} | objetivo: {_fmt(r['objetivo'])} | mejor_cota: {_fmt(r['mejor_cota'])}")
    print(f"  mipgap_pct: {_fmt(r['mipgap_pct'])} | nodos: {r['nodos']} | puntos de traza: {len(r['traza'])}")

    if r["xp"] is not None:
        xp = r["xp"]
        if len(xp) > 12:
            vista = ", ".join(f"{v:.4g}" for v in xp[:8])
            print(f"  xp: [{vista}, ...] ({len(xp)} valores; se guarda completo en el .npy de la etapa 9)")
        else:
            print(f"  xp: {xp}")

    print(f"  parametros: {r['parametros']}")


def resolver_con_ambos(ruta_lp, limite_s, threads, semilla, etiqueta):
    """
    Resuelve un .lp con ambos solvers (Gurobi primero).

    Devuelve (resultado_gurobi, resultado_cplex).
    """
    resultados = {}
    for solver, funcion in (("gurobi", solvers.resolver_gurobi), ("cplex", solvers.resolver_cplex)):
        print("")
        print(f"--- Resolviendo {etiqueta} con {solver} (límite {limite_s} s) ---")
        resultados[solver] = funcion(ruta_lp, limite_s, threads, semilla, config.RUTA_LOGS_SOLVER / f"{etiqueta}_{solver}.log")
        imprimir_resultado(resultados[solver])
    return resultados["gurobi"], resultados["cplex"]


def main():
    parser = argparse.ArgumentParser(description="ETAPA 5: wrappers de solvers Gurobi y CPLEX")
    parser.add_argument("--modelo_limite", default="c64x2",                     help="MLP real para la prueba de límite de tiempo (por defecto: c64x2)")
    parser.add_argument("--eps_limite",    type=float, default=0.1,             help="epsilon de la prueba de límite de tiempo")
    parser.add_argument("--posicion",      type=int,   default=0,               help="posición de la imagen para la prueba de límite")
    parser.add_argument("--limite",        type=float, default=1.0,             help="límite de tiempo (s) de la prueba de límite")
    parser.add_argument("--semilla",       type=int,   default=config.SEMILLA)
    args = parser.parse_args()

    utilidades.crear_carpetas()
    utilidades.iniciar_log("etapa05_solvers")
    utilidades.fijar_semillas(config.SEMILLA)
    threads = utilidades.obtener_threads()

    print("=" * 64)
    print("ETAPA 5: WRAPPERS DE SOLVERS (GUROBI Y CPLEX)")
    print("=" * 64)
    print(f"Threads: {threads} | semilla: {args.semilla} | límite de la prueba: {args.limite} s")

    verificaciones = []

    # -------- 1) Construir y exportar los .lp del juguete 2-2-2 --------
    print("")
    print("-" * 64)
    print("CONSTRUCCIÓN Y EXPORTACIÓN DE LOS .LP DEL JUGUETE 2-2-2")
    print("-" * 64)
    ruta_lp_02 = construir_y_exportar_juguete(0.2)
    ruta_lp_005 = construir_y_exportar_juguete(0.05)

    # -------- 2) Resolver cada .lp con ambos solvers --------
    print("")
    print("-" * 64)
    print("RESOLUCIÓN DEL JUGUETE CON AMBOS SOLVERS")
    print("-" * 64)

    g_02, c_02 = resolver_con_ambos(ruta_lp_02, LIMITE_JUGUETE_S, threads, args.semilla, "juguete2d_eps0.2")
    g_005, c_005 = resolver_con_ambos(ruta_lp_005, LIMITE_JUGUETE_S, threads, args.semilla, "juguete2d_eps0.05")

    for nombre_r, r in (("Gurobi", g_02), ("CPLEX", c_02)):
        ok = (r["estado"] == "OPTIMO" and r["objetivo"] is not None and abs(r["objetivo"] - 0.1) < 1e-5 and r["xp"] is not None and np.abs(r["xp"] - [0.2, 0.2]).max() < 1e-5)
        verificaciones.append((f"{nombre_r} juguete2d eps=0.2: OPTIMO con objetivo=0.1 y x'≈(0.2,0.2) (tol 1e-5)", ok))

    for nombre_r, r in (("Gurobi", g_005), ("CPLEX", c_005)):
        verificaciones.append((f"{nombre_r} juguete2d eps=0.05: INFACTIBLE", r["estado"] == "INFACTIBLE"))

    # -------- 3) Mismo tamaño del .lp cargado por cada solver --------
    print("")
    print("-" * 64)
    print("TAMAÑO DEL .LP CARGADO POR CADA SOLVER (juguete2d_eps0.2.lp)")
    print("-" * 64)

    m_gurobi = gp.read(str(ruta_lp_02))
    tamaño_gurobi = (m_gurobi.NumVars, m_gurobi.NumBinVars, m_gurobi.NumConstrs)

    m_cplex = cplex.Cplex()
    m_cplex.set_results_stream(None)
    m_cplex.set_log_stream(None)
    m_cplex.set_error_stream(None)
    m_cplex.read(str(ruta_lp_02))
    tamaño_cplex = (m_cplex.variables.get_num(), sum(tipo == "B" for tipo in m_cplex.variables.get_types()), m_cplex.linear_constraints.get_num())

    print(f"Gurobi: {tamaño_gurobi[0]} variables, {tamaño_gurobi[1]} binarias, {tamaño_gurobi[2]} restricciones")
    print(f"CPLEX:  {tamaño_cplex[0]} variables, {tamaño_cplex[1]} binarias, {tamaño_cplex[2]} restricciones")

    verificaciones.append(("Ambos solvers cargan el mismo número de variables, binarias y restricciones", tamaño_gurobi == tamaño_cplex))

    # -------- 4) Prueba de límite de tiempo con un MLP real --------
    print("")
    print("-" * 64)
    print(f"PRUEBA DE LÍMITE DE TIEMPO: {args.modelo_limite}, eps = {args.eps_limite}, posición {args.posicion}, límite {args.limite} s")
    print("-" * 64)

    with open(config.RUTA_MODELOS / "imagenes_seleccionadas.json", encoding="utf-8") as f:
        seleccion = json.load(f)

    if args.modelo_limite not in config.ARQUITECTURAS or args.posicion >= len(seleccion):
        print("[ERROR] Modelo o posición inválidos para la prueba de límite.")
        verificaciones.append(("Modelo y posición válidos para la prueba de límite", False))
    else:
        imagen = seleccion[args.posicion]
        _, _, X_test, _ = datos.cargar_mnist(1.0)
        x_real = X_test[imagen["indice_test"]].numpy().astype(np.float64)
        lam_real = int(imagen["clase"])
        modelo_red = modelos.cargar_modelo(args.modelo_limite)
        Ws_real, bs_real = modelos.extraer_pesos(modelo_red)
        lx, ux = cotas.cotas_entrada(x_real, args.eps_limite)
        c_real = cotas.propagar_cotas(Ws_real, bs_real, lx, ux)
        nombre_base = f"{args.modelo_limite}_eps{args.eps_limite}_img{args.posicion}"
        modelo_milp, info = milp.construir_milp(Ws_real, bs_real, x_real, lam_real, args.eps_limite, c_real, nombre=nombre_base)
        ruta_lp_lim = config.RUTA_LP / f"{nombre_base}.lp"
        milp.exportar_lp(modelo_milp, ruta_lp_lim)

        print(f".lp: {info['n_variables']} variables, {info['n_binarias']} binarias, {info['n_restricciones']} restricciones -> {ruta_lp_lim.name}")

        g_lim, c_lim = resolver_con_ambos(ruta_lp_lim, args.limite, threads, args.semilla, nombre_base)

        for nombre_r, r in (("Gurobi", g_lim), ("CPLEX", c_lim)):
            if r["estado"].startswith("LIMITE_TIEMPO"):
                ok = r["objetivo"] is None or len(r["traza"]) > 0
                print(f"[{nombre_r}] llegó al límite de tiempo (con incumbente: {r['objetivo'] is not None})")
            elif r["estado"] in ("OPTIMO", "INFACTIBLE"):
                ok = True
                print(f"[{nombre_r}] terminó antes del límite de tiempo (estado {r['estado']}); se reporta sin fallar")
            else:
                ok = False
                print(f"[{nombre_r}] estado inesperado: {r['estado']} (crudo: {r['estado_crudo']})")

            verificaciones.append((f"Límite de tiempo ({args.limite} s) con {nombre_r}: LIMITE_TIEMPO_* con traza no vacía, o resolución más rápida", ok))

    # -------- 5) Tabla comparativa y parámetros efectivos --------
    print("")
    print("-" * 64)
    print("TABLA COMPARATIVA")
    print("-" * 64)

    filas = [("juguete2d_eps0.2", g_02, c_02), ("juguete2d_eps0.05", g_005, c_005), (f"{args.modelo_limite}_eps{args.eps_limite}_img{args.posicion}", g_lim, c_lim)]

    print(f"{'instancia':<36}{'solver':<8}{'estado':<27}{'tiempo_s':>9} {'objetivo':>10}{'mipgap%':>9}{'nodos':>8}")

    for etiqueta, g, c in filas:
        for r in (g, c):
            print(f"{etiqueta:<36}{r['solver']:<8}{r['estado']:<27}{_fmt(r['tiempo_s']):>9} {_fmt(r['objetivo']):>10}{_fmt(r['mipgap_pct']):>9}{str(r['nodos']):>8}")

    print("")

    for r in (g_02, c_02):
        texto = ", ".join(f"{clave}={valor}" for clave, valor in r["parametros"].items())
        print(f"Parámetros efectivos {r['solver']}: {texto}")

    errores = utilidades.reporte_validacion(verificaciones)
    utilidades.cerrar_log()
    return 1 if errores > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
