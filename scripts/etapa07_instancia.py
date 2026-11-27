"""ETAPA 7: integración de una instancia (pipeline completo mínimo).

Encadena el pipeline completo para una instancia (modelo, eps, imagen):
cotas -> MILP -> .lp -> Gurobi y CPLEX -> validación contra la red real.
Con --juguete_2d usa la red de juguete 2-2-2 (casos conocidos de la etapa 5).

Uso:
  python scripts/etapa07_instancia.py --juguete_2d
  python scripts/etapa07_instancia.py --modelo juguete --eps 0.1 --posicion 0 --limite 120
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
    import config
    from src import pipeline, utilidades
except ModuleNotFoundError as error:
    print(f"[ERROR] Faltan dependencias: {error}")
    sys.exit(1)


def _fmt(valor):
    """Formatea un valor para el reporte: None se muestra como NA."""
    if valor is None:
        return "NA"
    if isinstance(valor, float):
        return f"{valor:.6g}"
    return str(valor)


def imprimir_instancia(res):
    """Imprime el reporte de una instancia resuelta por el pipeline."""
    print("")
    print(f"INSTANCIA: modelo={res['nombre']} | eps={res['eps']} | posicion={_fmt(res['posicion'])} | indice_test={_fmt(res['indice_test'])} | clase={res['clase']}")
    info = res["info"]
    print(f"MILP: {info['n_variables']} variables, {info['n_binarias']} binarias, {info['n_restricciones']} restricciones (construcción: {info['tiempo_construccion']:.3f} s)")
    print(f"Inestables por capa: {info['n_inestables_por_capa']} (total {info['n_inestables_total']})")
    print(f".lp: {res['ruta_lp']}")

    print("")
    
    print(f"{'solver':<8}{'estado':<27}{'tiempo_s':>9}{'objetivo':>10}{'mipgap%':>9} {'valido':>8}{'margen':>12}{'norma_inf':>10}")
    for nombre_solver, r in res["resultados"].items():
        v = res["validaciones"][nombre_solver]
        print(f"{nombre_solver:<8}{r['estado']:<27}{_fmt(r['tiempo_s']):>9}"
              f"{_fmt(r['objetivo']):>10}{_fmt(r['mipgap_pct']):>9}"
              f"{(_fmt(v['valido']) if v else 'NA'):>8}"
              f"{(_fmt(v['margen']) if v else 'NA'):>12}"
              f"{(_fmt(v['norma_inf']) if v else 'NA'):>10}")


def main():
    parser = argparse.ArgumentParser(description="ETAPA 7: pipeline completo de una instancia")
    parser.add_argument("--modelo",     default="juguete",   help="MLP real a usar (por defecto: juguete)")
    parser.add_argument("--eps",        type=float, default=0.1,   help="radio de perturbación (por defecto: 0.1)")
    parser.add_argument("--posicion",   type=int,   default=0,     help="posición en imagenes_seleccionadas.json")
    parser.add_argument("--limite",     type=float, default=120.0, help="límite de tiempo (s) por solver")
    parser.add_argument("--juguete_2d", action="store_true",       help="usar la red de juguete 2-2-2")
    parser.add_argument("--semilla",    type=int,   default=config.SEMILLA)
    args = parser.parse_args()

    utilidades.crear_carpetas()
    utilidades.iniciar_log("etapa07_instancia")
    utilidades.fijar_semillas(config.SEMILLA)
    threads = utilidades.obtener_threads()

    modo = "juguete 2-2-2 (--juguete_2d)" if args.juguete_2d else f"MLP real {args.modelo}"
    print("=" * 64)
    print("ETAPA 7: INTEGRACIÓN DE UNA INSTANCIA")
    print("=" * 64)
    print(f"Threads: {threads} | semilla: {args.semilla} | límite: {args.limite} s | modo: {modo}")

    verificaciones = []

    if args.juguete_2d:
        # Aceptación 1: los dos casos conocidos de la etapa 5.
        resultados_2d = {}
        for eps in (0.2, 0.05):
            print("")
            print("-" * 64)
            print(f"JUGUETE 2-2-2: eps = {eps}")
            print("-" * 64)
            res = pipeline.resolver_instancia(None, eps, None, args.limite, threads, args.semilla, juguete_2d=True)
            imprimir_instancia(res)
            resultados_2d[eps] = res

        res_02 = resultados_2d[0.2]
        optimo_ok = all(r["estado"] == "OPTIMO" and r["objetivo"] is not None and abs(r["objetivo"] - 0.1) < 1e-5 and r["xp"] is not None and np.abs(r["xp"] - [0.2, 0.2]).max() < 1e-5 for r in res_02["resultados"].values())
        verificaciones.append(("Juguete 2D eps=0.2: OPTIMO con objetivo 0.1 y x'≈(0.2,0.2) en ambos solvers", optimo_ok))

        validos_ok = all(v is not None and v["valido"] for v in res_02["validaciones"].values())
        verificaciones.append(("Juguete 2D eps=0.2: validación valido=True en ambos solvers", validos_ok))

        infactibles_ok = all(r["estado"] == "INFACTIBLE" for r in resultados_2d[0.05]["resultados"].values())
        verificaciones.append(("Juguete 2D eps=0.05: INFACTIBLE en ambos solvers", infactibles_ok))
    else:
        # Aceptaciones 2 y 3: una instancia real completa.
        print("")
        print("-" * 64)
        print(f"INSTANCIA REAL: {args.modelo}, eps = {args.eps}, posición = {args.posicion}")
        print("-" * 64)

        if args.modelo not in config.ARQUITECTURAS:
            print(f"[ERROR] El modelo {args.modelo} no está en ARQUITECTURAS.")
            verificaciones.append((f"Modelo {args.modelo} está en ARQUITECTURAS", False))

        elif not (config.RUTA_MODELOS / f"{args.modelo}.pt").exists():
            print(f"[ERROR] Falta el modelo {config.RUTA_MODELOS / f'{args.modelo}.pt'}. Ejecutar la etapa 1.")
            verificaciones.append((f"Existe {args.modelo}.pt", False))

        else:
            with open(config.RUTA_MODELOS / "imagenes_seleccionadas.json", encoding="utf-8") as f:
                n_seleccion = len(json.load(f))
            if not 0 <= args.posicion < n_seleccion:
                print(f"[ERROR] La posicion {args.posicion} no existe en imagenes_seleccionadas.json ({n_seleccion} imágenes).")
                verificaciones.append(("Posición de imagen válida", False))

            else:
                res = pipeline.resolver_instancia(args.modelo, args.eps, args.posicion, args.limite, threads, args.semilla)
                imprimir_instancia(res)

                terminaron = all(r["estado"] != "OTRO" for r in res["resultados"].values())
                verificaciones.append(("Ambos solvers terminan sin estado OTRO", terminaron))

                for nombre_solver, r in res["resultados"].items():
                    v = res["validaciones"][nombre_solver]
                    if v is None:
                        print(f"[AVISO] {nombre_solver}: sin solución (estado {r['estado']}); no hay x' que validar.")
                    else:
                        verificaciones.append((f"{nombre_solver}: solución válida (margen={v['margen']:+.3e}, norma={v['norma_inf']:.6f})", v["valido"]))

                        if not v["valido"]:
                            print(f"[AVISO] {nombre_solver}: la solución NO es válida; se reporta sin corregir.")

                g = res["resultados"]["gurobi"]
                c = res["resultados"]["cplex"]
                if g["estado"] == "OPTIMO" and c["estado"] == "OPTIMO":
                    diferencia = abs(g["objetivo"] - c["objetivo"])
                    verificaciones.append((f"Ambos OPTIMO: |objetivo_gurobi - objetivo_cplex| = {diferencia:.3e} < 1e-4", diferencia < 1e-4))

    errores = utilidades.reporte_validacion(verificaciones)
    utilidades.cerrar_log()
    return 1 if errores > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
