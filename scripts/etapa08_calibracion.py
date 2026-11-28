"""ETAPA 8: calibración de instancias (arquitecturas y épsilon).

Esta etapa informa para tomar decisiones:

Parte A: para cada arquitectura (por defecto todas menos juguete) con
eps = eps_base_calib, resuelve las primeras n_imagenes y guarda
resultados/calibracion/calibracion_a.csv.

Parte B: para la arquitectura base elegida por el usuario, recorre
EPS_CANDIDATOS y guarda calibracion_b.csv.

Por defecto solo se usa Gurobi (pues es solo calibración);
con --solvers gurobi cplex se pueden usar ambos. Cada corrida empieza el CSV
desde cero (no hay reanudación en esta etapa).

Uso:
  python scripts/etapa08_calibracion.py --parte a --arqs c16 --limite 20 --n_imagenes 1
  python scripts/etapa08_calibracion.py --parte a
  python scripts/etapa08_calibracion.py --parte b --arq_base c32
"""

import argparse
import csv
import datetime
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

COLUMNAS = ["arquitectura", "eps", "pos_imagen", "indice_test", "clase", "solver",
            "estado", "tiempo_s", "objetivo", "mipgap_pct", "n_binarias",
            "n_inestables_por_capa", "n_inestables_total", "limite_s", "fecha_hora"]


def _fmt(valor):
    """Formatea un valor para el reporte: None se muestra como NA."""
    if valor is None:
        return "NA"
    if isinstance(valor, float):
        return f"{valor:.6g}"
    return str(valor)


def abrir_csv(ruta):
    """Abre un CSV nuevo con encabezado y lo deja listo para agregar filas."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    archivo = open(ruta, "w", newline="", encoding="utf-8")
    escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS)
    escritor.writeheader()
    archivo.flush()
    return archivo, escritor


def fila_desde_resultado(arq, eps, pos, res, nombre_solver, limite_s):
    """Arma la fila del CSV para un solver a partir del resultado del pipeline."""
    r = res["resultados"][nombre_solver]
    info = res["info"]
    por_capa = ";".join(f"{l}:{n}" for l, n in sorted(info["n_inestables_por_capa"].items()))
    return {
        "arquitectura": arq,
        "eps": eps,
        "pos_imagen": pos,
        "indice_test": res["indice_test"],
        "clase": res["clase"],
        "solver": nombre_solver,
        "estado": r["estado"],
        "tiempo_s": r["tiempo_s"],
        "objetivo": r["objetivo"],
        "mipgap_pct": r["mipgap_pct"],
        "n_binarias": info["n_binarias"],
        "n_inestables_por_capa": por_capa,
        "n_inestables_total": info["n_inestables_total"],
        "limite_s": limite_s,
        "fecha_hora": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def imprimir_resumen(filas):
    """Resumen por (arquitectura, eps, solver): conteos, fracciones y tiempo mediano."""
    print("")
    print("-" * 64)
    print("RESUMEN POR (ARQUITECTURA, EPS, SOLVER)")
    print("-" * 64)
    print(f"{'arq':<8}{'eps':>6} {'solver':<8}{'n':>4}{'n_inf':>6}{'n_adv':>6}{'n_lim':>6}{'infactible':>12}{'adversarial':>13}{'limite':>8}{'t_mediana_s':>13}")
    grupos = {}
    for fila in filas:
        clave = (fila["arquitectura"], fila["eps"], fila["solver"])
        grupos.setdefault(clave, []).append(fila)
    for (arq, eps, solver), grupo in grupos.items():
        n = len(grupo)
        n_infactibles = sum(f["estado"] == "INFACTIBLE" for f in grupo)
        n_adversarial = sum(f["objetivo"] is not None for f in grupo)
        n_limite = sum(str(f["estado"]).startswith("LIMITE_TIEMPO") for f in grupo)
        tiempos = [f["tiempo_s"] for f in grupo if f["tiempo_s"] is not None]
        t_mediana = float(np.median(tiempos)) if tiempos else float("nan")
        print(f"{arq:<8}{eps:>6g} {solver:<8}{n:>4}{n_infactibles:>6}{n_adversarial:>6}{n_limite:>6}{n_infactibles / n:>12.2f}{n_adversarial / n:>13.2f}{n_limite / n:>8.2f}{t_mediana:>13.2f}")


def main():
    parser = argparse.ArgumentParser(description="ETAPA 8: calibración de arquitecturas y épsilon")
    parser.add_argument("--parte", choices=["a", "b"], required=True,                                   help="a: barrido de arquitecturas; b: barrido de épsilon")
    parser.add_argument("--solvers", nargs="+", choices=["gurobi", "cplex"], default=["gurobi"],        help="solvers a usar (por defecto: solo gurobi)")
    parser.add_argument("--limite",         type=float,                      default=300.0,             help="límite de tiempo (s) por MILP")
    parser.add_argument("--n_imagenes",     type=int,                        default=3,                 help="primeras imágenes seleccionadas a usar")
    parser.add_argument("--eps_base_calib", type=float,                      default=0.1,               help="épsilon de la parte a")
    parser.add_argument("--arq_base",                                        default=None,              help="arquitectura base para la parte b")
    parser.add_argument("--arqs",           nargs="*",                       default=None,              help="arquitecturas de la parte a (por defecto: todas menos juguete)")
    parser.add_argument("--semilla",        type=int,                        default=config.SEMILLA)
    args = parser.parse_args()

    if args.parte == "b" and args.arq_base is None:
        parser.error("--parte b requiere --arq_base <arquitectura>")

    utilidades.crear_carpetas()
    utilidades.iniciar_log("etapa08_calibracion")
    utilidades.fijar_semillas(config.SEMILLA)
    threads = utilidades.obtener_threads()

    if args.parte == "a":
        arqs = args.arqs if args.arqs is not None else [a for a in config.ARQUITECTURAS if a != "juguete"]
        epsilons = [args.eps_base_calib]
        ruta_csv = config.RUTA_CALIBRACION / "calibracion_a.csv"
        etiqueta = "A (arquitecturas)"
    else:
        arqs = [args.arq_base]
        epsilons = list(config.EPS_CANDIDATOS)
        ruta_csv = config.RUTA_CALIBRACION / "calibracion_b.csv"
        etiqueta = "B (épsilon)"

    print("=" * 64)
    print("ETAPA 8: CALIBRACIÓN DE INSTANCIAS")
    print("=" * 64)
    print(f"Parte {etiqueta} | arquitecturas: {arqs} | eps: {epsilons}")
    print(f"n_imagenes: {args.n_imagenes} | limite: {args.limite} s | solvers: {args.solvers} | threads: {threads} | semilla: {args.semilla}")

    verificaciones = []

    desconocidas = [a for a in arqs if a not in config.ARQUITECTURAS] # Si se pasan como argumento arquitecturas que no estan en config.py
    faltan = [a for a in arqs if a in config.ARQUITECTURAS and not (config.RUTA_MODELOS / f"{a}.pt").exists()] # Si se pasan como argumento arquitecturas que estan en cofig.py pero no existe su modelo entrenado

    with open(config.RUTA_MODELOS / "imagenes_seleccionadas.json", encoding="utf-8") as f:
        n_seleccion = len(json.load(f))

    if desconocidas:
        print(f"[ERROR] Arquitecturas desconocidas: {desconocidas}")
        verificaciones.append(("Las arquitecturas pedidas existen en ARQUITECTURAS", False))
    elif faltan:
        print(f"[ERROR] Faltan modelos: {faltan}. Ejecutar la etapa 1.")
        verificaciones.append(("Existen los .pt de todas las arquitecturas", False))
    elif not 1 <= args.n_imagenes <= n_seleccion:
        print(f"[ERROR] --n_imagenes debe estar entre 1 y {n_seleccion}.")
        verificaciones.append((f"--n_imagenes válido (1..{n_seleccion})", False))
    else:
        total_instancias = len(arqs) * len(epsilons) * args.n_imagenes
        total_filas = total_instancias * len(args.solvers)
        print(f"Instancias previstas: {total_instancias} | resoluciones previstas: {total_filas}")

        archivo, escritor = abrir_csv(ruta_csv)
        filas = []
        indice_instancia = 0

        try:
            for arq in arqs:
                for eps in epsilons:
                    for pos in range(args.n_imagenes):
                        indice_instancia += 1
                        print("")
                        print(f"--- Instancia {indice_instancia} de {total_instancias}: {arq}, eps = {eps:g}, posicion = {pos} ---")
                        res = pipeline.resolver_instancia(arq, eps, pos, args.limite, threads, args.semilla, solvers_nombres=tuple(args.solvers))
                        info = res["info"]

                        print(f"    MILP: {info['n_variables']} variables, {info['n_binarias']} binarias, {info['n_restricciones']} restricciones | inestables {info['n_inestables_por_capa']}")
                        
                        for nombre_solver in args.solvers:
                            r = res["resultados"][nombre_solver]
                            fila = fila_desde_resultado(arq, eps, pos, res, nombre_solver, args.limite)
                            escritor.writerow(fila)
                            archivo.flush()
                            filas.append(fila)

                            print(f"    {nombre_solver}: estado={r['estado']} | tiempo={_fmt(r['tiempo_s'])} s | objetivo={_fmt(r['objetivo'])} | mipgap={_fmt(r['mipgap_pct'])} % | n_binarias={info['n_binarias']} | inestables={info['n_inestables_total']}")
        finally:
            archivo.close()

        print("")
        print(f"CSV guardado en: {ruta_csv}")
        verificaciones.append((f"CSV escrito con las resoluciones previstas ({total_filas})", len(filas) == total_filas and ruta_csv.exists()))

        sin_otro = all(f["estado"] != "OTRO" for f in filas)
        verificaciones.append(("Ninguna resolución quedó con estado OTRO", sin_otro))
        if not sin_otro:
            print("[AVISO] Hay estados OTRO; revisar los logs nativos en resultados/logs/solver/.")

        if filas:
            imprimir_resumen(filas)

        # Nota para interpretar: con eps muy pequeño todo es infactible rápido (robusto trivial); con eps muy grande se hallan adversariales rápido; la zona interesante está en el medio.

    errores = utilidades.reporte_validacion(verificaciones)
    utilidades.cerrar_log()
    return 1 if errores > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
