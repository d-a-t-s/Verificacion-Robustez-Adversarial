"""ETAPA 9: experimento final.

Ejecuta las configuraciones del experimento (pares arquitectura-eps definidos
en config_experimento.py) sobre las primeras N_IMAGENES imágenes seleccionadas,
con ambos solvers, guardando todo de forma incremental y reanudable:

- resultados/crudos/resultados.csv: una fila por resolución (flush inmediato).
- resultados/soluciones/<config_id>_img<pos>_<solver>.npy: x' de las soluciones.
- resultados/soluciones/<config_id>_img<pos>_<solver>_traza.json: traza.
- resultados/logs/solver/<config_id>_img<pos>_<solver>.log: log nativo.

Las configuraciones son los pares (cada arquitectura final, EPS_BASE) y
(ARQ_BASE, cada épsilon final), sin duplicar la base.

Orden de ejecución: para cada imagen, para cada configuración, para
cada solver; el orden de los solvers se alterna por instancia
(Gurobi primero en instancias pares). Al reanudar se omiten las
resoluciones ya presentes en resultados.csv.

Uso:
  python scripts/etapa09_experimento.py --dry_run
  python scripts/etapa09_experimento.py --prueba --si
  python scripts/etapa09_experimento.py --threads 16
"""

import argparse
import csv
import datetime
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

try:
    import numpy as np
    import config
    from src import pipeline, utilidades
except ModuleNotFoundError as error:
    print(f"[ERROR] Faltana dependencias: {error}")
    sys.exit(1)

COLUMNAS = ["config_id", "arquitectura", "eps", "pos_imagen", "indice_test", "clase",
            "solver", "estado", "estado_crudo", "tiempo_s", "objetivo", "mejor_cota",
            "mipgap_pct", "nodos", "n_binarias", "n_inestables", "threads", "semilla",
            "limite_s", "fecha_hora"]

CONFIG_PRUEBA = {
    # Configuración mínima temporal para probar el flujo y la reanudación, no es la configuración final del experimento.
    "ARQUITECTURAS_FINAL": ["juguete"],
    "ARQ_BASE": "juguete",
    "EPS_FINAL": [0.02, 0.1, 0.2],
    "EPS_BASE": 0.1,
    "N_IMAGENES": 2,
    "LIMITE_S": 30.0,
}


def _fmt(valor):
    """Formatea un valor para el reporte: None se muestra como NA."""
    if valor is None:
        return "NA"
    if isinstance(valor, float):
        return f"{valor:.6g}"
    return str(valor)


def _fmt_duracion(segundos):
    """Formatea una duración en s, min u h."""
    if segundos < 90:
        return f"{segundos:.0f} s"
    if segundos < 5400:
        return f"{segundos / 60:.1f} min"
    return f"{segundos / 3600:.2f} h"


def cargar_configuracion(usar_prueba):
    """Devuelve el dict de configuración del experimento (real o de prueba)."""
    if usar_prueba:
        return dict(CONFIG_PRUEBA)
    try:
        import config_experimento as exp
    except ModuleNotFoundError:
        print("[ERROR] Falta config_experimento.py en la raíz del proyecto.")
        print("Completarlo tras la calibracion en la etapa 8.")
        sys.exit(1)
    return {
        "ARQUITECTURAS_FINAL": list(exp.ARQUITECTURAS_FINAL),
        "ARQ_BASE": exp.ARQ_BASE,
        "EPS_FINAL": [float(v) for v in exp.EPS_FINAL],
        "EPS_BASE": float(exp.EPS_BASE),
        "N_IMAGENES": int(exp.N_IMAGENES),
        "LIMITE_S": float(exp.LIMITE_S),
    }


def construir_configuraciones(cfg):
    """Pares (arq, eps) sin duplicar la configuración base."""
    configs = [(arq, cfg["EPS_BASE"]) for arq in cfg["ARQUITECTURAS_FINAL"]]
    for eps in cfg["EPS_FINAL"]:
        if (cfg["ARQ_BASE"], eps) not in configs:
            configs.append((cfg["ARQ_BASE"], eps))
    return configs


def id_config(arq, eps):
    """Identificador de configuración: arq=<nombre>_eps=<valor>."""
    return f"arq={arq}_eps={eps:g}"


def leer_hechos(ruta):
    """Claves (config_id, pos_imagen, solver) ya presentes en resultados.csv."""
    hechos = set()
    if not ruta.exists():
        return hechos
    with open(ruta, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            hechos.add((fila["config_id"], int(fila["pos_imagen"]), fila["solver"]))
    return hechos


def abrir_csv(ruta):
    """Abre resultados.csv en modo append; escribe encabezado si es nuevo."""
    existe = ruta.exists()
    archivo = open(ruta, "a", newline="", encoding="utf-8")
    escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS)
    if not existe:
        escritor.writeheader()
        archivo.flush()
    return archivo, escritor


def fila_desde_resultado(res, nombre_solver, id_cfg, threads, semilla, limite_s):
    """Fila del CSV para un solver a partir del resultado del pipeline."""
    r = res["resultados"][nombre_solver]
    info = res["info"]
    return {
        "config_id": id_cfg,
        "arquitectura": res["nombre"],
        "eps": res["eps"],
        "pos_imagen": res["posicion"],
        "indice_test": res["indice_test"],
        "clase": res["clase"],
        "solver": nombre_solver,
        "estado": r["estado"],
        "estado_crudo": r["estado_crudo"],
        "tiempo_s": r["tiempo_s"],
        "objetivo": r["objetivo"],
        "mejor_cota": r["mejor_cota"],
        "mipgap_pct": r["mipgap_pct"],
        "nodos": r["nodos"],
        "n_binarias": info["n_binarias"],
        "n_inestables": info["n_inestables_total"],
        "threads": threads,
        "semilla": semilla,
        "limite_s": limite_s,
        "fecha_hora": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def guardar_solucion(id_cfg, pos, nombre_solver, r):
    """Guarda xp (.npy, si hay solución) y traza (.json) de una resolución."""
    base = f"{id_cfg}_img{pos}_{nombre_solver}"
    if r["xp"] is not None:
        np.save(config.RUTA_SOLUCIONES / f"{base}.npy", r["xp"])
    with open(config.RUTA_SOLUCIONES / f"{base}_traza.json", "w", encoding="utf-8") as f:
        json.dump(r["traza"], f, indent=2)


def ejecutar_experimento(cfg, configs, threads, semilla, ruta_csv, hechos):
    """
    Recorre el plan, resuelve lo pendiente y persiste todo.

    Devuelve un dict con las estadísticas de la corrida.
    """

    archivo, escritor = abrir_csv(ruta_csv)
    total_instancias = len(configs) * cfg["N_IMAGENES"]
    total_pendientes = sum(1 for pos in range(cfg["N_IMAGENES"]) for arq, eps in configs for solver in ("gurobi", "cplex") if (id_config(arq, eps), pos, solver) not in hechos)
    inicio = time.perf_counter()
    nuevas = 0
    archivos_ok = True
    hay_otro = False
    indice = 0

    try:
        for pos in range(cfg["N_IMAGENES"]):
            for arq, eps in configs:
                id_cfg = id_config(arq, eps)
                # Alterna el orden de los solvers por instancia (paridad 0-based).
                orden = ("gurobi", "cplex") if indice % 2 == 0 else ("cplex", "gurobi")
                indice += 1
                pendientes = [s for s in orden if (id_cfg, pos, s) not in hechos]
                print("")
                print(f"--- Instancia {indice} de {total_instancias}: {id_cfg}, pos = {pos} (orden de solvers: {', '.join(orden)}) ---")
                if not pendientes:
                    print("    [omitida] ya está resuelta en resultados.csv")
                    continue
                for nombre_solver in pendientes:
                    res = pipeline.resolver_instancia(arq, eps, pos, cfg["LIMITE_S"], threads, semilla, solvers_nombres=(nombre_solver,), nombre_base=f"{id_cfg}_img{pos}")
                    r = res["resultados"][nombre_solver]
                    escritor.writerow(fila_desde_resultado(res, nombre_solver, id_cfg, threads, semilla, cfg["LIMITE_S"]))
                    archivo.flush()
                    guardar_solucion(id_cfg, pos, nombre_solver, r)
                    hechos.add((id_cfg, pos, nombre_solver))
                    nuevas += 1
                    if r["estado"] == "OTRO":
                        hay_otro = True

                    print(f"    [{nombre_solver}] estado={r['estado']} | tiempo={_fmt(r['tiempo_s'])} s | objetivo={_fmt(r['objetivo'])} | mipgap={_fmt(r['mipgap_pct'])} % | nodos={r['nodos']}")

                    base = f"{id_cfg}_img{pos}_{nombre_solver}"
                    rutas = [config.RUTA_SOLUCIONES / f"{base}_traza.json"]
                    if r["xp"] is not None:
                        rutas.append(config.RUTA_SOLUCIONES / f"{base}.npy")
                    if not all(ruta.exists() for ruta in rutas):
                        archivos_ok = False

                    transcurrido = time.perf_counter() - inicio
                    faltan = total_pendientes - nuevas
                    if nuevas > 0 and faltan > 0:
                        estimado = transcurrido / nuevas * faltan
                        print(f"    transcurrido: {_fmt_duracion(transcurrido)} | restante estimado: {_fmt_duracion(estimado)}")
    finally:
        archivo.close()
    return {
        "nuevas": nuevas,
        "total_pendientes": total_pendientes,
        "archivos_ok": archivos_ok,
        "hay_otro": hay_otro,
        "transcurrido": time.perf_counter() - inicio,
    }


def main():
    parser = argparse.ArgumentParser(description="ETAPA 9: experimento final")
    parser.add_argument("--dry_run", action="store_true",              help="mostrar el plan y el peor caso sin resolver nada")
    parser.add_argument("--si",      action="store_true",              help="no pedir confirmación")
    parser.add_argument("--prueba",  action="store_true",              help="usar la configuración mínima temporal (juguete, 2 imágenes, 30 s)")
    parser.add_argument("--threads", type=int, default=None,           help="threads para los solvers (por defecto: núcleos físicos)")
    parser.add_argument("--semilla", type=int, default=config.SEMILLA)
    args = parser.parse_args()

    utilidades.crear_carpetas()
    utilidades.iniciar_log("etapa09_experimento")
    utilidades.fijar_semillas(config.SEMILLA)
    threads = args.threads if args.threads is not None else utilidades.obtener_threads()
    if threads < 1:
        parser.error("--threads debe ser >= 1")

    cfg = cargar_configuracion(args.prueba)
    configs = construir_configuraciones(cfg)
    ruta_csv = config.RUTA_CRUDOS / "resultados.csv"

    print("=" * 64)
    print("ETAPA 9: EXPERIMENTO FINAL")
    print("=" * 64)
    print(f"Configuración: {'PRUEBA (mínima temporal)' if args.prueba else 'config_experimento.py'}")
    print(f"threads: {threads} | semilla: {args.semilla} | límite: {cfg['LIMITE_S']:.0f} s | N_IMAGENES: {cfg['N_IMAGENES']}")

    verificaciones = []

    arqs_usadas = sorted({arq for arq, _ in configs})
    faltan = [arq for arq in arqs_usadas if arq not in config.ARQUITECTURAS or not (config.RUTA_MODELOS / f"{arq}.pt").exists()]
    ruta_seleccion = config.RUTA_MODELOS / "imagenes_seleccionadas.json"
    n_seleccion = 0

    if ruta_seleccion.exists():
        with open(ruta_seleccion, encoding="utf-8") as f:
            n_seleccion = len(json.load(f))
    base_ok = (cfg["ARQ_BASE"] in cfg["ARQUITECTURAS_FINAL"] and any(abs(cfg["EPS_BASE"] - eps) < 1e-12 for eps in cfg["EPS_FINAL"]))

    if not ruta_seleccion.exists():
        print("[ERROR] Falta imagenes_seleccionadas.json. Ejecutar la etapa 2.")
        verificaciones.append(("Existe imagenes_seleccionadas.json", False))
    elif faltan:
        print(f"[ERROR] Faltan modelos: {faltan}. Ejecutar la etapa 1.")
        verificaciones.append(("Todos los modelos de las configuraciones existen", False))
    elif not 1 <= cfg["N_IMAGENES"] <= n_seleccion:
        print(f"[ERROR] N_IMAGENES debe estar entre 1 y {n_seleccion}.")
        verificaciones.append((f"N_IMAGENES válido (1..{n_seleccion})", False))
    elif not base_ok:
        print("[ERROR] ARQ_BASE debe estar en ARQUITECTURAS_FINAL y EPS_BASE en EPS_FINAL.")
        verificaciones.append(("ARQ_BASE está en ARQUITECTURAS_FINAL y EPS_BASE en EPS_FINAL", False))
    else:
        total_instancias = len(configs) * cfg["N_IMAGENES"]
        total_milps = total_instancias * 2
        hechos = leer_hechos(ruta_csv)
        pendientes = sum(1 for pos in range(cfg["N_IMAGENES"]) for arq, eps in configs for solver in ("gurobi", "cplex") if (id_config(arq, eps), pos, solver) not in hechos)

        print("")
        print(f"Configuraciones ({len(configs)}):")
        for arq, eps in configs:
            print(f"  {id_config(arq, eps)}")
        print("")
        print(f"Instancias: {len(configs)} configuraciones × {cfg['N_IMAGENES']} imágenes = {total_instancias}")
        print(f"MILPs: {total_instancias} instancias × 2 solvers = {total_milps}")
        print(f"Peor caso de tiempo: {total_milps} × {cfg['LIMITE_S']:.0f} s = {total_milps * cfg['LIMITE_S'] / 3600:.2f} h")

        if hechos:
            print(f"Filas ya presentes: {len(hechos)} | MILPs pendientes: {pendientes} (peor caso pendiente: {pendientes * cfg['LIMITE_S'] / 3600:.2f} h)")

        verificaciones.append((f"Plan construido: {len(configs)} configuraciones y {total_milps} MILPs", len(configs) >= 1 and total_milps > 0 and (args.prueba or len(configs) == 5)))

        if args.dry_run:
            print("")
            print("Modo --dry_run: no se resuelve nada.")
        elif pendientes == 0:
            print("")
            print("No hay MILPs pendientes: todas las resoluciones ya están en el CSV.")
            verificaciones.append(("Todas las resoluciones del plan están en resultados.csv", True))
        else:
            if not args.si:
                respuesta = input("¿Continuar con el experimento? [s/N]: ").strip().lower()
                if respuesta not in ("s", "si", "y", "yes"):
                    print("Cancelado por el usuario.")
                    errores = utilidades.reporte_validacion(verificaciones)
                    utilidades.cerrar_log()
                    return 1 if errores > 0 else 0

            stats = ejecutar_experimento(cfg, configs, threads, args.semilla, ruta_csv, hechos)
            print("")
            print(f"Resoluciones nuevas: {stats['nuevas']} | tiempo total: {_fmt_duracion(stats['transcurrido'])}")
            print(f"CSV: {ruta_csv}")

            verificaciones.append((f"Se resolvieron los MILPs pendientes ({stats['total_pendientes']})", stats["nuevas"] == stats["total_pendientes"]))
            hechos_final = leer_hechos(ruta_csv)
            completas = all((id_config(arq, eps), pos, solver) in hechos_final for pos in range(cfg["N_IMAGENES"]) for arq, eps in configs for solver in ("gurobi", "cplex"))
            verificaciones.append(("Todas las resoluciones del plan están en resultados.csv", completas))
            verificaciones.append(("Se guardaron los .npy y las trazas de cada resolución", stats["archivos_ok"]))
            verificaciones.append(("Ninguna resolución nueva quedó con estado OTRO", not stats["hay_otro"]))

            if stats["hay_otro"]:
                print("[AVISO] Hay estados OTRO; revisar resultados/logs/solver/.")

            # 
            # Recomendaciones para la corrida final:
            #   - No usar el equipo para otras tareas pesadas durante la corrida.
            #   - Evitar la suspensión/pausa automática del equipo.
            #   - Si se interrumpe, relanzar: se reanuda sin repetir resoluciones.

    errores = utilidades.reporte_validacion(verificaciones)
    utilidades.cerrar_log()
    return 1 if errores > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
