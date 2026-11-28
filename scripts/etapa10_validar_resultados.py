"""ETAPA 10: validación final de todos los ejemplos adversariales.

Para cada fila de resultados/crudos/resultados.csv con solución (.npy guardado)
valida el x' contra el MLP real en float64 con src.validacion.validar_adversarial
y guarda resultados/crudos/validacion.csv. Después revisa la consistencia entre
solvers. No importa los solvers: solo necesita torch, torchvision y numpy.

Si hay soluciones inválidas o inconsistencias el script SOLO reporta: no corrige nada.

Uso:
  python scripts/etapa10_validar_resultados.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

try:
    import numpy as np
    import config
    from src import datos, modelos, utilidades, validacion
except ModuleNotFoundError as error:
    print(f"[ERROR] Faltan dependencias: {error}")
    sys.exit(1)

COLUMNAS = ["config_id", "arquitectura", "eps", "pos_imagen", "indice_test", "clase",
            "solver", "estado", "objetivo", "clase_predicha", "margen", "norma_inf",
            "es_adversarial", "dentro_de_eps", "valido", "dif_norma_objetivo"]

ESTADOS_CON_SOLUCION = ("OPTIMO", "LIMITE_TIEMPO_CON_SOLUCION")
TOL_OBJETIVOS = 1e-4   # diferencia máxima de objetivos entre dos resoluciones OPTIMO


def _fmt(valor):
    """Formatea un valor para el reporte: None se muestra como NA."""
    if valor is None:
        return "NA"
    if isinstance(valor, float):
        return f"{valor:.6g}"
    return str(valor)


def _num(texto):
    """Convierte un campo del CSV a float; vacío -> None."""
    return float(texto) if texto not in ("", None) else None


def leer_resultados(ruta):
    """Lee resultados.csv y devuelve una lista de dicts con los tipos ya convertidos."""
    filas = []
    with open(ruta, newline="", encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            fila["eps"] = float(fila["eps"])
            fila["pos_imagen"] = int(fila["pos_imagen"])
            fila["indice_test"] = int(fila["indice_test"])
            fila["clase"] = int(fila["clase"])
            fila["objetivo"] = _num(fila["objetivo"])
            fila["mejor_cota"] = _num(fila["mejor_cota"])
            filas.append(fila)
    return filas


def validar_filas(filas, x_test, y_test, seleccion):
    """Valida el .npy de cada fila con solución contra su MLP real.

    Devuelve (filas_validadas, n_sin_npy, n_id_incorrectos), donde cada fila
    validada es el dict de salida de validar_adversarial más los identificadores.
    """
    modelos_cargados = {}
    salida = []
    n_sin_npy = 0
    n_id_incorrectos = 0

    for fila in filas:
        base = f"{fila['config_id']}_img{fila['pos_imagen']}_{fila['solver']}"
        ruta_npy = config.RUTA_SOLUCIONES / f"{base}.npy"
        if fila["estado"] in ESTADOS_CON_SOLUCION and not ruta_npy.exists():
            n_sin_npy += 1
            print(f"  [ERROR] Falta {ruta_npy.name} (estado {fila['estado']})")
        if not ruta_npy.exists():
            continue

        # Los identificadores de la fila deben coincidir con la selección de imágenes y con MNIST.
        sel = seleccion[fila["pos_imagen"]]
        if sel["indice_test"] != fila["indice_test"] or sel["clase"] != fila["clase"] or int(y_test[fila["indice_test"]]) != fila["clase"]:
            n_id_incorrectos += 1
            print(f"  [ERROR] {base}: indice_test/clase no coinciden con imagenes_seleccionadas.json / MNIST")

        if fila["arquitectura"] not in modelos_cargados:
            modelos_cargados[fila["arquitectura"]] = modelos.cargar_modelo(fila["arquitectura"])
        red = modelos_cargados[fila["arquitectura"]]

        xp = np.load(ruta_npy)
        x = x_test[fila["indice_test"]]
        v = validacion.validar_adversarial(red, x, fila["clase"], xp, fila["eps"])
        dif = abs(v["norma_inf"] - fila["objetivo"]) if fila["objetivo"] is not None else None
        salida.append({
            "config_id": fila["config_id"], "arquitectura": fila["arquitectura"], "eps": fila["eps"],
            "pos_imagen": fila["pos_imagen"], "indice_test": fila["indice_test"], "clase": fila["clase"],
            "solver": fila["solver"], "estado": fila["estado"], "objetivo": fila["objetivo"],
            "clase_predicha": v["clase_predicha"], "margen": v["margen"], "norma_inf": v["norma_inf"],
            "es_adversarial": v["es_adversarial"], "dentro_de_eps": v["dentro_de_eps"],
            "valido": v["valido"], "dif_norma_objetivo": dif,
        })
    return salida, n_sin_npy, n_id_incorrectos


def guardar_validacion(filas, ruta):
    """Escribe validacion.csv (valores no aplicables quedan vacíos)."""
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUMNAS)
        escritor.writeheader()
        for fila in filas:
            escritor.writerow({k: ("" if fila[k] is None else fila[k]) for k in COLUMNAS})


def revisar_consistencia(filas):
    """Consistencia entre solvers por instancia (config_id, pos_imagen).

    Reglas del prompt: INFACTIBLE en un solver y solución en el otro, u OPTIMO
    en ambos con |diferencia de objetivos| > 1e-4 -> INCONSISTENCIA.
    Regla adicional (lógica): la mejor cota de un solver no puede superar el
    objetivo hallado por el otro.
    Devuelve la lista de (clave, estado_g, estado_c, texto, es_inconsistencia).
    """
    grupos = {}
    for fila in filas:
        grupos.setdefault((fila["config_id"], fila["pos_imagen"]), {})[fila["solver"]] = fila

    resultado = []
    for clave, por_solver in grupos.items():
        g, c = por_solver.get("gurobi"), por_solver.get("cplex")
        if g is None or c is None:
            resultado.append((clave, g and g["estado"], c and c["estado"], "falta un solver", True))
            continue
        con_sol = lambda r: r["estado"] in ESTADOS_CON_SOLUCION
        texto, malo = "consistente", False

        if (g["estado"] == "INFACTIBLE" and con_sol(c)) or (c["estado"] == "INFACTIBLE" and con_sol(g)):
            texto, malo = "INCONSISTENCIA: un solver dice INFACTIBLE y el otro halló solución", True
        elif g["estado"] == "OPTIMO" and c["estado"] == "OPTIMO":
            dif = abs(g["objetivo"] - c["objetivo"])
            texto = f"|dif objetivos| = {dif:.2e}"
            if dif > TOL_OBJETIVOS:
                texto, malo = "INCONSISTENCIA: " + texto + f" > {TOL_OBJETIVOS:g}", True
        elif con_sol(g) and con_sol(c):
            texto = "con solución en ambos (límite de tiempo): comparables solo por cota"
        else:
            texto = "no comparable (sin solución o sin certificado en algún solver)"

        # Regla adicional: cota inferior de uno <= objetivo del otro.
        for a, b in ((g, c), (c, g)):
            if a["mejor_cota"] is not None and b["objetivo"] is not None and a["mejor_cota"] > b["objetivo"] + config.TOL_VALIDACION:
                texto, malo = f"INCONSISTENCIA: cota de {a['solver']} ({a['mejor_cota']:.8g}) > objetivo de {b['solver']} ({b['objetivo']:.8g})", True
        resultado.append((clave, g["estado"], c["estado"], texto, malo))
    return resultado


def revisar_entre_epsilon(filas):
    """Consistencia entre configuraciones con distinto ε para la misma (arquitectura, imagen).

    [EXACTO] El óptimo t* no depende de ε mientras ε >= t* (la caja solo acota la búsqueda), luego:
    - todas las resoluciones OPTIMO de una misma (arquitectura, imagen) tienen el mismo objetivo;
    - si hay INFACTIBLE con ε, ninguna solución de esa (arquitectura, imagen) tiene objetivo <= ε.
    Devuelve la lista de textos de inconsistencias (vacía si todo está bien).
    """
    grupos = {}
    for fila in filas:
        grupos.setdefault((fila["arquitectura"], fila["pos_imagen"]), []).append(fila)

    problemas = []
    for (arq, pos), grupo in grupos.items():
        optimos = [f for f in grupo if f["estado"] == "OPTIMO"]
        if optimos:
            objetivos = [f["objetivo"] for f in optimos]
            if max(objetivos) - min(objetivos) > TOL_OBJETIVOS:
                problemas.append(f"{arq} img{pos}: objetivos OPTIMO distintos entre ε: {sorted(set(round(o, 8) for o in objetivos))}")
        for inf in (f for f in grupo if f["estado"] == "INFACTIBLE"):
            for f in grupo:
                if f["objetivo"] is not None and f["objetivo"] <= inf["eps"] + config.TOL_VALIDACION:
                    problemas.append(f"{arq} img{pos}: INFACTIBLE con ε={inf['eps']:g} pero {f['config_id']} ({f['solver']}) halló objetivo {f['objetivo']:.6g} <= ε")
    return problemas


def main():
    parser = argparse.ArgumentParser(description="ETAPA 10: validación final de los adversariales")
    parser.add_argument("--resultados", default=str(config.RUTA_CRUDOS / "resultados.csv"), help="CSV de la etapa 9")
    parser.add_argument("--salida",     default=str(config.RUTA_CRUDOS / "validacion.csv"), help="CSV de salida")
    args = parser.parse_args()

    utilidades.crear_carpetas()
    utilidades.iniciar_log("etapa10_validar_resultados")
    utilidades.fijar_semillas(config.SEMILLA)

    print("=" * 64)
    print("ETAPA 10: VALIDACIÓN FINAL DE LOS EJEMPLOS ADVERSARIALES")
    print("=" * 64)

    ruta_resultados = Path(args.resultados)
    ruta_seleccion = config.RUTA_MODELOS / "imagenes_seleccionadas.json"
    if not ruta_resultados.exists() or not ruta_seleccion.exists():
        print(f"[ERROR] Faltan {ruta_resultados} o {ruta_seleccion}. Ejecutar las etapas 2 y 9.")
        utilidades.reporte_validacion([("Existen resultados.csv e imagenes_seleccionadas.json", False)])
        utilidades.cerrar_log()
        return 1

    filas = leer_resultados(ruta_resultados)
    with open(ruta_seleccion, encoding="utf-8") as f:
        seleccion = json.load(f)
    # Mismo tratamiento que el pipeline: píxeles float32 de torchvision pasados a float64.
    _, _, X_test, y_test = datos.cargar_mnist(1.0)
    x_test = X_test.numpy().astype(np.float64)
    y_test = y_test.numpy()
    print(f"Filas en resultados.csv: {len(filas)}")

    # ------------------------------------------------------------ Validación
    print("")
    print("-" * 64)
    print("VALIDACIÓN DE CADA SOLUCIÓN CONTRA LA RED REAL (float64)")
    print("-" * 64)
    validadas, n_sin_npy, n_id_incorrectos = validar_filas(filas, x_test, y_test, seleccion)
    guardar_validacion(validadas, Path(args.salida))

    print(f"{'config_id':<24}{'img':>4} {'solver':<7}{'estado':<28}{'margen':>12}{'norma_inf':>11}{'|norma-obj|':>12}  valido")
    for v in validadas:
        print(f"{v['config_id']:<24}{v['pos_imagen']:>4} {v['solver']:<7}{v['estado']:<28}{v['margen']:>+12.3e}{v['norma_inf']:>11.6f}{_fmt(v['dif_norma_objetivo']):>12}  {v['valido']}")
    print(f"CSV guardado en: {args.salida}")

    invalidas = [v for v in validadas if not v["valido"]]
    print("")
    print(f"Total de soluciones: {len(validadas)} | válidas: {len(validadas) - len(invalidas)} | inválidas: {len(invalidas)}")
    for v in invalidas:
        print(f"  [INVÁLIDA] {v['config_id']} img{v['pos_imagen']} {v['solver']}: margen={v['margen']:+.3e} | norma_inf={v['norma_inf']:.8f} | eps={v['eps']:g} | es_adversarial={v['es_adversarial']} | dentro_de_eps={v['dentro_de_eps']}")

    # ----------------------------------------------------------- Consistencia
    print("")
    print("-" * 64)
    print("CONSISTENCIA ENTRE SOLVERS (por instancia)")
    print("-" * 64)
    consistencia = revisar_consistencia(filas)
    for (config_id, pos), est_g, est_c, texto, malo in consistencia:
        print(f"{'[INCONSISTENCIA]' if malo else '[ok]':<17}{config_id:<24}img{pos} gurobi={est_g}, cplex={est_c} -> {texto}")
    n_inconsistentes = sum(1 for *_, malo in consistencia if malo)

    print("")
    print("-" * 64)
    print("VERIFICACIONES ADICIONALES (no pedidas en el prompt)")
    print("-" * 64)
    problemas_eps = revisar_entre_epsilon(filas)
    for p in problemas_eps:
        print(f"  [INCONSISTENCIA] {p}")
    if not problemas_eps:
        print("  Entre distintos ε de la misma (arquitectura, imagen): sin contradicciones.")

    sobrepasa = [v for v in validadas if v["objetivo"] is not None and v["norma_inf"] > v["objetivo"] + config.TOL_VALIDACION]
    optimos_difieren = [v for v in validadas if v["estado"] == "OPTIMO" and v["dif_norma_objetivo"] is not None and v["dif_norma_objetivo"] > config.TOL_VALIDACION]
    for v in sobrepasa + optimos_difieren:
        print(f"  [AVISO] {v['config_id']} img{v['pos_imagen']} {v['solver']}: norma real {v['norma_inf']:.10f} vs objetivo del solver {v['objetivo']:.10f}")
    dif_max = max((v["dif_norma_objetivo"] for v in validadas if v["dif_norma_objetivo"] is not None), default=0.0)
    print(f"  Máxima diferencia |norma real - objetivo del MILP| = {dif_max:.3e}")

    # ----------------------------------------------------------------- Reporte
    verificaciones = [
        ("Toda fila con solución tiene su .npy", n_sin_npy == 0),
        ("Identificadores (indice_test, clase) coinciden con la selección y con MNIST", n_id_incorrectos == 0),
        (f"Todas las soluciones son válidas ({len(validadas) - len(invalidas)} de {len(validadas)})", len(invalidas) == 0 and len(validadas) > 0),
        (f"Consistencia entre solvers: {n_inconsistentes} inconsistencias en {len(consistencia)} instancias", n_inconsistentes == 0),
        ("Consistencia entre distintos ε (mismo t* si OPTIMO; INFACTIBLE implica t* > ε)", len(problemas_eps) == 0),
        ("La norma real de cada solución no supera el objetivo del MILP", len(sobrepasa) == 0),
        ("En OPTIMO, la norma real coincide con el objetivo del MILP (tol 1e-6)", len(optimos_difieren) == 0),
    ]
    errores = utilidades.reporte_validacion(verificaciones)
    if invalidas or n_inconsistentes or problemas_eps:
        print("[AVISO] Hay soluciones inválidas o inconsistencias: se reportan sin corregir nada. Revisar con el equipo antes de continuar.")
    utilidades.cerrar_log()
    return 1 if errores > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
