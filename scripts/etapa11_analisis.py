"""ETAPA 11: análisis de los resultados (tablas y gráficos).

Lee resultados/crudos/resultados.csv (etapa 9) y resultados/crudos/validacion.csv
(etapa 10) y produce:

- Tabla A (detalle por instancia), Tabla B (resumen por configuración y solver) y
  Tabla C (Gurobi vs CPLEX por instancia) en resultados/tablas/, como CSV y .md.
- Gráficos en resultados/graficos/: la evolución del incumbente y la mejor cota
  en el tiempo (uno por configuración e imagen, con ambos solvers superpuestos) y
  las barras del tiempo mediano por configuración y solver.

Termina con la sección "Limitaciones y notas" y el REPORTE DE VALIDACIÓN.
No resuelve nada ni importa los solvers: solo necesita pandas y matplotlib.

Uso:
  python scripts/etapa11_analisis.py
  python scripts/etapa11_analisis.py --tiempo_lineal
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
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")   # sin ventanas: también corre en un servidor
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    import config
    from src import utilidades
except ModuleNotFoundError as error:
    print(f"[ERROR] Faltan dependencias: {error}")
    sys.exit(1)

ORDEN_SOLVERS = ("gurobi", "cplex")
NOMBRE_SOLVER = {"gurobi": "Gurobi", "cplex": "CPLEX"}
T_MIN = 1e-3   # s; las trazas pueden partir en t = 0 y el eje logarítmico no lo admite

# [DECISIÓN DE DISEÑO] Paleta de referencia (modo claro): el color sigue al solver,
# no a su posición (Gurobi = slot 1 azul, CPLEX = slot 2 naranja). Además de color,
# el incumbente va en línea continua y la cota en trazos, y siempre hay leyenda.
COLOR_SOLVER = {"gurobi": "#2a78d6", "cplex": "#eb6834"}
SUPERFICIE, TINTA, TINTA_2 = "#fcfcfb", "#0b0b0b", "#52514e"
TINTA_APAGADA, REJILLA, EJE = "#898781", "#e1e0d9", "#c3c2b7"

COLUMNAS_A = ["config_id", "pos_imagen", "indice_test", "clase", "solver", "estado", "tiempo_s",
              "mipgap_pct", "objetivo", "mejor_cota", "nodos", "valido"]

NOTAS_C = ("razon_tiempos = tiempo de CPLEX / tiempo de Gurobi. Un límite de tiempo censura el tiempo real "
           "(es al menos el límite), por eso razon_tipo indica si la razón es exacta, una cota inferior "
           "(CPLEX llegó al límite), una cota superior (Gurobi llegó al límite) o indeterminada (ambos). "
           "dif_objetivo_abs = |objetivo CPLEX - objetivo Gurobi| (mejores incumbentes).")


# ------------------------------------------------------------------ utilidades de formato
def _celda(valor):
    """Texto de una celda: valores no aplicables se escriben NA."""
    if pd.isna(valor):
        return "NA"
    if isinstance(valor, (float, np.floating)):
        return f"{valor:.6g}"
    return str(valor)


def formatear(df):
    """DataFrame de textos (NA donde no aplica) para imprimir o escribir en Markdown."""
    return pd.DataFrame([[_celda(v) for v in fila] for fila in df.itertuples(index=False)], columns=df.columns)


def a_markdown(df, titulo, descripcion):
    """Tabla en Markdown legible."""
    t = formatear(df)
    lineas = [f"# {titulo}", "", descripcion, "",
              "| " + " | ".join(t.columns) + " |", "|" + "|".join(["---"] * len(t.columns)) + "|"]
    lineas += ["| " + " | ".join(fila) + " |" for fila in t.itertuples(index=False)]
    return "\n".join(lineas) + "\n"


def guardar_tabla(df, ruta_base, titulo, descripcion):
    """Escribe <ruta_base>.csv y <ruta_base>.md; devuelve las dos rutas."""
    ruta_csv, ruta_md = Path(f"{ruta_base}.csv"), Path(f"{ruta_base}.md")
    df.to_csv(ruta_csv, index=False, na_rep="NA")
    ruta_md.write_text(a_markdown(df, titulo, descripcion), encoding="utf-8")
    return ruta_csv, ruta_md


def imprimir_tabla(df, abreviar=False):
    """Imprime una tabla en consola (con los estados abreviados si hace falta ancho)."""
    t = formatear(df)
    if abreviar:
        t = t.replace({"LIMITE_TIEMPO_CON_SOLUCION": "LIM_CON_SOL", "LIMITE_TIEMPO_SIN_SOLUCION": "LIM_SIN_SOL"})
    print(t.to_string(index=False))


def _fmt_tiempo(v):
    return f"{v:.2f}" if v < 10 else f"{v:.1f}" if v < 100 else f"{v:.0f}"


# ------------------------------------------------------------------ datos y tablas
def cargar_datos(ruta_resultados, ruta_validacion):
    """Lee resultados.csv, le agrega la columna `valido` de validacion.csv (NA si no hay) y lo ordena.

    El orden de las configuraciones es el de aparición en resultados.csv (la base primero);
    dentro de cada una, por imagen y con Gurobi antes que CPLEX.
    """
    res = pd.read_csv(ruta_resultados)
    if Path(ruta_validacion).exists():
        val = pd.read_csv(ruta_validacion)[["config_id", "pos_imagen", "solver", "valido"]]
        val["valido"] = val["valido"].astype(str)
        res = res.merge(val, on=["config_id", "pos_imagen", "solver"], how="left")
    else:
        res["valido"] = np.nan
    res["valido"] = res["valido"].fillna("NA")
    rango = {c: i for i, c in enumerate(dict.fromkeys(res["config_id"]))}
    res["_c"] = res["config_id"].map(rango)
    res["_s"] = res["solver"].map({s: i for i, s in enumerate(ORDEN_SOLVERS)})
    return res.sort_values(["_c", "pos_imagen", "_s"]).drop(columns=["_c", "_s"]).reset_index(drop=True)


def tabla_a(res):
    """Tabla A: detalle por instancia y solver (`valido` viene de la etapa 10)."""
    return res[COLUMNAS_A].copy()


def tabla_b(res):
    """Tabla B: resumen por configuración y solver.

    El MIPGap medio solo incluye resoluciones con incumbente y el objetivo medio solo
    donde hay adversarial (el promedio ignora los NA). [EXACTO] Con límite de tiempo el
    tiempo medido está censurado en el límite: la media queda sesgada hacia abajo y es
    más informativa la mediana junto con n_limite_tiempo.
    """
    filas = []
    for (cfg, solver), g in res.groupby(["config_id", "solver"], sort=False):
        filas.append({
            "config_id": cfg, "arquitectura": g["arquitectura"].iloc[0], "eps": g["eps"].iloc[0], "solver": solver,
            "n_imagenes": len(g),
            "n_optimo": int((g["estado"] == "OPTIMO").sum()),
            "n_infactible": int((g["estado"] == "INFACTIBLE").sum()),
            "n_limite_tiempo": int(g["estado"].str.startswith("LIMITE_TIEMPO").sum()),
            "n_otro": int((g["estado"] == "OTRO").sum()),
            "tiempo_medio_s": g["tiempo_s"].mean(), "tiempo_mediano_s": g["tiempo_s"].median(),
            "mipgap_medio_pct": g["mipgap_pct"].mean(), "objetivo_medio": g["objetivo"].mean(),
        })
    return pd.DataFrame(filas)


def tabla_c(res):
    """Tabla C: Gurobi vs CPLEX por instancia (config_id, imagen).

    [EXACTO] razon_tiempos = tiempo_cplex / tiempo_gurobi. Si un solver llega al límite, su
    tiempo real es >= el medido: la razón pasa a ser una cota (razon_tipo).
    [DECISIÓN DE DISEÑO] mas_rapido es 'gurobi', 'cplex' o 'empate'; si ambos llegan al límite
    es 'empate (ambos al límite)'.
    """
    nan = np.nan
    filas = []
    for (cfg, pos), g in res.groupby(["config_id", "pos_imagen"], sort=False):
        por = g.set_index("solver").to_dict("index")
        gu, cp = por.get("gurobi"), por.get("cplex")
        meta = gu or cp
        tg = gu["tiempo_s"] if gu else nan
        tc = cp["tiempo_s"] if cp else nan
        og = gu["objetivo"] if gu else nan
        oc = cp["objetivo"] if cp else nan
        lim_g = bool(gu) and str(gu["estado"]).startswith("LIMITE_TIEMPO")
        lim_c = bool(cp) and str(cp["estado"]).startswith("LIMITE_TIEMPO")

        razon = tc / tg if (pd.notna(tg) and pd.notna(tc) and tg > 0) else nan
        tipo = ("indeterminada" if lim_g and lim_c else "cota inferior" if lim_c
                else "cota superior" if lim_g else "exacta") if pd.notna(razon) else nan
        if pd.isna(tg) or pd.isna(tc):
            rapido = nan
        elif lim_g and lim_c:
            rapido = "empate (ambos al límite)"
        else:
            rapido = "gurobi" if tg < tc else "cplex" if tc < tg else "empate"
        filas.append({
            "config_id": cfg, "pos_imagen": pos, "indice_test": meta["indice_test"], "clase": meta["clase"],
            "estado_gurobi": gu["estado"] if gu else nan, "estado_cplex": cp["estado"] if cp else nan,
            "tiempo_gurobi_s": tg, "tiempo_cplex_s": tc, "razon_tiempos": razon, "razon_tipo": tipo,
            "objetivo_gurobi": og, "objetivo_cplex": oc,
            "dif_objetivo_abs": abs(og - oc) if (pd.notna(og) and pd.notna(oc)) else nan,
            "mas_rapido": rapido,
        })
    return pd.DataFrame(filas)


# ------------------------------------------------------------------ gráficos
def _estilo_ejes(ax):
    """Ejes recesivos: sin marco superior/derecho, rejilla fina y continua."""
    ax.set_facecolor(SUPERFICIE)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(EJE)
        ax.spines[lado].set_linewidth(1)
    ax.tick_params(colors=TINTA_APAGADA, labelsize=8.5, length=3, width=1)
    ax.tick_params(which="minor", colors=EJE, length=2, width=0.8)
    ax.grid(True, axis="y", color=REJILLA, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def _serie(traza, fila):
    """Arreglos (t, incumbente, cota) de una traza, con NaN donde falta el dato.

    Se agrega un punto final en `tiempo_s` con el resultado del solver (o con el último valor
    conocido si no hay) para que las líneas lleguen hasta el final aunque la resolución haya
    sido instantánea o infactible.
    """
    t = [max(float(p[0]), T_MIN) for p in traza]
    inc = [np.nan if p[1] is None else float(p[1]) for p in traza]
    cota = [np.nan if p[2] is None else float(p[2]) for p in traza]
    t_fin = max(float(fila["tiempo_s"]), T_MIN)
    inc_fin = fila["objetivo"] if pd.notna(fila["objetivo"]) else next((v for v in reversed(inc) if not np.isnan(v)), np.nan)
    cota_fin = fila["mejor_cota"] if pd.notna(fila["mejor_cota"]) else next((v for v in reversed(cota) if not np.isnan(v)), np.nan)
    if not t or t_fin > t[-1] + 1e-9:
        t.append(t_fin); inc.append(float(inc_fin)); cota.append(float(cota_fin))
    return np.array(t), np.array(inc), np.array(cota)


def _texto_resultado(fila):
    """Resultado de un solver en español legible, para el subtítulo de los gráficos."""
    s, e, t = NOMBRE_SOLVER[fila["solver"]], fila["estado"], _fmt_tiempo(fila["tiempo_s"])
    if e == "OPTIMO":
        return f"{s}: óptimo en {t} s"
    if e == "INFACTIBLE":
        return f"{s}: infactible (robusto) en {t} s"
    if e == "LIMITE_TIEMPO_CON_SOLUCION":
        brecha = f", brecha {fila['mipgap_pct']:.1f} %" if pd.notna(fila["mipgap_pct"]) else ""
        return f"{s}: límite de tiempo ({t} s){brecha}"
    if e == "LIMITE_TIEMPO_SIN_SOLUCION":
        return f"{s}: límite de tiempo ({t} s), sin solución"
    return f"{s}: {e} en {t} s"


def _datos_por_solver(g, dir_soluciones):
    """Serie (t, incumbente, cota), fila del CSV y nº de puntos de la traza de cada solver de una instancia."""
    cfg, pos = g["config_id"].iloc[0], int(g["pos_imagen"].iloc[0])
    datos = {}
    for solver in ORDEN_SOLVERS:
        sub = g[g["solver"] == solver]
        if sub.empty:
            continue
        fila = sub.iloc[0]
        ruta_traza = Path(dir_soluciones) / f"{cfg}_img{pos}_{solver}_traza.json"
        traza = json.loads(ruta_traza.read_text(encoding="utf-8")) if ruta_traza.exists() else []
        t, inc, cota = _serie(traza, fila)
        datos[solver] = {"t": t, "inc": inc, "cota": cota, "fila": fila, "n": len(traza)}
    return datos


def _encabezado(fig, alto, meta, pos, datos, nota=None):
    """Título, subtítulo con el resultado de cada solver, nota opcional y leyenda (el color identifica al solver)."""
    fig.text(0.015, 1 - 0.18 / alto, f"{meta['arquitectura']} · ε = {float(meta['eps']):g} · imagen {pos} (test #{int(meta['indice_test'])}, clase {int(meta['clase'])})",
             fontsize=11.5, fontweight="bold", color=TINTA, va="top")
    fig.text(0.015, 1 - 0.52 / alto, "   ·   ".join(_texto_resultado(d["fila"]) for d in datos.values()), fontsize=9, color=TINTA_2, va="top")
    if nota:   # línea extra del encabezado, fuera de los ejes: nunca queda bajo las curvas
        fig.text(0.015, 1 - 0.78 / alto, nota, fontsize=8.5, color=TINTA_2, va="top")
    handles = [Line2D([0], [0], color=COLOR_SOLVER[s], linewidth=2, label=NOMBRE_SOLVER[s]) for s in datos]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 1 - 0.12 / alto), ncol=len(handles),
               frameon=False, fontsize=9, labelcolor=TINTA_2, handlelength=1.6)


def grafico_evolucion(g, dir_soluciones, ruta_png, tiempo_lineal=False):
    """Evolución del incumbente y de la mejor cota en el tiempo para una (configuración, imagen).

    [DECISIÓN DE DISEÑO] Dos paneles apilados con el mismo eje de tiempo: arriba el incumbente (la mejor
    solución encontrada, que baja hacia t*) y abajo la mejor cota inferior (que sube hacia t*). Cada panel
    tiene su propia escala vertical, de modo que los dos se leen bien, y una sola curva por solver (el color
    identifica al solver). Si ningún solver halló solución (INFACTIBLE) queda solo el panel de la cota, con ε
    como referencia. El eje de tiempo es logarítmico por defecto y empieza cerca del primer evento (--tiempo_lineal
    lo cambia). Si todas las trazas tienen a lo sumo 3 puntos (resolución casi instantánea: la traza se registra
    como máximo una vez por segundo, así que solo quedan el inicio, el final y, si dura más de 1 s, una muestra
    intermedia) se agrega una línea de subtítulo que lo avisa, en el encabezado y no sobre las curvas.
    Funciona también con resoluciones infactibles o sin traza.
    """
    pos = int(g["pos_imagen"].iloc[0])
    meta = g.iloc[0]
    eps = float(meta["eps"])
    datos = _datos_por_solver(g, dir_soluciones)
    instantaneo = max(d["n"] for d in datos.values()) <= 3

    hay_inc = any((~np.isnan(d["inc"])).any() for d in datos.values())
    mejor = g["objetivo"].min()   # mejor solución conocida entre los dos solvers (t*)
    if pd.notna(mejor):
        ref, etiqueta_ref = float(mejor), f"t* = {mejor:.4g}"
    elif (g["estado"] == "INFACTIBLE").any():
        ref, etiqueta_ref = eps, f"ε = {eps:g}  (t ≤ ε)"
    else:
        ref, etiqueta_ref = None, ""

    # Figura: encabezado (título, subtítulo y leyenda) y uno o dos paneles
    extra = 0.25 if instantaneo else 0.0   # la nota agrega una línea al encabezado
    alto = (6.6 if hay_inc else 4.4) + extra
    fig = plt.figure(figsize=(8.4, alto), dpi=150, facecolor=SUPERFICIE)
    gs = fig.add_gridspec(2 if hay_inc else 1, 1, left=0.105, right=0.975, top=1 - (1.1 + extra) / alto, bottom=0.85 / alto, hspace=0.42)
    ax_inc = fig.add_subplot(gs[0]) if hay_inc else None
    ax_cota = fig.add_subplot(gs[1], sharex=ax_inc) if hay_inc else fig.add_subplot(gs[0])
    paneles = [(a, c, n) for a, c, n in ((ax_inc, "inc", "Mejor solución encontrada (incumbente)"),
                                         (ax_cota, "cota", "Mejor cota inferior")) if a is not None]

    for ax, clave, titulo_panel in paneles:
        _estilo_ejes(ax)
        for solver, d in datos.items():
            v = d[clave]
            ok = ~np.isnan(v)
            if not ok.any():
                continue
            color = COLOR_SOLVER[solver]
            ax.step(d["t"][ok], v[ok], where="post", color=color, linewidth=2, solid_capstyle="round")
            ax.plot([d["t"][ok][-1]], [v[ok][-1]], marker="o", markersize=8, markerfacecolor=color,
                    markeredgecolor=SUPERFICIE, markeredgewidth=2, linestyle="none", zorder=5)   # fin de la resolución
        if ref is not None:
            ax.axhline(ref, color=TINTA_APAGADA, linewidth=1)
            ax.annotate(etiqueta_ref, xy=(0.01, ref), xycoords=ax.get_yaxis_transform(), xytext=(0, 3), textcoords="offset points",
                        fontsize=8, color=TINTA_2, va="bottom", ha="left",
                        bbox=dict(boxstyle="square,pad=0.2", facecolor=SUPERFICIE, edgecolor="none"))   # el fondo tapa la rejilla
        ax.set_title(titulo_panel, loc="left", fontsize=9.5, color=TINTA_2, pad=6)
        ax.set_ylabel("t (norma ∞)", color=TINTA_2, fontsize=9)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))

    # Escalas verticales propias: el incumbente se acerca a t* por arriba y la cota por abajo.
    if ax_inc is not None:
        vals = np.concatenate([d["inc"][~np.isnan(d["inc"])] for d in datos.values()])
        base = min(vals.min(), ref) if ref is not None else vals.min()
        alto_v = vals.max()
        if alto_v - base < 1e-9 * max(abs(base), 1e-12):
            ax_inc.set_ylim(base * 0.9, base * 1.1)
        else:
            ax_inc.set_ylim(base - 0.08 * (alto_v - base), alto_v + 0.04 * (alto_v - base))
    cotas_finitas = np.concatenate([d["cota"][~np.isnan(d["cota"])] for d in datos.values()] + [np.array([0.0])])
    techo = max(ref if ref is not None else 0.0, cotas_finitas.max(), 1e-3)
    ax_cota.set_ylim(-0.04 * techo, techo * 1.08)   # el 0 queda sobre el eje, no pegado a él

    # Eje de tiempo compartido
    todos_t = np.concatenate([d["t"] for d in datos.values()])
    if tiempo_lineal:
        ax_cota.set_xlim(0, todos_t.max() * 1.03)
        etiqueta_x = "Tiempo de resolución (s)"
    else:
        primeros = []   # el eje parte cerca del primer evento (primer incumbente o primera cota > 0)
        for d in datos.values():
            i_inc, i_cota = np.flatnonzero(~np.isnan(d["inc"])), np.flatnonzero(d["cota"] > 0)
            if i_inc.size:
                primeros.append(d["t"][i_inc[0]])
            if i_cota.size:
                primeros.append(d["t"][i_cota[0]])
        x_ini = (min(primeros) if primeros else todos_t.min()) * 0.5
        x_fin = max(todos_t.max() * 1.25, x_ini * 10)   # al menos una década de ancho
        ax_cota.set_xscale("log")
        ax_cota.set_xlim(x_ini, x_fin)
        ax_cota.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,) if np.log10(x_fin / x_ini) > 4 else (1.0, 2.0, 5.0)))
        ax_cota.xaxis.set_minor_formatter(NullFormatter())
        etiqueta_x = "Tiempo de resolución (s, escala logarítmica)"
    ax_cota.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_cota.set_xlabel(etiqueta_x, color=TINTA_2, fontsize=9)   # los números del eje x van en los dos paneles; el rótulo, una vez

    nota = ("Resolución casi instantánea: la traza tiene solo unos pocos puntos "
            "(se registra como máximo una vez por segundo).") if instantaneo else None
    _encabezado(fig, alto, meta, pos, datos, nota)
    fig.savefig(ruta_png, facecolor=SUPERFICIE)
    plt.close(fig)


def grafico_barras(tb, ruta_png, limite_s):
    """Barras del tiempo mediano por configuración y solver, con las instancias que llegaron al límite.

    [DECISIÓN DE DISEÑO] Eje vertical logarítmico: los tiempos van de décimas de segundo a 3600 s.
    Sobre cada barra se escribe la mediana y, si corresponde, «k/n al límite». Una barra a la altura
    del límite significa que al menos la mitad de las instancias lo alcanzaron.
    """
    configs = list(dict.fromkeys(tb["config_id"]))
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=150, facecolor=SUPERFICIE)
    _estilo_ejes(ax)
    ax.set_yscale("log")
    y_min = 0.1
    ancho, hueco = 0.30, 0.03
    for j, solver in enumerate(ORDEN_SOLVERS):
        for i, cfg in enumerate(configs):
            sub = tb[(tb["config_id"] == cfg) & (tb["solver"] == solver)]
            if sub.empty:
                continue
            f = sub.iloc[0]
            x = i + (-1 if j == 0 else 1) * (ancho + hueco) / 2
            altura = float(f["tiempo_mediano_s"])
            ax.bar(x, altura, width=ancho, color=COLOR_SOLVER[solver], edgecolor=SUPERFICIE, linewidth=1.2)
            texto = f"{_fmt_tiempo(altura)} s" + (f"\n{int(f['n_limite_tiempo'])}/{int(f['n_imagenes'])} lím." if f["n_limite_tiempo"] > 0 else "")
            ax.text(x, altura * 1.12, texto, ha="center", va="bottom", fontsize=8.5, color=TINTA_2)
    ax.axhline(limite_s, color=TINTA_APAGADA, linewidth=1)
    ax.text(-0.45, limite_s * 1.05, f"límite {limite_s:.0f} s", fontsize=8, color=TINTA_APAGADA, va="bottom", ha="left")
    ax.set_ylim(y_min, limite_s * 4)
    ax.set_xlim(-0.55, len(configs) - 0.45)
    ax.set_xticks(range(len(configs)))
    etiquetas = []
    for cfg in configs:
        f = tb[tb["config_id"] == cfg].iloc[0]
        etiquetas.append(f"{f['arquitectura']}\nε = {f['eps']:g}")
    ax.set_xticklabels(etiquetas, fontsize=9, color=TINTA_2)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("Tiempo mediano de resolución (s, escala logarítmica)", color=TINTA_2, fontsize=9)
    handles = [Line2D([0], [0], marker="s", markersize=9, linestyle="none", markerfacecolor=COLOR_SOLVER[s],
                      markeredgecolor=COLOR_SOLVER[s], label=NOMBRE_SOLVER[s]) for s in ORDEN_SOLVERS]
    ax.legend(handles=handles, frameon=False, fontsize=9, labelcolor=TINTA_2, loc="upper left", bbox_to_anchor=(0.0, 0.8))
    ax.set_title("Tiempo mediano de resolución por configuración y solver", loc="left", fontsize=11,
                 fontweight="bold", color=TINTA, pad=26)
    ax.text(0, 1.03, f"{int(tb['n_imagenes'].max())} imágenes por configuración · escala logarítmica · "
            "«k/n lím.» = instancias que llegaron al límite de tiempo",
            transform=ax.transAxes, fontsize=9, color=TINTA_2)
    fig.tight_layout()
    fig.savefig(ruta_png, facecolor=SUPERFICIE)
    plt.close(fig)


# ------------------------------------------------------------------ reporte
def imprimir_limitaciones():
    """Sección «Limitaciones y notas» del reporte final."""
    print("")
    print("-" * 64)
    print("LIMITACIONES Y NOTAS")
    print("-" * 64)
    notas = [
        "El MIPGap no se define idéntico en ambos solvers (cada uno usa su fórmula y sus tolerancias por defecto, "
        "p. ej. MIPGapAbs 1e-10 en Gurobi y 1e-6 en CPLEX); se reporta tal cual lo informa cada uno.",
        "OPTIMO significa óptimo dentro de la tolerancia de gap por defecto, no necesariamente gap = 0.",
        "Los empates cuentan como adversarial y la validación usa la tolerancia TOL_VALIDACION (1e-6): un x' sobre la "
        "frontera puede tener margen del orden de ±1e-9.",
        "Las cotas son por aritmética de intervalos, sin refinamiento por LP.",
        "Se verifica la copia float64 de los pesos entrenados; el .lp que escribe Gurobi redondea los coeficientes "
        "a 1e-10 (efecto < 1e-9 en los logits).",
        "El tiempo medido es de pared de la llamada de resolución. En la corrida original incluía además la lectura "
        "del .lp (≈5-16 ms; corregido después en src/solvers.py).",
        "Con límite de tiempo el tiempo real es mayor que el medido: la media de tiempos queda sesgada y las razones de "
        "tiempos pasan a ser cotas (ver razon_tipo en la Tabla C). Preferir la mediana y n_limite_tiempo.",
        "Con pocas imágenes por configuración y una sola semilla, las comparaciones entre solvers son descriptivas, "
        "no estadísticamente concluyentes.",
    ]
    for n in notas:
        print(f"  - {n}")


def main():
    parser = argparse.ArgumentParser(description="ETAPA 11: tablas y gráficos de los resultados")
    parser.add_argument("--resultados",    default=str(config.RUTA_CRUDOS / "resultados.csv"), help="CSV de la etapa 9")
    parser.add_argument("--validacion",    default=str(config.RUTA_CRUDOS / "validacion.csv"), help="CSV de la etapa 10")
    parser.add_argument("--soluciones",    default=str(config.RUTA_SOLUCIONES),                help="carpeta con las trazas .json")
    parser.add_argument("--tablas",        default=str(config.RUTA_TABLAS),                    help="carpeta de salida de las tablas")
    parser.add_argument("--graficos",      default=str(config.RUTA_GRAFICOS),                  help="carpeta de salida de los gráficos")
    parser.add_argument("--tiempo_lineal", action="store_true",                                help="eje de tiempo lineal en los gráficos de evolución")
    args = parser.parse_args()

    ruta_res, ruta_val = Path(args.resultados), Path(args.validacion)
    dir_tablas, dir_graficos = Path(args.tablas), Path(args.graficos)
    utilidades.crear_carpetas()
    dir_tablas.mkdir(parents=True, exist_ok=True)
    dir_graficos.mkdir(parents=True, exist_ok=True)
    utilidades.iniciar_log("etapa11_analisis")
    utilidades.fijar_semillas(config.SEMILLA)

    print("=" * 64)
    print("ETAPA 11: ANÁLISIS (TABLAS Y GRÁFICOS)")
    print("=" * 64)

    if not ruta_res.exists():
        print(f"[ERROR] Falta {ruta_res}. Ejecutar la etapa 9.")
        utilidades.reporte_validacion([("Existe resultados.csv", False)])
        utilidades.cerrar_log()
        return 1

    res = cargar_datos(ruta_res, ruta_val)
    grupos = list(res.groupby(["config_id", "pos_imagen"], sort=False))
    n_instancias = len(grupos)
    print(f"Filas: {len(res)} | instancias: {n_instancias} | validación (etapa 10): {'disponible' if ruta_val.exists() else 'NO disponible'}")

    # ------------------------------------------------------------------ Tablas
    ta, tb, tc = tabla_a(res), tabla_b(res), tabla_c(res)
    salidas = [
        guardar_tabla(ta, dir_tablas / "tabla_a_detalle_por_instancia", "Tabla A: detalle por instancia",
                      "Una fila por resolución (instancia y solver). `objetivo` es el mejor incumbente; `valido` viene de la etapa 10; NA = no aplica."),
        guardar_tabla(tb, dir_tablas / "tabla_b_resumen_por_configuracion", "Tabla B: resumen por configuración y solver",
                      "`mipgap_medio_pct` solo incluye resoluciones con incumbente y `objetivo_medio` solo donde hay adversarial. "
                      "Con límite de tiempo la media está sesgada: preferir la mediana y `n_limite_tiempo`."),
        guardar_tabla(tc, dir_tablas / "tabla_c_gurobi_vs_cplex", "Tabla C: Gurobi vs CPLEX por instancia", NOTAS_C),
    ]

    print("")
    print("-" * 64)
    print("TABLA B: RESUMEN POR CONFIGURACIÓN Y SOLVER")
    print("-" * 64)
    imprimir_tabla(tb)
    print("")
    print("-" * 64)
    print("TABLA C: GUROBI VS CPLEX POR INSTANCIA")
    print("-" * 64)
    imprimir_tabla(tc.drop(columns=["indice_test", "clase", "objetivo_gurobi", "objetivo_cplex"]), abreviar=True)
    print(f"\nTabla A ({len(ta)} filas), B y C guardadas en {dir_tablas} (CSV y .md).")

    # Observaciones calculadas a partir de los datos
    print("")
    print("-" * 64)
    print("OBSERVACIONES")
    print("-" * 64)
    lim = res[res["estado"] == "LIMITE_TIEMPO_CON_SOLUCION"]
    difs = []
    for _, f in lim.iterrows():
        otro = res[(res["config_id"] == f["config_id"]) & (res["pos_imagen"] == f["pos_imagen"]) & (res["solver"] != f["solver"])]
        if not otro.empty and otro.iloc[0]["estado"] == "OPTIMO":
            difs.append(abs(f["objetivo"] - otro.iloc[0]["objetivo"]))
    print(f"Resoluciones con límite de tiempo y solución: {len(lim)}; en {len(difs)} el otro solver demostró el óptimo"
          + (f" y la diferencia máxima de objetivos es {max(difs):.2e}." if difs else "."))
    n_comp = int(tc["mas_rapido"].isin(["gurobi", "cplex"]).sum())
    print(f"Solver más rápido en {n_comp} instancias comparables: Gurobi {int((tc['mas_rapido'] == 'gurobi').sum())}, "
          f"CPLEX {int((tc['mas_rapido'] == 'cplex').sum())} (razon_tipo != exacta en {int((tc['razon_tipo'].isin(['cota inferior', 'cota superior', 'indeterminada'])).sum())}).")

    # ------------------------------------------------------------------ Gráficos
    print("")
    print("-" * 64)
    print("GRÁFICOS")
    print("-" * 64)
    rutas_evolucion = []
    for (cfg, pos), g in grupos:
        ruta = dir_graficos / f"evolucion_{cfg}_img{pos}.png"
        grafico_evolucion(g, Path(args.soluciones), ruta, args.tiempo_lineal)
        rutas_evolucion.append(ruta)
    ruta_barras = dir_graficos / "tiempos_medianos.png"
    grafico_barras(tb, ruta_barras, float(res["limite_s"].max()))
    print(f"{len(rutas_evolucion)} gráficos de evolución y 1 de barras guardados en {dir_graficos}")

    imprimir_limitaciones()

    # ------------------------------------------------------------------ Verificaciones
    con_solucion = res["objetivo"].notna()
    suma_ok = bool(((tb["n_optimo"] + tb["n_infactible"] + tb["n_limite_tiempo"] + tb["n_otro"]) == tb["n_imagenes"]).all())
    existen = lambda rutas: all(Path(r).exists() and Path(r).stat().st_size > 0 for r in rutas)
    verificaciones = [
        (f"Tabla A tiene una fila por cada resolución de resultados.csv ({len(res)})", len(ta) == len(res)),
        (f"Tabla C tiene una fila por instancia ({n_instancias}) con ambos solvers", len(tc) == n_instancias and bool(tc[["estado_gurobi", "estado_cplex"]].notna().all().all())),
        ("Tabla B: óptimo + infactible + límite + otro = nº de imágenes en cada grupo", suma_ok),
        ("Toda solución figura en validacion.csv y es válida (valido=True)", bool(ruta_val.exists() and (res.loc[con_solucion, "valido"] == "True").all())),
        ("Ninguna resolución terminó con estado OTRO", bool((res["estado"] != "OTRO").all())),
        ("Se escribieron las Tablas A, B y C (CSV y .md)", existen([r for par in salidas for r in par])),
        (f"Se generaron los gráficos de evolución ({len(rutas_evolucion)} de {n_instancias})", len(rutas_evolucion) == n_instancias and existen(rutas_evolucion)),
        ("Se generó el gráfico de barras de tiempos", existen([ruta_barras])),
    ]
    errores = utilidades.reporte_validacion(verificaciones)
    utilidades.cerrar_log()
    return 1 if errores > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
