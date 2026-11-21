"""ETAPA 4: constructor del MILP y exportación a .lp.

Construye el MILP con gurobipy y lo prueba con la red de juguete 2-2-2
(infactibilidad conocida con eps = 0.05 y óptimo t* = 0.1 con x' = (0.2, 0.2)
con eps = 0.2, calculados a mano). Exporta los modelos a .lp, verifica que al
releerlos con Gurobi conservan variables, binarias y restricciones, y
construye el MILP del MLP real sin resolverlo.

Uso:
  python scripts/etapa04_milp.py
  python scripts/etapa04_milp.py --modelo juguete --eps 0.1 --posicion 0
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
    from gurobipy import GRB
    import config
    from src import cotas, datos, juguete, milp, modelos, utilidades
except ModuleNotFoundError as error:
    print(f"[ERROR] Faltan dependencias: {error}")
    sys.exit(1)

# Mapeo de estados para esta etapa (el mapeo completo va en la etapa 5).
# INF_OR_UNBD -> INFACTIBLE: t >= 0 acota el objetivo, no puede ser no acotado.
ESTADOS_JUGUETE = {GRB.OPTIMAL: "OPTIMO", GRB.INFEASIBLE: "INFACTIBLE", GRB.INF_OR_UNBD: "INFACTIBLE"}

def resolver_toy(eps):
    """Construye y resuelve en memoria el MILP de la red de juguete 2-2-2.

    Devuelve (modelo, info, xp, estado) con xp = None si no hay solución.
    """
    lx, ux = cotas.cotas_entrada(juguete.X_PRUEBA, eps)
    c = cotas.propagar_cotas(juguete.Ws, juguete.bs, lx, ux)
    print("Clasificación de neuronas con las cotas:")
    cotas.resumen_cotas(c)

    modelo, info = milp.construir_milp(juguete.Ws, juguete.bs, juguete.X_PRUEBA, juguete.LAMBDA, eps, c, nombre=f"juguete2d_eps{eps}")
    print(f"Tamaño: {info['n_variables']} variables, {info['n_binarias']} binarias "
          f"(ReLU + clase), {info['n_restricciones']} restricciones "
          f"(construcción: {info['tiempo_construccion']:.3f} s)")
    print(f"Neuronas inestables por capa: {info['n_inestables_por_capa']} "
          f"(total {info['n_inestables_total']})")

    modelo.optimize()
    estado_crudo = int(modelo.Status)
    estado = ESTADOS_JUGUETE.get(estado_crudo, "OTRO")
    print(f"Estado: {estado} (status crudo de Gurobi: {estado_crudo})")

    xp = None
    if estado == "OPTIMO":
        xp = milp.extraer_xp(modelo)
        print(f"Objetivo: t* = {modelo.ObjVal:.9f}")
        print(f"x' = {xp}")
    elif estado == "INFACTIBLE":
        print("Sin solución: certificado de robustez dentro de eps.")
    return modelo, info, xp, estado


def main():
    parser = argparse.ArgumentParser(description="ETAPA 4: constructor del MILP y exportación a .lp")
    parser.add_argument("--modelo",   default="juguete",       help="MLP real para la parte 3 (por defecto: juguete)")
    parser.add_argument("--eps",      type=float, default=0.1, help="epsilon para el MLP real (por defecto: 0.1)")
    parser.add_argument("--posicion", type=int,   default=0,   help="posición de la imagen seleccionada (por defecto: 0)")
    args = parser.parse_args()

    utilidades.crear_carpetas()
    utilidades.iniciar_log("etapa04_milp")

    # Silencia solo el log nativo de Gurobi en consola; no afecta la resolución
    # (los parámetros de resolución se fijan en la etapa 5).
    gp.setParam("OutputFlag", 0)

    print("=" * 64)
    print("ETAPA 4: CONSTRUCTOR DEL MILP Y EXPORTACIÓN A .LP")
    print("=" * 64)
    print(f"MLP real para la parte 3: {args.modelo} | eps = {args.eps} | posicion = {args.posicion}")

    verificaciones = []
    modelo_eps02 = None
    xp_eps02 = None

    # -------- 1) Red de juguete 2-2-2, resuelta en memoria con Gurobi --------
    for eps in (0.05, 0.2):
        print("")
        print("-" * 64)
        print(f"JUGUETE 2-2-2: x = {tuple(float(v) for v in juguete.X_PRUEBA)}, lambda = {juguete.LAMBDA}, eps = {eps}")
        print("-" * 64)
        modelo_toy, _, xp_toy, estado_toy = resolver_toy(eps)

        if eps == 0.05:
            verificaciones.append(("Juguete 2-2-2 eps=0.05: INFACTIBLE (certificado de robustez)", estado_toy == "INFACTIBLE"))
        else:
            verificaciones.append(("Juguete 2-2-2 eps=0.2: OPTIMO con t* = 0.1 (tol 1e-6)", estado_toy == "OPTIMO" and abs(modelo_toy.ObjVal - 0.1) < 1e-6))
            verificaciones.append(("Juguete 2-2-2 eps=0.2: x' = (0.2, 0.2) (tol 1e-6)", xp_toy is not None and np.abs(xp_toy - [0.2, 0.2]).max() < 1e-6))
            modelo_eps02, xp_eps02 = modelo_toy, xp_toy

    # -------- 2) Exportar el .lp del juguete y releerlo con Gurobi --------
    print("")
    print("-" * 64)
    print("EXPORTACIÓN A .LP Y RELECTURA CON GUROBI (juguete 2-2-2, eps = 0.2)")
    print("-" * 64)
    if modelo_eps02 is not None:
        ruta_lp = config.RUTA_LP / "juguete2d_eps0.2.lp"
        ruta_escrita = milp.exportar_lp(modelo_eps02, ruta_lp)
        print(f".lp escrito en: {ruta_escrita}")
        releido = gp.read(str(ruta_escrita))
        print(f"Original: {modelo_eps02.NumVars} variables, {modelo_eps02.NumBinVars} binarias, {modelo_eps02.NumConstrs} restricciones")
        print(f"Releído:  {releido.NumVars} variables, {releido.NumBinVars} binarias, {releido.NumConstrs} restricciones")
        verificaciones.append(("Relectura del .lp conserva variables, binarias y restricciones", releido.NumVars == modelo_eps02.NumVars and releido.NumBinVars == modelo_eps02.NumBinVars and releido.NumConstrs == modelo_eps02.NumConstrs))
    else:
        verificaciones.append(("Modelo eps=0.2 disponible para exportar el .lp", False))

    # -------- 3) MLP real: construir (sin resolver), verificar y exportar --------
    print("")
    print("-" * 64)
    print(f"MLP REAL: {args.modelo}, imagen en posición {args.posicion}, eps = {args.eps}")
    print("-" * 64)

    if args.modelo not in config.ARQUITECTURAS:
        print(f"[ERROR] El modelo {args.modelo} no está en ARQUITECTURAS.")
        verificaciones.append((f"Modelo {args.modelo} está en ARQUITECTURAS", False))

    elif not (config.RUTA_MODELOS / f"{args.modelo}.pt").exists():
        print(f"[ERROR] Falta el modelo: {config.RUTA_MODELOS / f'{args.modelo}.pt'}. Ejecutar la etapa 1.")
        verificaciones.append((f"Existe {args.modelo}.pt", False))

    else:
        with open(config.RUTA_MODELOS / "imagenes_seleccionadas.json", encoding="utf-8") as f:

            seleccion = json.load(f)
        if not 0 <= args.posicion < len(seleccion):
            print(f"[ERROR] La posicion {args.posicion} no existe en imagenes_seleccionadas.json ({len(seleccion)} imágenes).")
            verificaciones.append(("Posición de imagen válida", False))

        else:
            primera = seleccion[args.posicion]
            _, _, X_test, _ = datos.cargar_mnist(1.0)
            x_real = X_test[primera["indice_test"]].numpy().astype(np.float64)
            lam_real = int(primera["clase"])
            print(f"Imagen: posicion {args.posicion} -> indice_test {primera['indice_test']}, clase {lam_real}")

            modelo_red = modelos.cargar_modelo(args.modelo)
            Ws_real, bs_real = modelos.extraer_pesos(modelo_red)
            lx, ux = cotas.cotas_entrada(x_real, args.eps)
            c_real = cotas.propagar_cotas(Ws_real, bs_real, lx, ux)
            print("Clasificación de neuronas con las cotas:")
            cotas.resumen_cotas(c_real)

            modelo_milp_real, info_real = milp.construir_milp(Ws_real, bs_real, x_real, lam_real, args.eps, c_real, nombre=f"{args.modelo}_eps{args.eps}_img{args.posicion}")
            
            print(f"Tamaño: {info_real['n_variables']} variables, {info_real['n_binarias']} binarias, {info_real['n_restricciones']} restricciones (construcción: {info_real['tiempo_construccion']:.3f} s)")
            print(f"Neuronas inestables por capa: {info_real['n_inestables_por_capa']} (total {info_real['n_inestables_total']})")

            n_binarias_esperadas = info_real["n_inestables_total"] + (10 - 1)
            verificaciones.append((f"MLP real: n_binarias ({info_real['n_binarias']}) == n_inestables_total + 9 ({n_binarias_esperadas})", info_real["n_binarias"] == n_binarias_esperadas))

            ruta_lp_real = config.RUTA_LP / f"{args.modelo}_eps{args.eps}_img{args.posicion}.lp"
            ruta_escrita_real = milp.exportar_lp(modelo_milp_real, ruta_lp_real)
            print(f".lp escrito en: {ruta_escrita_real} ({ruta_escrita_real.stat().st_size / 1e6:.2f} MB)")
            verificaciones.append((f".lp del MLP real escrito en {ruta_escrita_real.name}", ruta_escrita_real.exists()))

    # -------- 4) Chequeo preliminar del adversarial con la red de juguete --------
    print("")
    print("-" * 64)
    print("CHEQUEO PRELIMINAR DEL ADVERSARIAL (juguete 2-2-2, eps = 0.2)")
    print("-" * 64)
    if xp_eps02 is not None:
        logits_xp = juguete.forward_juguete(xp_eps02)
        margen = float(logits_xp[1] - logits_xp[juguete.LAMBDA])
        print(f"Logits en x' = {xp_eps02}: f = {logits_xp}")
        print(f"f_1(x') - f_0(x') = {margen:.3e} (se requiere >= -1e-6; el empate cuenta)")
        verificaciones.append(("Chequeo preliminar: f_1(x') >= f_0(x') - 1e-6", margen >= -1e-6))
    else:
        verificaciones.append(("x' del óptimo disponible para el chequeo preliminar", False))

    errores = utilidades.reporte_validacion(verificaciones)
    utilidades.cerrar_log()
    return 1 if errores > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
