"""ETAPA 3: módulo de cotas (aritmética de intervalos).

Calcula las cotas [l, u] de cada pre-activación y clasifica las neuronas
ocultas como estables inactivas, estables activas o inestables. Verifica los
casos calculados a mano con la red de juguete 2-2-2 (casos A y B) y la validez
de las cotas por muestreo con un MLP real (caso C).

Uso:
  python scripts/etapa03_cotas.py
  python scripts/etapa03_cotas.py --modelo c32 --n_muestras 10000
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
    from src import cotas, datos, juguete, modelos, utilidades
except ModuleNotFoundError as error:
    print(f"[ERROR] Faltan dependencias: {error}")
    sys.exit(1)

TOL = config.TOL_ESTABLE   # tolerancia para comparar con los valores calculados a mano


def forward_con_preactivaciones(Ws, bs, X):
    """Forward NumPy float64 devolviendo la pre-activación de cada capa.

    Devuelve [s1, ..., sL] con si de forma (n, n_i): cada si debe quedar
    dentro de las cotas [l, u] de su capa.
    """
    preactivaciones = []
    h = X
    for W, b in zip(Ws, bs):
        s = h @ np.asarray(W, dtype=np.float64).T + b
        preactivaciones.append(s)
        h = np.maximum(s, 0.0)
    return preactivaciones


def caso_a():
    """Caso A: caja de entrada [0,1]^2 con la red de juguete 2-2-2."""
    print("")
    print("-" * 64)
    print("CASO A: caja de entrada [0,1]^2 (red de juguete 2-2-2)")
    print("-" * 64)

    c = cotas.propagar_cotas(juguete.Ws, juguete.bs, lx=[0.0, 0.0], ux=[1.0, 1.0])

    print(f"Pre-activación capa 1: l = {c['pre_l'][1]}, u = {c['pre_u'][1]} (esperado l = [-1, -0.5], u = [1, 1.5])")
    print(f"Estado capa 1: {c['estado'][1]} (-1 inactiva, +1 activa, 0 inestable)")
    print(f"Post-ReLU capa 1: l = {c['post_l'][1]}, u = {c['post_u'][1]} (esperado [0, 0] y [1, 1.5])")
    print(f"Logits: l = {c['pre_l'][2]}, u = {c['pre_u'][2]} (esperado l = [-1.5, -1], u = [1, 1.5])")

    verificaciones = [
        ("Caso A: pre-activación capa 1 l=[-1,-0.5], u=[1,1.5]",
         np.abs(c["pre_l"][1] - [-1.0, -0.5]).max() < TOL
         and np.abs(c["pre_u"][1] - [1.0, 1.5]).max() < TOL),

        ("Caso A: ambas neuronas de la capa 1 inestables",
         np.array_equal(c["estado"][1], [0, 0])),

        ("Caso A: post-ReLU capa 1 [0,1] y [0,1.5]",
         np.abs(c["post_l"][1] - [0.0, 0.0]).max() < TOL
         and np.abs(c["post_u"][1] - [1.0, 1.5]).max() < TOL),

        ("Caso A: logits l=[-1.5,-1], u=[1,1.5]",
         np.abs(c["pre_l"][2] - [-1.5, -1.0]).max() < TOL
         and np.abs(c["pre_u"][2] - [1.0, 1.5]).max() < TOL),
    ]

    return verificaciones

def caso_b():
    """Caso B: x = (0.3, 0.1) con ε = 0.05 (caja [0.25,0.35] x [0.05,0.15])."""
    print("")
    print("-" * 64)
    print("CASO B: x = (0.3, 0.1) con eps = 0.05")
    print("-" * 64)

    lx, ux = cotas.cotas_entrada(juguete.X_PRUEBA, 0.05)
    print(f"Caja de entrada: lx = {lx}, ux = {ux} (esperado [0.25,0.05] y [0.35,0.15])")

    c = cotas.propagar_cotas(juguete.Ws, juguete.bs, lx, ux)
    print(f"Neurona 1: l = {c['pre_l'][1][0]:.6f}, u = {c['pre_u'][1][0]:.6f} "
          f"(esperado l = 0.1, u = 0.3) -> estado {c['estado'][1][0]:+d}")
    print(f"Neurona 2: l = {c['pre_l'][1][1]:.6f}, u = {c['pre_u'][1][1]:.6f} "
          f"(esperado l = -0.2, u = 0) -> estado {c['estado'][1][1]:+d}")

    verificaciones = [
        ("Caso B: caja de entrada [0.25,0.35] x [0.05,0.15]",
         np.abs(lx - [0.25, 0.05]).max() < TOL and np.abs(ux - [0.35, 0.15]).max() < TOL),
        ("Caso B: neurona 1 l=0.1, u=0.3 -> estable activa",
         np.abs(c["pre_l"][1][0] - 0.1) < TOL and np.abs(c["pre_u"][1][0] - 0.3) < TOL
         and c["estado"][1][0] == +1),
        ("Caso B: neurona 2 l=-0.2, u=0 -> estable inactiva",
         np.abs(c["pre_l"][1][1] - (-0.2)) < TOL and np.abs(c["pre_u"][1][1] - 0.0) < TOL
         and c["estado"][1][1] == -1),
    ]
    return verificaciones


def caso_c(nombre_modelo, eps, n_muestras, semilla):
    """Caso C: cotas del MLP real verificadas por muestreo en la caja."""
    print("")
    print("-" * 64)
    print(f"CASO C: muestreo con el MLP {nombre_modelo}, eps = {eps}")
    print("-" * 64)

    with open(config.RUTA_MODELOS / "imagenes_seleccionadas.json", encoding="utf-8") as f:
        seleccion = json.load(f)
    primera = seleccion[0]
    indice_test, clase = primera["indice_test"], primera["clase"]
    print(f"Primera imagen seleccionada: indice_test = {indice_test}, clase = {clase}")

    _, _, X_test, _ = datos.cargar_mnist(1.0)
    x = X_test[indice_test].numpy().astype(np.float64)

    modelo = modelos.cargar_modelo(nombre_modelo)
    Ws, bs = modelos.extraer_pesos(modelo)
    lx, ux = cotas.cotas_entrada(x, eps)
    c = cotas.propagar_cotas(Ws, bs, lx, ux)
    print("Resumen de cotas:")
    cotas.resumen_cotas(c)

    # Muestreo uniforme en la caja y forward: toda pre-activación y todo logit deben caer dentro de [l, u].
    generador = np.random.default_rng(semilla)
    muestras = generador.uniform(lx, ux, size=(n_muestras, len(lx)))
    preactivaciones = forward_con_preactivaciones(Ws, bs, muestras)

    violacion_max = 0.0
    for l, s in enumerate(preactivaciones, start=1):
        violacion = max((c["pre_l"][l] - s.min(axis=0)).max(), (s.max(axis=0) - c["pre_u"][l]).max())
        violacion_max = max(violacion_max, float(violacion))
    print(f"Muestras evaluadas: {n_muestras} | violación máxima de las cotas: {violacion_max:.3e} (tolerancia {TOL:.0e})")

    verificacion = (f"Caso C: toda pre-activación y todo logit de {n_muestras} muestras dentro de [l, u] (dif < 1e-9)", violacion_max < TOL)
    return [verificacion]


def main():
    parser = argparse.ArgumentParser(description="ETAPA 3: cotas por aritmética de intervalos")
    parser.add_argument("--modelo",     default="c32",              help="MLP real para el caso C (por defecto: c32)")
    parser.add_argument("--eps_c",      type=float, default=0.1,    help="epsilon del caso C (por defecto: 0.1)")
    parser.add_argument("--n_muestras", type=int,   default=10000,  help="puntos muestreados en la caja (caso C)")
    parser.add_argument("--semilla",    type=int,   default=config.SEMILLA)
    args = parser.parse_args()

    utilidades.crear_carpetas()
    utilidades.iniciar_log("etapa03_cotas")
    utilidades.fijar_semillas(config.SEMILLA)

    print("=" * 64)
    print("ETAPA 3: COTAS POR ARITMÉTICA DE INTERVALOS")
    print("=" * 64)
    print(f"TOL_ESTABLE = {config.TOL_ESTABLE} | caso C: modelo {args.modelo}, eps = {args.eps_c}, {args.n_muestras} muestras, semilla {args.semilla}")

    # Comprobación previa de forward_juguete (no es de la aceptación, pero la
    # usa el resto del proyecto): logits de (0.3, 0.1) calculados a mano.
    logits = juguete.forward_juguete(juguete.X_PRUEBA)
    print(f"\nforward_juguete((0.3, 0.1)) = {logits} (esperado [0.2, -0.2], clase predicha 0 = lambda)")

    verificaciones = caso_a() + caso_b() + caso_c(args.modelo, args.eps_c, args.n_muestras, args.semilla)
    verificaciones.append(("forward_juguete((0.3,0.1)) = [0.2, -0.2]", np.abs(logits - [0.2, -0.2]).max() < TOL))
    errores = utilidades.reporte_validacion(verificaciones)
    utilidades.cerrar_log()
    return 1 if errores > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
