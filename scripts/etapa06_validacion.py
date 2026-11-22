"""
ETAPA 6: validación del ejemplo adversarial contra la red real.

Aplica validar_adversarial a los casos de aceptación calculados a mano con
la red de juguete 2-2-2 (x = (0.3, 0.1), lambda = 0, eps = 0.1) y un caso
extra con el MLP real para probar el camino de PyTorch.

Uso:
  python scripts/etapa06_validacion.py
  python scripts/etapa06_validacion.py --modelo juguete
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
    from src import datos, juguete, modelos, utilidades, validacion
except ModuleNotFoundError as error:
    print(f"[ERROR] Faltan dependencias: {error}")
    sys.exit(1)

TOL = 1e-6   # tolerancia para comparar los valores esperados del caso 1


def imprimir_resultado(etiqueta, v):
    """Imprime el resultado de una validación en una línea legible."""
    print(f"  {etiqueta}: clase_predicha={v['clase_predicha']} | margen={v['margen']:+.6f} | norma_inf={v['norma_inf']:.6f} | es_adversarial={v['es_adversarial']} | dentro_de_eps={v['dentro_de_eps']} | valido={v['valido']}")


def main():
    parser = argparse.ArgumentParser(description="ETAPA 6: validación del adversarial contra la red real")
    parser.add_argument("--modelo", default="juguete", help="MLP real para el caso extra (por defecto: juguete)")
    args = parser.parse_args()

    utilidades.crear_carpetas()
    utilidades.iniciar_log("etapa06_validacion")
    utilidades.fijar_semillas(config.SEMILLA)

    x = juguete.X_PRUEBA
    lam = juguete.LAMBDA
    eps = 0.1

    print("=" * 64)
    print("ETAPA 6: VALIDACIÓN DEL ADVERSARIAL CONTRA LA RED REAL")
    print("=" * 64)
    print(f"Red de juguete 2-2-2 | x = {tuple(float(v) for v in x)} | lambda = {lam} | eps = {eps} | tol = {config.TOL_VALIDACION}")

    verificaciones = []

    # Caso 1: el óptimo hallado en las etapas 4 y 5 es un adversarial válido.
    print("")
    print("CASO 1: x' = (0.2, 0.2) (el óptimo de las etapas 4 y 5)")
    v1 = validacion.validar_adversarial(juguete.forward_juguete, x, lam, np.array([0.2, 0.2]), eps)
    imprimir_resultado("x' = (0.2, 0.2)", v1)
    verificaciones.append(("Caso 1: x'=(0.2,0.2) -> valido=True con margen≈0 y norma=0.1", v1["valido"] and abs(v1["margen"]) < TOL and abs(v1["norma_inf"] - 0.1) < TOL))

    # Caso 2: la imagen sin perturbar no engaña a la red.
    print("")
    print("CASO 2: x' = x (imagen sin perturbar)")
    v2 = validacion.validar_adversarial(juguete.forward_juguete, x, lam, x, eps)
    imprimir_resultado("x' = x", v2)
    verificaciones.append(("Caso 2: x'=x -> es_adversarial=False", not v2["es_adversarial"]))

    # Caso 3: perturbación que excede eps.
    print("")
    print("CASO 3: x' = (0.5, 0.1) (norma 0.2 > eps)")
    v3 = validacion.validar_adversarial(juguete.forward_juguete, x, lam, np.array([0.5, 0.1]), eps)
    imprimir_resultado("x' = (0.5, 0.1)", v3)
    verificaciones.append(("Caso 3: x'=(0.5,0.1) -> dentro_de_eps=False (norma 0.2)", not v3["dentro_de_eps"]))

    # Caso 4: un pixel fuera de [0,1].
    print("")
    print("CASO 4: x' = (0.3, -0.05) (un pixel fuera de [0,1])")
    v4 = validacion.validar_adversarial(juguete.forward_juguete, x, lam, np.array([0.3, -0.05]), eps)
    imprimir_resultado("x' = (0.3, -0.05)", v4)
    verificaciones.append(("Caso 4: pixel fuera de [0,1] -> dentro_de_eps=False", not v4["dentro_de_eps"]))

    # Caso extra: camino de PyTorch con un MLP real, x' = x no engaña.
    print("")
    print(f"CASO EXTRA: MLP real {args.modelo}, primera imagen seleccionada, x' = x")
    if not (config.RUTA_MODELOS / f"{args.modelo}.pt").exists() or not (config.RUTA_MODELOS / "imagenes_seleccionadas.json").exists():
        print("[ERROR] Falta el modelo o imagenes_seleccionadas.json (ejecutar etapas 1 y 2).")
        verificaciones.append(("Modelo y selección disponibles para el caso extra", False))
    else:
        with open(config.RUTA_MODELOS / "imagenes_seleccionadas.json", encoding="utf-8") as f:
            imagen = json.load(f)[0]

        _, _, X_test, _ = datos.cargar_mnist(1.0)
        x_real = X_test[imagen["indice_test"]].numpy().astype(np.float64)
        modelo_mlp = modelos.cargar_modelo(args.modelo)
        v5 = validacion.validar_adversarial(modelo_mlp, x_real, int(imagen["clase"]), x_real, eps)
        imprimir_resultado(f"x' = x ({args.modelo})", v5)
        verificaciones.append((f"Extra: {args.modelo} con x'=x -> es_adversarial=False (la selección exige margen estricto)", not v5["es_adversarial"]))

    errores = utilidades.reporte_validacion(verificaciones)
    utilidades.cerrar_log()
    return 1 if errores > 0 else 0


if __name__ == "__main__":
    sys.exit(main())