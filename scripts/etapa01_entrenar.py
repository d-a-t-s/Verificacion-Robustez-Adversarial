"""ETAPA 1: datos y MLPs.

Carga MNIST aplanado en [0,1], entrena los MLP de ARQUITECTURAS, los guarda
y verifica la consistencia de pesos entre NumPy float64 y PyTorch float64.

Uso:
  python scripts/etapa01_entrenar.py --rapido --modelos juguete   (prueba rápida)
  python scripts/etapa01_entrenar.py                              (entrenamiento completo)
"""

import argparse
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

try:
    import numpy as np
    import torch
    import config
    from src import datos, modelos, utilidades
except ModuleNotFoundError as error:
    print(f"[ERROR] Faltan dependencias: {error}")
    sys.exit(1)


def forward_numpy(Ws, bs, X):
    """Forward con NumPy float64 usando (Ws, bs): ReLU en ocultas, logits al final."""
    h = X
    for l, (W, b) in enumerate(zip(Ws, bs)):
        s = h @ W.T + b
        h = np.maximum(s, 0.0) if l < len(Ws) - 1 else s
    return h


def main():
    parser = argparse.ArgumentParser(description="ETAPA 1: entrenar los MLP")
    parser.add_argument("--modelos", nargs="*",         default=list(config.ARQUITECTURAS.keys()), help="arquitecturas a entrenar (por defecto: todas)")
    parser.add_argument("--epocas", type=int,           default=10)
    parser.add_argument("--fraccion_train", type=float, default=1.0,                               help="fracción del train a usar (el test siempre completo)")
    parser.add_argument("--rapido", action="store_true",                                           help="equivale a fraccion_train=0.1 y epocas=2")
    args = parser.parse_args()

    if not 0 < args.fraccion_train <= 1:
        parser.error("--fraccion_train debe estar en (0, 1]")
    if args.rapido:
        args.fraccion_train = 0.1
        args.epocas = 2

    utilidades.crear_carpetas()
    utilidades.iniciar_log("etapa01_entrenar")
    utilidades.fijar_semillas(config.SEMILLA)

    print("=" * 64)
    print("ETAPA 1: DATOS Y MLPs")
    print("=" * 64)
    print(f"Modelos a entrenar: {args.modelos}")
    print(f"Épocas: {args.epocas} | fraccion_train: {args.fraccion_train}")

    X_train, y_train, X_test, y_test = datos.cargar_mnist(args.fraccion_train)
    print(f"MNIST cargado: train={tuple(X_train.shape)}, test={tuple(X_test.shape)}")
    print(f"Rango de píxeles: [{X_train.min().item():.6f}, {X_train.max().item():.6f}] (debe ser [0, 1], sin estandarizar)")

    verificaciones = []
    for nombre in args.modelos:
        print("")
        print("-" * 64)
        print(f"MODELO: {nombre} -> capas ocultas {config.ARQUITECTURAS[nombre]}")
        print("-" * 64)
        capas = config.ARQUITECTURAS[nombre]

        t0 = time.perf_counter()
        modelo = modelos.entrenar(capas, (X_train, y_train, X_test, y_test), epocas=args.epocas)
        tiempo = time.perf_counter() - t0

        # Accuracy final calculado con la copia float64 (la red que se verificará).
        modelo64 = modelo.double()
        acc = modelos.evaluar_accuracy(modelo64, X_test, y_test)
        modelos.guardar_modelo(nombre, modelo, capas, acc)
        print(f"Accuracy de test ({nombre}): {acc * 100:.2f}% (tiempo total: {tiempo:.1f} s)")

        # Verificaciones sobre el modelo guardado y recargado.
        cargado = modelos.cargar_modelo(nombre)
        Ws, bs = modelos.extraer_pesos(cargado)

        # La arquitectura guardada coincide con ARQUITECTURAS.
        esperado = [784] + list(capas) + [10]
        forma_ok = (len(Ws) == len(esperado) - 1 and all(Ws[l].shape == (esperado[l + 1], esperado[l]) for l in range(len(Ws))))
        verificaciones.append((f"Arquitectura de {nombre} coincide con ARQUITECTURAS (formas de W)", forma_ok))

        # Solo módulos Linear y ReLU.
        hojas = [m for m in cargado.modules() if len(list(m.children())) == 0]
        solo_lineal_relu = all(isinstance(m, (torch.nn.Linear, torch.nn.ReLU)) for m in hojas)
        verificaciones.append((f"{nombre} contiene solo módulos Linear y ReLU", solo_lineal_relu))

        # Consistencia de pesos: forward NumPy float64 == PyTorch float64.
        X100 = X_test[:100]
        logits_torch = modelos.predecir_logits(cargado, X100)
        logits_numpy = forward_numpy(Ws, bs, X100.numpy().astype(np.float64))
        diferencia = float(np.abs(logits_numpy - logits_torch).max())
        verificaciones.append((f"Pesos de {nombre}: forward NumPy == PyTorch (dif máx < 1e-9)", diferencia < 1e-9))
        print(f"Diferencia máxima NumPy vs PyTorch: {diferencia:.3e}")

        # cargar_modelo tras guardar reproduce exactamente el mismo accuracy.
        acc_cargado = modelos.evaluar_accuracy(cargado, X_test, y_test)
        verificaciones.append(
            (f"cargar_modelo({nombre}) reproduce el mismo accuracy", acc_cargado == acc))
        print(f"Accuracy con modelo cargado: {acc_cargado * 100:.2f}% (guardado: {acc * 100:.2f}%)")

    errores = utilidades.reporte_validacion(verificaciones)
    utilidades.cerrar_log()
    return 1 if errores > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
