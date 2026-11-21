"""
Carga de MNIST aplanado en [0,1] (división por 255, sin estandarizar).

La formulación del MILP exige píxeles en [0,1]: la caja es
x' ∈ [x-ε, x+ε] ∩ [0,1], ε está en unidades de pixel y las cotas de entrada
se calculan con clip(..., 0, 1).
"""

import torch
from torchvision import datasets

import config


def cargar_mnist(fraccion_train=1.0):
    """Descarga y carga MNIST aplanado.

    Devuelve (X_train, y_train, X_test, y_test):
    - X: tensores float32 de forma (n, 784) con píxeles en [0,1].
    - y: tensores de etiquetas enteras (0..9).
    fraccion_train < 1 recorta el train con una permutación de semilla fija
    (para pruebas rápidas); el test siempre va completo.
    """
    train = datasets.MNIST(root=str(config.RUTA_DATOS), train=True, download=True)
    test = datasets.MNIST(root=str(config.RUTA_DATOS), train=False, download=True)

    # Escalado a [0,1]: valor crudo uint8 (0..255) dividido por 255.
    X_train = train.data.float().div(255.0).reshape(-1, 784)
    y_train = train.targets.clone().long()
    X_test = test.data.float().div(255.0).reshape(-1, 784)
    y_test = test.targets.clone().long()

    if fraccion_train < 1.0:
        n = int(round(len(y_train) * fraccion_train))
        generador = torch.Generator().manual_seed(config.SEMILLA)
        indices = torch.randperm(len(y_train), generator=generador)[:n]
        X_train = X_train[indices]
        y_train = y_train[indices]
        print(f"Usando {len(y_train)} de {len(train.targets)} imágenes de train (fraccion_train={fraccion_train}).")

    return X_train, y_train, X_test, y_test
