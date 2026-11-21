"""MLP, entrenamiento, guardado/carga y extracción de pesos.

La red solo tiene capas Linear y ReLU; la última capa es Linear y
entrega los 10 logits (sin softmax, sin BatchNorm, sin Dropout, sin Flatten:
el aplanado se hace en los datos). Así la red es lineal por tramos y entra
en el MILP.
Se entrena en float32 (estándar); la "red verificada"
es la copia en float64 de los pesos entrenados.
"""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import config

ENTRADA = 784   # 28x28 aplanado
SALIDA = 10     # clases de MNIST


class MLP(nn.Module):
    """MLP con capas ocultas ReLU y capa final lineal de logits."""

    def __init__(self, capas_ocultas):
        super().__init__()
        self.capas_ocultas = list(capas_ocultas)
        capas = []
        entrada = ENTRADA
        for n in self.capas_ocultas:
            capas.append(nn.Linear(entrada, n))
            capas.append(nn.ReLU())
            entrada = n
        capas.append(nn.Linear(entrada, SALIDA))
        self.red = nn.Sequential(*capas)

    def forward(self, x):
        return self.red(x)


def evaluar_accuracy(modelo, X, y, batch=1000):
    """Fracción de aciertos de `modelo` sobre X (aplanado) con etiquetas y."""
    modelo.eval()
    dispositivo = next(modelo.parameters()).device
    tipo = next(modelo.parameters()).dtype
    correctas = 0
    with torch.no_grad():
        for i in range(0, len(y), batch):
            xb = X[i:i + batch].to(dispositivo, tipo)
            yb = y[i:i + batch].to(dispositivo)
            correctas += (modelo(xb).argmax(dim=1) == yb).sum().item()
    return correctas / len(y)


def entrenar(capas_ocultas, datos, epocas=10, batch=128, lr=1e-3):
    """Entrena un MLP con CrossEntropyLoss + Adam (GPU si hay; si no, CPU).

    datos: (X_train, y_train, X_test, y_test) como lo devuelve datos.cargar_mnist.
    Imprime pérdida y accuracy de test por época. Devuelve el modelo en CPU.
    """
    X_train, y_train, X_test, y_test = datos
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo = MLP(capas_ocultas).to(dispositivo)
    criterio = nn.CrossEntropyLoss()
    optimizador = torch.optim.Adam(modelo.parameters(), lr=lr)
    cargador = DataLoader(TensorDataset(X_train, y_train), batch_size=batch, shuffle=True)
    if dispositivo.type == "cuda":
        print(f"Entrenando en GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Entrenando en CPU")

    for epoca in range(1, epocas + 1):
        modelo.train()
        perdida_acumulada = 0.0
        for xb, yb in cargador:
            xb, yb = xb.to(dispositivo), yb.to(dispositivo)
            optimizador.zero_grad()
            perdida = criterio(modelo(xb), yb)
            perdida.backward()
            optimizador.step()
            perdida_acumulada += perdida.item() * len(yb)
        modelo.eval()
        acc = evaluar_accuracy(modelo, X_test, y_test)
        print(f"Época {epoca}/{epocas}: pérdida={perdida_acumulada / len(y_train):.4f} accuracy_test={acc * 100:.2f}%")

    return modelo.to("cpu")


def guardar_modelo(nombre, modelo, capas_ocultas, acc_test):
    """Guarda modelos/<nombre>.pt: {capas_ocultas, state_dict, acc_test, semilla}."""
    config.RUTA_MODELOS.mkdir(parents=True, exist_ok=True)
    ruta = config.RUTA_MODELOS / f"{nombre}.pt"
    torch.save({
        "capas_ocultas": list(capas_ocultas),
        "state_dict": modelo.state_dict(),
        "acc_test": acc_test,
        "semilla": config.SEMILLA,
    }, ruta)
    print(f"Modelo guardado en: {ruta}")
    return ruta


def cargar_modelo(nombre):
    """Carga modelos/<nombre>.pt y devuelve el MLP en CPU, float64 y modo eval."""
    ruta = config.RUTA_MODELOS / f"{nombre}.pt"
    contenido = torch.load(ruta, map_location="cpu")
    modelo = MLP(contenido["capas_ocultas"])
    modelo.load_state_dict(contenido["state_dict"])
    return modelo.double().eval()


def extraer_pesos(modelo):
    """Devuelve (Ws, bs): listas de arreglos NumPy float64.

    Ws[l] tiene forma (n_l, n_{l-1}); una entrada por cada capa Linear
    (incluida la final), en orden.
    """
    Ws, bs = [], []
    for modulo in modelo.modules():
        if isinstance(modulo, nn.Linear):
            Ws.append(modulo.weight.detach().cpu().numpy().astype(np.float64))
            bs.append(modulo.bias.detach().cpu().numpy().astype(np.float64))
    return Ws, bs


def predecir_logits(modelo, x):
    """Logits float64 para uno o varios x.

    x puede ser arreglo NumPy o tensor de forma (784,) o (n, 784).
    Devuelve NumPy float64 de forma (10,) o (n, 10).
    """
    x_np = np.asarray(x)
    es_constante = x_np.ndim == 1
    t = torch.as_tensor(x_np, dtype=torch.float64)
    if es_constante:
        t = t.unsqueeze(0)
    modelo.eval()
    with torch.no_grad():
        logits = modelo(t)
    logits = logits.cpu().numpy().astype(np.float64)
    return logits[0] if es_constante else logits
