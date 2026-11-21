"""Utilidades generales del proyecto.

Contiene el registro de salida (log) a archivo, el fijado de semillas,
la detección de hardware, el número de threads para los solvers y el
reporte de validación que usan todos los scripts de las etapas.
"""

import datetime
import os
import platform
import random
import sys

import numpy as np
import psutil
import torch

import config


class _SalidaDoble:
    """Duplica la salida estándar: escribe en la terminal y en el archivo de log.

    Solo se duplica lo escrito por Python (sys.stdout), el log nativo de los solvers se guarda aparte en las etapas de resolución.
    """

    def __init__(self, terminal, archivo):
        self.terminal = terminal
        self.archivo = archivo

    def write(self, mensaje):
        try:
            self.terminal.write(mensaje)
        except UnicodeEncodeError:
            # La consola de Windows puede no soportar algún caracter especial.
            self.terminal.write(mensaje.encode("ascii", "replace").decode("ascii"))
        self.archivo.write(mensaje)
        self.archivo.flush()

    def flush(self):
        try:
            self.terminal.flush()
        except Exception:
            pass
        self.archivo.flush()

    def isatty(self):
        try:
            return self.terminal.isatty()
        except Exception:
            return False

    @property
    def encoding(self):
        return getattr(self.terminal, "encoding", "utf-8")


def iniciar_log(nombre_script):
    """Duplica stdout a resultados/logs/<nombre_script>_<AAAA-MM-DD_HH-MM-SS>.txt.

    Devuelve la ruta (Path) del archivo de log creado.
    """
    config.RUTA_LOGS.mkdir(parents=True, exist_ok=True)
    marca = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    ruta = config.RUTA_LOGS / f"{nombre_script}_{marca}.txt"
    archivo = open(ruta, "w", encoding="utf-8")
    sys.stdout = _SalidaDoble(sys.__stdout__, archivo)
    print(f"=== Log iniciado: {nombre_script} | "
          f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} ===")
    print(f"=== Archivo de log: {ruta} ===")
    return ruta


def cerrar_log():
    """Cierra el archivo de log y restaura la salida estándar original."""
    actual = sys.stdout
    if isinstance(actual, _SalidaDoble):
        sys.stdout = actual.terminal
        try:
            actual.archivo.close()
        except Exception:
            pass


def fijar_semillas(semilla):
    """Fija la semilla de random, numpy y torch (CPU y GPU, si hay)."""
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


def detectar_hardware():
    """Devuelve un dict con CPU, núcleos, RAM, versión de torch y GPU (si hay)."""
    info = {
        "cpu": platform.processor() or "desconocida",
        "nucleos_fisicos": psutil.cpu_count(logical=False),
        "nucleos_logicos": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 1),
        "torch_version": torch.__version__,
        "cuda_disponible": bool(torch.cuda.is_available()),
        "gpu": None,
    }
    if info["cuda_disponible"]:
        try:
            info["gpu"] = torch.cuda.get_device_name(0)
        except Exception:
            info["gpu"] = "GPU detectada (sin nombre disponible)"
    return info


def obtener_threads():
    """Número de threads para los solvers: por defecto, los núcleos físicos.

    Se usan núcleos físicos (no lógicos) y el mismo valor en ambos solvers, para una comparación justa.
    """
    n = psutil.cpu_count(logical=False)
    if not n or n < 1:
        n = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    return max(1, int(n))


def crear_carpetas():
    """Crea datos/, modelos/ y todas las subcarpetas de resultados/ si faltan."""
    rutas = [
        config.RUTA_DATOS, config.RUTA_MODELOS, config.RUTA_RESULTADOS,
        config.RUTA_LOGS, config.RUTA_LOGS_SOLVER, config.RUTA_LP,
        config.RUTA_SOLUCIONES, config.RUTA_CRUDOS, config.RUTA_CALIBRACION,
        config.RUTA_TABLAS, config.RUTA_GRAFICOS,
    ]
    for ruta in rutas:
        ruta.mkdir(parents=True, exist_ok=True)


def reporte_validacion(verificaciones):
    """Imprime el bloque final REPORTE DE VALIDACIÓN y devuelve el nº de fallas.

    verificaciones: lista de tuplas (descripcion, ok) donde ok es bool.
    """
    print("")
    print("=" * 64)
    print("REPORTE DE VALIDACIÓN")
    print("=" * 64)
    for descripcion, ok in verificaciones:
        print(f"[{'OK' if ok else 'FALLA'}] {descripcion}")
    fallas = sum(1 for _, ok in verificaciones if not ok)
    print("-" * 64)
    print(f"Resumen: {len(verificaciones)} verificaciones, {fallas} fallas")
    print("=" * 64)
    return fallas
