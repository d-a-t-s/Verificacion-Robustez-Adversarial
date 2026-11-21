"""Constantes globales del proyecto: rutas, semilla, tolerancias y arquitecturas.

Todos los módulos y scripts importan de aquí sus parámetros globales.
"""

from pathlib import Path

# ------------------------------------------------------------------ Semillas
SEMILLA = 42  # semilla global para random, numpy y torch

# --------------------------------------------------------------- Tolerancias
TOL_ESTABLE = 1e-9      # tolerancia para clasificar neuronas estables
TOL_VALIDACION = 1e-6   # tolerancia en la validación del ejemplo adversarial

# --------------------------------------------------------- Límites de tiempo
LIMITE_FINAL_S = 3600   # límite de tiempo (s) por MILP en la ejecucion final

# ------------------------------------------------------------ Arquitecturas
# nombre -> lista de neuronas por capa oculta (la salida siempre son 10 logits)
ARQUITECTURAS = {
    "juguete": [8],
    "c16": [16],
    "c32": [32],
    "c64": [64],
    "c32x2": [32, 32],
    "c64x2": [64, 64],
}

# Radios de perturbación candidatos para la calibración (etapa 8)
EPS_CANDIDATOS = [0.02, 0.05, 0.1, 0.15, 0.2]

# --------------------------------------------------------------------- Rutas
RUTA_RAIZ = Path(__file__).resolve().parent
RUTA_DATOS = RUTA_RAIZ / "datos"
RUTA_MODELOS = RUTA_RAIZ / "modelos"
RUTA_RESULTADOS = RUTA_RAIZ / "resultados"
RUTA_LOGS = RUTA_RESULTADOS / "logs"
RUTA_LOGS_SOLVER = RUTA_LOGS / "solver"
RUTA_LP = RUTA_RESULTADOS / "lp"
RUTA_SOLUCIONES = RUTA_RESULTADOS / "soluciones"
RUTA_CRUDOS = RUTA_RESULTADOS / "crudos"
RUTA_CALIBRACION = RUTA_RESULTADOS / "calibracion"
RUTA_TABLAS = RUTA_RESULTADOS / "tablas"
RUTA_GRAFICOS = RUTA_RESULTADOS / "graficos"
