"""Configuración del experimento final (completada tras la calibración)."""

ARQUITECTURAS_FINAL = ["c16", "c32x2", "c64x2"]   # 3 nombres, de menor a mayor
ARQ_BASE = "c64x2"                                # una de las 3
EPS_FINAL = [0.05, 0.1, 0.2]                      # 3 valores
EPS_BASE = 0.1                                    # uno de los 3
N_IMAGENES = 5                                    # imágenes por configuración
LIMITE_S = 3600