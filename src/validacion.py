"""Validación de un ejemplo adversarial contra la red real.

Comprueba, evaluando la red directamente (sin MILP), que el x' hallado por
el solver realmente engaña a la red y respeta el radio ε. Es la misma
verificación que usarán las etapas 7 (por instancia), 9 y 10 (ejecuciones).

Los empates cuentan como adversarial:
Basta con que alguna clase k ≠ λ empate o supere a λ (margen ≥ 0, con 
tolerancia TOL_VALIDACION de config.py para absorber ruido de punto flotante).
"""

import numpy as np
import torch

import config
from src import modelos


def _logits_de(funcion_logits, xp):
    """Logits float64 de x' según el tipo de f_logits.

    Si f_logits es un módulo de PyTorch (MLP real) se usa predecir_logits;
    si no, se asume una función que recibe x' y devuelve los logits
    (p. ej. juguete.forward_juguete).
    """
    if isinstance(funcion_logits, torch.nn.Module):
        return modelos.predecir_logits(funcion_logits, xp)
    return np.asarray(funcion_logits(xp), dtype=np.float64)


def validar_adversarial(f_logits, x, lam, xp, eps, tol=config.TOL_VALIDACION):
    """
    Valida un x' candidato contra la red real.

    f_logits: modelo que da los logits. Puede ser el MLP de PyTorch float64
    (cargar_modelo) o una función (forward_juguete); recibe x' y devuelve
    los logits en float64.

    Margen = max_{k≠λ} f_k(x') - f_λ(x'): valor real con signo;
    margen ≥ 0 significa que alguna clase empata o supera a λ.
    norma_inf = ||x' - x||_∞.

    Criterios (con la tolerancia tol para el ruido numérico):
    - es_adversarial: margen ≥ -tol.
    - dentro_de_eps: norma_inf ≤ eps + tol y además x' ∈ [0,1] con tolerancia tol.
    - valido: ambas condiciones.

    Devuelve un dict con clase_predicha (argmax de los logits de x',
    informativo), margen, norma_inf, es_adversarial, dentro_de_eps y valido.
    """
    xp = np.asarray(xp, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    lam = int(lam)

    logits = _logits_de(f_logits, xp)
    clase_predicha = int(logits.argmax())
    otras = np.delete(logits, lam)          # logits de las clases k ≠ λ
    margen = float(otras.max() - logits[lam])
    norma_inf = float(np.abs(xp - x).max())

    es_adversarial = bool(margen >= -tol)
    dentro_rango = bool(xp.min() >= -tol and xp.max() <= 1.0 + tol)
    dentro_de_eps = bool(norma_inf <= float(eps) + tol and dentro_rango)

    return {
        "clase_predicha": clase_predicha,
        "margen": margen,
        "norma_inf": norma_inf,
        "es_adversarial": es_adversarial,
        "dentro_de_eps": dentro_de_eps,
        "valido": es_adversarial and dentro_de_eps,
    }
