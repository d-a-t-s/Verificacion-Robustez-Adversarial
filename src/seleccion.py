"""Selección de imágenes de test para los experimentos.

Elige imágenes de test clasificadas correctamente por TODOS los modelos dados,
con margen estricto (el logit verdadero estrictamente mayor que todos los
demás, sin empates), balanceadas por clase y con orden anidado: cualquier
prefijo de la lista es también una selección razonable.
"""

import json

import numpy as np

import config
from src import datos, modelos


def _correctas_con_margen(logits, y):
    """Máscara de imágenes bien clasificadas y con margen estricto (sin empates).

    El logit de la clase verdadera debe ser estrictamente mayor que todos los demás logits.
    """
    filas = np.arange(logits.shape[0])
    pred = logits.argmax(axis=1)
    otras = logits.copy()
    otras[filas, y] = -np.inf          # se excluye el logit de la clase verdadera
    sin_empate = logits[filas, y] > otras.max(axis=1)
    return (pred == y) & sin_empate


def seleccionar_imagenes(nombres_modelos, n_max=20, semilla=config.SEMILLA):
    """Selecciona imágenes de test correctas en todos los modelos y las guarda.

    Pasos:
    - Por modelo, marca las imágenes de test bien clasificadas con margen estricto.
    - Conserva las correctas en TODOS los modelos.
    - Permuta las 10 clases con la semilla y las recorre cíclicamente,
      tomando en cada paso la siguiente imagen (de una lista barajada con
      la semilla) de la clase correspondiente, hasta completar n_max.
    - Guarda modelos/imagenes_seleccionadas.json y devuelve la lista:
      [{"posicion": p, "indice_test": i, "clase": c}, ...]
    """
    X_train, y_train, X_test, y_test = datos.cargar_mnist(1.0)
    y_np = y_test.numpy()

    # Marca y conserva imagenes correctas con margen estricto en todos los modelos
    correctas_todas = np.ones(len(y_np), dtype=bool)
    for nombre in nombres_modelos:
        modelo = modelos.cargar_modelo(nombre)
        logits = modelos.predecir_logits(modelo, X_test)
        correctas = _correctas_con_margen(logits, y_np)
        correctas_todas &= correctas
        print(f"{nombre}: {int(correctas.sum())} imágenes correctas con margen estricto")
    print(f"Correctas en todos los modelos: {int(correctas_todas.sum())}")

    # Permutación de clases y listas barajadas por clase (con la semilla)
    generador = np.random.default_rng(semilla)
    orden_clases = generador.permutation(10)
    print(f"Orden cíclico de clases: {orden_clases.tolist()}")
    listas_por_clase = {}
    for c in range(10):
        indices_c = np.flatnonzero((y_np == c) & correctas_todas)
        listas_por_clase[c] = [int(i) for i in generador.permutation(indices_c)] # ¿Por que se hace una permutacion aqui???

    # recorrido cíclico: una imagen por clase en cada vuelta, hasta n_max
    seleccion = []
    quedan = True
    while len(seleccion) < n_max and quedan:
        quedan = False
        for c in orden_clases:
            if len(seleccion) >= n_max:
                break
            if listas_por_clase[int(c)]:
                seleccion.append(listas_por_clase[int(c)].pop(0))
                quedan = True
    if len(seleccion) < n_max:
        print(f"Aviso: solo hay {len(seleccion)} imágenes disponibles (se pidieron {n_max}).")

    # Guardado del JSON
    resultado = [
        {"posicion": p, "indice_test": int(i), "clase": int(y_np[i])}
        for p, i in enumerate(seleccion)
    ]
    config.RUTA_MODELOS.mkdir(parents=True, exist_ok=True)
    ruta = config.RUTA_MODELOS / "imagenes_seleccionadas.json"
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(resultado, f, indent=2)
    print(f"Selección guardada en: {ruta}")
    return resultado


def verificar_seleccion(nombres_modelos, seleccion):
    """Verifica recalculando que cada imagen seleccionada sea correcta y sin
    empates para todos los modelos. Devuelve True si todas pasan."""
    
    X_train, y_train, X_test, y_test = datos.cargar_mnist(1.0)
    y_np = y_test.numpy()
    ok = True
    for nombre in nombres_modelos:
        modelo = modelos.cargar_modelo(nombre)
        logits = modelos.predecir_logits(modelo, X_test)
        correctas = _correctas_con_margen(logits, y_np)
        for item in seleccion:
            i = item["indice_test"]
            if not correctas[i]:
                ok = False
                print(f"  [ERROR] {nombre}: la imagen de test {i} no cumple (clase verdadera {y_np[i]}).")
    return ok
