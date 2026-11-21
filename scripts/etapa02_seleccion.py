"""ETAPA 2: selección de imágenes.

Elige imágenes de test correctas (con margen estricto) en todos los modelos,
balanceadas por clase  y guarda el JSON en modelos/.

Uso:
  python scripts/etapa02_seleccion.py (todos los modelos, n_max=20)
  python scripts/etapa02_seleccion.py --n_max 10 --modelos juguete
"""

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

try:
    import config
    from src import seleccion as seleccion_mod
    from src import utilidades
except ModuleNotFoundError as error:
    print(f"[ERROR] Falta una dependencia: {error}")
    print("Instala las dependencias con: pip install -r requirements.txt")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="ETAPA 2: selección de imágenes de test")
    parser.add_argument("--modelos", nargs="*", default=list(config.ARQUITECTURAS.keys()), help="modelos que deben clasificar bien las imágenes (por defecto: todos)")
    parser.add_argument("--n_max",   type=int,  default=20)
    parser.add_argument("--semilla", type=int,  default=config.SEMILLA)
    args = parser.parse_args()

    utilidades.crear_carpetas()
    utilidades.iniciar_log("etapa02_seleccion")
    utilidades.fijar_semillas(config.SEMILLA)

    print("=" * 64)
    print("ETAPA 2: SELECCIÓN DE IMÁGENES")
    print("=" * 64)
    print(f"Modelos: {args.modelos}")
    print(f"n_max: {args.n_max} | semilla: {args.semilla}")

    verificaciones = []

    faltan = [n for n in args.modelos if not (config.RUTA_MODELOS / f"{n}.pt").exists()]
    verificaciones.append(("Existen los .pt de todos los modelos pedidos", not faltan))
    if faltan:
        print(f"[ERROR] Faltan modelos: {faltan}. Ejecutar primero la etapa 1.")

    seleccion = None
    if not faltan:
        print("\n--- Selección de imágenes ---")
        seleccion = seleccion_mod.seleccionar_imagenes(args.modelos, n_max=args.n_max, semilla=args.semilla)
        print(f"Clases en orden: {[item['clase'] for item in seleccion]}")

        # Prefijos balanceados
        for n in (3, 5, 10):
            prefijo = seleccion[:n]
            conteo = {}

            for item in prefijo:
                conteo[item["clase"]] = conteo.get(item["clase"], 0) + 1

            texto = ", ".join(f"{c}:{conteo.get(c, 0)}" for c in range(10))
            print(f"n={n}: conteo por clase -> {texto}")
            
            distintas = len(prefijo) == n and len({item["clase"] for item in prefijo}) == n
            verificaciones.append((f"Prefijo n={n} tiene clases distintas", distintas))

        # Verificación recalculando con cada modelo
        print("\n--- Verificación recalculando con cada modelo ---")
        ok = seleccion_mod.verificar_seleccion(args.modelos, seleccion)
        verificaciones.append(("Todas las imágenes son correctas y sin empates en todos los modelos", ok))

        # Reproducibilidad: segunda ejecución
        print("\n--- Segunda ejecución (reproducibilidad) ---")
        seleccion_2 = seleccion_mod.seleccionar_imagenes(args.modelos, n_max=args.n_max, semilla=args.semilla)
        ruta_json = config.RUTA_MODELOS / "imagenes_seleccionadas.json"
        with open(ruta_json, encoding="utf-8") as f:
            guardada = json.load(f)
        verificaciones.append(
            ("Ejecutar dos veces da exactamente el mismo JSON",
             seleccion == seleccion_2 == guardada))

    errores = utilidades.reporte_validacion(verificaciones)
    utilidades.cerrar_log()
    return 1 if errores > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
