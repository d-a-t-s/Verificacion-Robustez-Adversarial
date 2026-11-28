# Verificación de robustez adversarial de MLP con MILP (Gurobi vs CPLEX)

Dada una red neuronal ya entrenada (MLP con `Linear` + `ReLU`, MNIST), una imagen `x` y su clase `λ`, se busca la
perturbación `x'` de **menor norma infinito** que cambie la clase predicha, dentro de la caja
`x' ∈ [x-ε, x+ε] ∩ [0,1]`. Se plantea como un **MILP** (formulación de Tjeng et al. 2019) y se resuelve con
**Gurobi y CPLEX sobre el mismo archivo `.lp`**, para comparar ambos solvers.

- **Factible:** `x'` es un ejemplo adversarial y `t*` es la distorsión mínima (óptimo, o mejor incumbente si se agota el tiempo).
- **Infactible:** certificado de robustez dentro del radio `ε`.

## Idea del modelo

`min t` sujeto a: `-t ≤ x'_i - x_i ≤ t` (norma ∞) · capas lineales `s = W·y + b` · ReLU exacta por neurona según sus
cotas `[ℓ,u]` (estable inactiva: `y=0`; estable activa: `y=s`; inestable: 4 restricciones + binaria) · cambio de clase
`Σ c_k = 1`, `z_k - z_λ ≥ (ℓ_k - u_λ)(1 - c_k)` (el empate cuenta como adversarial).

Decisiones de diseño: cotas por aritmética de intervalos (sin refinamiento por LP), caja `ε` como parámetro de instancia,
pesos float64, solvers con parámetros por defecto salvo tiempo (pared), threads y semilla.

## Instalación

```bash
pip install -r requirements.txt
python scripts/etapa00_entorno.py      # verifica Python, torch, Gurobi y CPLEX
```

Gurobi y CPLEX deben ser **ediciones completas** (los paquetes de `pip` son de tamaño limitado). Para CPLEX:
instalar IBM CPLEX Optimization Studio 22.1.2 y ejecutar `docplex config --upgrade "<ruta de instalación de Studio>"`.

## Flujo (ejecutar desde la raíz, en este orden)

| Etapa | Script | Qué hace | Produce |
|---|---|---|---|
| 0 | `etapa00_entorno.py` | Prueba Gurobi, CPLEX y que el `.lp` sea interoperable | `resultados/lp/prueba_entorno.lp` |
| 1 | `etapa01_entrenar.py` (`--rapido`, `--modelos`) | Entrena los MLP en MNIST y comprueba los pesos extraídos | `modelos/<nombre>.pt` |
| 2 | `etapa02_seleccion.py` | Elige imágenes de test bien clasificadas por todos los modelos, balanceadas por clase | `modelos/imagenes_seleccionadas.json` |
| 3 | `etapa03_cotas.py` | Prueba las cotas por intervalos (casos a mano y muestreo) | — |
| 4 | `etapa04_milp.py` | Prueba el constructor del MILP en la red de juguete 2-2-2 (`t*=0.1`; infactible con `ε=0.05`) | `.lp` en `resultados/lp/` |
| 5 | `etapa05_solvers.py` | Prueba los wrappers de Gurobi/CPLEX y el límite de tiempo | logs |
| 6 | `etapa06_validacion.py` | Prueba el validador de adversariales | — |
| 7 | `etapa07_instancia.py` (`--juguete_2d`) | Una instancia de punta a punta con ambos solvers | tabla en consola |
| 8 | `etapa08_calibracion.py --parte a` / `--parte b --arq_base <arq>` | Barrido de arquitecturas y de `ε` para elegir la configuración final | `resultados/calibracion/*.csv` |
| 9 | `etapa09_experimento.py` | Experimento final (reanudable) | `resultados/crudos/resultados.csv`, `soluciones/`, `logs/solver/` |
| 10 | `etapa10_validar_resultados.py` | Valida cada `x'` contra la red y revisa consistencia entre solvers | `resultados/crudos/validacion.csv` |
| 11 | `etapa11_analisis.py` (`--tiempo_lineal`) | Tablas A (detalle), B (resumen por configuración y solver) y C (Gurobi vs CPLEX), y gráficos de evolución y de tiempos | `resultados/tablas/` (CSV y `.md`), `resultados/graficos/` (PNG) |

Cada script imprime en consola y guarda lo mismo en `resultados/logs/`, y termina con un `REPORTE DE VALIDACIÓN`
(`[OK]`/`[FALLA]`). Las etapas 1 a 8 sirven para probar y calibrar; la 9 produce los datos del informe, la 10 los valida y la 11 los resume en tablas y gráficos.

## Experimento final (etapas 9 a 11)

La configuración está en `config_experimento.py` (5 configuraciones × `N_IMAGENES` imágenes × 2 solvers, límite de
3600 s por MILP, ejecución secuencial y orden de solvers alternado).

```bash
python scripts/etapa09_experimento.py --dry_run          # muestra el plan y el peor caso, sin resolver
python scripts/etapa09_experimento.py --threads 16       # corrida real (pide confirmación; --si la omite)
python scripts/etapa10_validar_resultados.py             # solo necesita torch, torchvision y numpy
python scripts/etapa11_analisis.py                       # solo necesita pandas y matplotlib
```

La etapa 9 guarda cada resolución al terminar: si se interrumpe, basta relanzar y **no repite** lo ya resuelto (clave
`config_id`, `pos_imagen`, `solver`). Para repetir una configuración, borrar sus filas de `resultados.csv`. Durante la corrida
conviene no usar el equipo para tareas pesadas (afecta la comparación) y desactivar la suspensión.

## Estructura

```
config.py  config_experimento.py  requirements.txt
src/        utilidades, datos, modelos, seleccion, cotas, milp, solvers, validacion, juguete, pipeline
scripts/    un script por etapa (etapaNN_*.py)
datos/      MNIST            modelos/   MLP entrenados e imágenes seleccionadas
resultados/ logs, lp, soluciones, crudos, calibracion, tablas, graficos
```

## Limitaciones y notas

- El MIPGap no se define igual en ambos solvers; se reporta tal como lo informa cada uno (y sus parámetros por defecto
  difieren, p. ej. `MIPGapAbs` 1e-10 en Gurobi y 1e-6 en CPLEX; quedan registrados en el log).
- `OPTIMO` significa óptimo dentro de la tolerancia de gap por defecto del solver.
- Los empates cuentan como adversarial; la validación usa la tolerancia `TOL_VALIDACION` (1e-6), por lo que un `x'` sobre la
  frontera puede tener margen del orden de ±1e-9.
- Las cotas son por intervalos, sin refinamiento por LP; se verifica la copia float64 de los pesos entrenados.
- `tiempo_s` es tiempo de pared de la llamada de resolución (sin leer el `.lp`). En la corrida original incluía además la
  lectura del `.lp` (≈5-16 ms; corregido después en `src/solvers.py`).
- Gurobi redondea los coeficientes al escribir el `.lp` (error absoluto ≤ 1e-10); el efecto sobre los logits es < 1e-9.
- Con límite de tiempo, el tiempo real es mayor que el medido: la media de tiempos queda sesgada y las razones de tiempos
  pasan a ser cotas (columna `razon_tipo` de la Tabla C). Conviene usar la mediana y el número de instancias al límite.
- Con pocas imágenes por configuración y una sola semilla, las comparaciones entre solvers son descriptivas, no concluyentes.
