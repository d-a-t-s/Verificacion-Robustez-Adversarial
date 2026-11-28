# Tabla C: Gurobi vs CPLEX por instancia

razon_tiempos = tiempo de CPLEX / tiempo de Gurobi. Un límite de tiempo censura el tiempo real (es al menos el límite), por eso razon_tipo indica si la razón es exacta, una cota inferior (CPLEX llegó al límite), una cota superior (Gurobi llegó al límite) o indeterminada (ambos). dif_objetivo_abs = |objetivo CPLEX - objetivo Gurobi| (mejores incumbentes).

| config_id | pos_imagen | indice_test | clase | estado_gurobi | estado_cplex | tiempo_gurobi_s | tiempo_cplex_s | razon_tiempos | razon_tipo | objetivo_gurobi | objetivo_cplex | dif_objetivo_abs | mas_rapido |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arq=c16_eps=0.1 | 0 | 9583 | 5 | OPTIMO | OPTIMO | 1.063 | 0.765 | 0.719661 | exacta | 0.0857467 | 0.0857467 | 2.77556e-17 | cplex |
| arq=c16_eps=0.1 | 1 | 3935 | 6 | OPTIMO | OPTIMO | 0.238 | 0.671 | 2.81933 | exacta | 0.0212129 | 0.0212129 | 1.38778e-17 | gurobi |
| arq=c16_eps=0.1 | 2 | 3734 | 0 | OPTIMO | OPTIMO | 0.646 | 0.484 | 0.749226 | exacta | 0.0340555 | 0.0340555 | 2.08167e-17 | cplex |
| arq=c16_eps=0.1 | 3 | 3109 | 7 | OPTIMO | OPTIMO | 0.372 | 0.6 | 1.6129 | exacta | 0.0151648 | 0.0151648 | 3.29597e-17 | gurobi |
| arq=c16_eps=0.1 | 4 | 4469 | 3 | OPTIMO | OPTIMO | 0.611 | 0.819 | 1.34043 | exacta | 0.0516451 | 0.0516451 | 2.77556e-17 | gurobi |
| arq=c32x2_eps=0.1 | 0 | 9583 | 5 | OPTIMO | OPTIMO | 4.645 | 10.854 | 2.33671 | exacta | 0.0649769 | 0.0649769 | 2.77556e-17 | gurobi |
| arq=c32x2_eps=0.1 | 1 | 3935 | 6 | OPTIMO | OPTIMO | 7.506 | 11.772 | 1.56835 | exacta | 0.0498367 | 0.0498367 | 2.08167e-16 | gurobi |
| arq=c32x2_eps=0.1 | 2 | 3734 | 0 | OPTIMO | OPTIMO | 3.616 | 4.234 | 1.17091 | exacta | 0.0402725 | 0.0402725 | 3.79823e-08 | gurobi |
| arq=c32x2_eps=0.1 | 3 | 3109 | 7 | OPTIMO | OPTIMO | 3.945 | 12.065 | 3.0583 | exacta | 0.0137511 | 0.0137511 | 1.04083e-17 | gurobi |
| arq=c32x2_eps=0.1 | 4 | 4469 | 3 | OPTIMO | OPTIMO | 17.68 | 13.077 | 0.739649 | exacta | 0.0390407 | 0.0390407 | 6.93889e-18 | cplex |
| arq=c64x2_eps=0.1 | 0 | 9583 | 5 | LIMITE_TIEMPO_CON_SOLUCION | OPTIMO | 3600.04 | 2651.58 | 0.736541 | cota superior | 0.0631048 | 0.0631048 | 0 | cplex |
| arq=c64x2_eps=0.1 | 1 | 3935 | 6 | OPTIMO | OPTIMO | 451.137 | 306.958 | 0.68041 | exacta | 0.0347874 | 0.0347874 | 2.99297e-10 | cplex |
| arq=c64x2_eps=0.1 | 2 | 3734 | 0 | OPTIMO | OPTIMO | 1932.49 | 1995.46 | 1.03259 | exacta | 0.0612261 | 0.0612261 | 1.09575e-09 | gurobi |
| arq=c64x2_eps=0.1 | 3 | 3109 | 7 | OPTIMO | LIMITE_TIEMPO_CON_SOLUCION | 30.646 | 3600.05 | 117.472 | cota inferior | 0.017978 | 0.017978 | 1.4356e-09 | gurobi |
| arq=c64x2_eps=0.1 | 4 | 4469 | 3 | OPTIMO | OPTIMO | 44.624 | 1694.96 | 37.9831 | exacta | 0.0284066 | 0.0284065 | 1.41864e-08 | gurobi |
| arq=c64x2_eps=0.05 | 0 | 9583 | 5 | INFACTIBLE | INFACTIBLE | 2788.24 | 56.41 | 0.0202314 | exacta | NA | NA | NA | cplex |
| arq=c64x2_eps=0.05 | 1 | 3935 | 6 | OPTIMO | OPTIMO | 65.584 | 288.676 | 4.40162 | exacta | 0.0347874 | 0.0347874 | 1.17961e-16 | gurobi |
| arq=c64x2_eps=0.05 | 2 | 3734 | 0 | INFACTIBLE | INFACTIBLE | 849.774 | 79.183 | 0.0931812 | exacta | NA | NA | NA | cplex |
| arq=c64x2_eps=0.05 | 3 | 3109 | 7 | OPTIMO | OPTIMO | 64.637 | 217.663 | 3.36747 | exacta | 0.017978 | 0.017978 | 5.55112e-17 | gurobi |
| arq=c64x2_eps=0.05 | 4 | 4469 | 3 | OPTIMO | OPTIMO | 231.977 | 350.546 | 1.51112 | exacta | 0.0284065 | 0.0284065 | 3.44024e-11 | gurobi |
| arq=c64x2_eps=0.2 | 0 | 9583 | 5 | OPTIMO | LIMITE_TIEMPO_CON_SOLUCION | 1044.1 | 3600.05 | 3.44799 | cota inferior | 0.0631048 | 0.0631048 | 1.55138e-08 | gurobi |
| arq=c64x2_eps=0.2 | 1 | 3935 | 6 | OPTIMO | OPTIMO | 287.249 | 437.808 | 1.52414 | exacta | 0.0347874 | 0.0347874 | 2.28983e-16 | gurobi |
| arq=c64x2_eps=0.2 | 2 | 3734 | 0 | OPTIMO | LIMITE_TIEMPO_CON_SOLUCION | 1362.1 | 3600.06 | 2.64303 | cota inferior | 0.0612261 | 0.0612261 | 6.21701e-10 | gurobi |
| arq=c64x2_eps=0.2 | 3 | 3109 | 7 | OPTIMO | LIMITE_TIEMPO_CON_SOLUCION | 64.976 | 3602.42 | 55.4424 | cota inferior | 0.017978 | 0.017978 | 2.08138e-10 | gurobi |
| arq=c64x2_eps=0.2 | 4 | 4469 | 3 | OPTIMO | OPTIMO | 835.258 | 394.934 | 0.472829 | exacta | 0.0284065 | 0.0284065 | 3.1225e-17 | cplex |
