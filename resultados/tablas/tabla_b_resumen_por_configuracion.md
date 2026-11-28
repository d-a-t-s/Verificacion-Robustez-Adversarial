# Tabla B: resumen por configuración y solver

`mipgap_medio_pct` solo incluye resoluciones con incumbente y `objetivo_medio` solo donde hay adversarial. Con límite de tiempo la media está sesgada: preferir la mediana y `n_limite_tiempo`.

| config_id | arquitectura | eps | solver | n_imagenes | n_optimo | n_infactible | n_limite_tiempo | n_otro | tiempo_medio_s | tiempo_mediano_s | mipgap_medio_pct | objetivo_medio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arq=c16_eps=0.1 | c16 | 0.1 | gurobi | 5 | 5 | 0 | 0 | 0 | 0.586 | 0.611 | 3.08311e-07 | 0.041565 |
| arq=c16_eps=0.1 | c16 | 0.1 | cplex | 5 | 5 | 0 | 0 | 0 | 0.6678 | 0.671 | 0.000682787 | 0.041565 |
| arq=c32x2_eps=0.1 | c32x2 | 0.1 | gurobi | 5 | 5 | 0 | 0 | 0 | 7.4784 | 4.645 | 0 | 0.0415756 |
| arq=c32x2_eps=0.1 | c32x2 | 0.1 | cplex | 5 | 5 | 0 | 0 | 0 | 10.4004 | 11.772 | 0.00081861 | 0.0415756 |
| arq=c64x2_eps=0.1 | c64x2 | 0.1 | gurobi | 5 | 4 | 0 | 1 | 0 | 1211.79 | 451.137 | 10.8574 | 0.0411006 |
| arq=c64x2_eps=0.1 | c64x2 | 0.1 | cplex | 5 | 4 | 0 | 1 | 0 | 2049.8 | 1995.46 | 2.79503 | 0.0411006 |
| arq=c64x2_eps=0.05 | c64x2 | 0.05 | gurobi | 5 | 3 | 2 | 0 | 0 | 800.042 | 231.977 | 0 | 0.0270573 |
| arq=c64x2_eps=0.05 | c64x2 | 0.05 | cplex | 5 | 3 | 2 | 0 | 0 | 198.496 | 217.663 | 0.00520532 | 0.0270573 |
| arq=c64x2_eps=0.2 | c64x2 | 0.2 | gurobi | 5 | 5 | 0 | 0 | 0 | 718.736 | 835.258 | 0 | 0.0411006 |
| arq=c64x2_eps=0.2 | c64x2 | 0.2 | cplex | 5 | 2 | 0 | 3 | 0 | 2327.06 | 3600.05 | 11.3866 | 0.0411006 |
