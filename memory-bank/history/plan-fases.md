# Plan por fases — StreamLoop: ajuste del modelo de cancelación

| Fase | Contenido | Entregables |
|------|-----------|-------------|
| 0 | Setup: limpieza de la plantilla, README, memory-bank, dependencias, `.gitignore`, carpetas y notebook inicial | `README.md`, `requirements.txt`, `.gitignore`, `notebooks/streamloop_churn_tuning.ipynb` |
| 1 | Línea base: carga y limpieza mínima, split estratificado 80/20, pipeline de preprocesamiento + `RandomForestClassifier` por defecto, primer uso del test set | `results/baseline_metrics.json` |
| 2 | `RandomizedSearchCV` (50 iteraciones, F2, `StratifiedKFold(5)`) solo sobre train y análisis de la región prometedora | `results/random_search_top10.csv` |
| 3 | `GridSearchCV` acotado (≤ ~150 combinaciones) alrededor de lo mejor del Random | `best_params_` y `best_score_` en el notebook |
| 4 | Estabilidad del top 5 del Grid entre folds, sin tocar el test; el supervisor elige el modelo final | `results/grid_top5_stability.csv`, `results/top5_folds_boxplot.png` |
| 5 | Evaluación del modelo elegido en test (segundo y último uso), comparativa con la línea base y reporte | `results/final_metrics.json`, `tuning_report.md` |

Reglas transversales: `random_state=42`, métrica de búsqueda F2, preprocesamiento dentro del pipeline, test set usado solo dos veces, una fase cada vez con informe y validación.
