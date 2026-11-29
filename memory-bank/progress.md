# Registro de avance

## Fase 0 — Setup (2026-11-29) ✅ — validada (`OK fase 0`)

- Limpieza de la plantilla: eliminados `main.py`, `server.py` y `README.es.md`; se conserva `learn.json`.
- `README.md` reescrito en español con objetivo, dataset, métrica F2, estructura y ejecución.
- Plan resumido en `memory-bank/history/plan-fases.md`.
- `requirements.txt`, `.gitignore`, carpetas `notebooks/` y `results/`.
- Notebook `notebooks/streamloop_churn_tuning.ipynb` con título e introducción.
- Versiones exactas fijadas en `requirements.txt` tras la validación.
- Dependencias instaladas con `pip install -r requirements.txt` y notebook ejecutado sin errores con `nbconvert`.

## Fase 1 — Línea base (2026-11-29) ✅ — validada (`OK fase 1`)

- Carga desde la URL, `customerID` eliminado, `TotalCharges` → numérico (11 `NaN`, sin imputar fuera del pipeline), `Churn` → 1/0. Shape (7043, 20); churn 26,54 %.
- Split estratificado 80/20 (`random_state=42`): train (5634, 19), test (1409, 19).
- Pipeline: `ColumnTransformer` (mediana + `StandardScaler` / moda + `OneHotEncoder`) + `RandomForestClassifier(random_state=42)` en el paso `clf`.
- 🔒 Uso 1/2 del test set: recall 0,4759 · precision 0,6034 · F1 0,5321 · **F2 0,4969** · ROC-AUC 0,8162 · accuracy 0,7779. Matriz [[918, 117], [196, 178]].
- Métricas en `results/baseline_metrics.json`.
- Tras la validación: lectura de la línea base con cifras reales y nota sobre el uso determinista del test set.

## Fase 2 — RandomizedSearchCV (2026-11-29) ✅ — validada (`OK fase 2`, grid aprobado)

- `StratifiedKFold(5, shuffle=True, random_state=42)`, scoring F2, 50 iteraciones, solo `X_train` / `y_train`.
- Mejor F2 medio en CV: **0,7221** (`balanced`, `max_depth=4`, `log2`, `min_samples_leaf=4`, `min_samples_split=15`, `n_estimators=450`).
- Top 10 en `results/random_search_top10.csv` (F2 0,7197–0,7221; std 0,015–0,023).
- Hallazgos: `class_weight=None` muy inferior (máx. 0,5378); árboles poco profundos (4–6); más regularización en hojas ayuda; `n_estimators` poco relevante.
- Grid propuesto (144 combinaciones): `class_weight` {balanced, balanced_subsample} × `max_depth` {3, 4, 5, 6} × `max_features` {log2, 0.3, 0.5} × `min_samples_leaf` {5, 10, 15} × `min_samples_split` {10, 25}, con `n_estimators=300`.
- Tras la validación: nota en el notebook de que el F2 de CV no es comparable con el F2 de test de la línea base.

## Fase 3 — GridSearchCV (2026-11-29) ✅ — pendiente de validación del supervisor

- Grid de 144 combinaciones (el aprobado en la fase 2), mismo `cv` y `f2_scorer`, solo `X_train` / `y_train`.
- Mejor F2 medio en CV: **0,7246** (+0,0025 sobre el Random), std entre folds 0,0172.
- `best_params_`: `balanced`, `max_depth=6`, `max_features=0.3`, `min_samples_leaf=15`, `min_samples_split=10`, `n_estimators=300`.
- Ejecución completa del notebook: 18 min 17 s (una sola vez, en segundo plano).

## Pendiente

- Fase 4 — Análisis de estabilidad.
- Fase 5 — Modelo final y reporte.
