# Registro de avance

## Fase 0 — Setup (2026-11-29) ✅ — validada (`OK fase 0`)

- Limpieza de la plantilla: eliminados `main.py`, `server.py` y `README.es.md`; se conserva `learn.json`.
- `README.md` reescrito en español con objetivo, dataset, métrica F2, estructura y ejecución.
- Plan resumido en `memory-bank/history/plan-fases.md`.
- `requirements.txt`, `.gitignore`, carpetas `notebooks/` y `results/`.
- Notebook `notebooks/streamloop_churn_tuning.ipynb` con título e introducción.
- Versiones exactas fijadas en `requirements.txt` tras la validación.
- Dependencias instaladas con `pip install -r requirements.txt` y notebook ejecutado sin errores con `nbconvert`.

## Fase 1 — Línea base (2026-11-29) ✅ — pendiente de validación del supervisor

- Carga desde la URL, `customerID` eliminado, `TotalCharges` → numérico (11 `NaN`, sin imputar fuera del pipeline), `Churn` → 1/0. Shape (7043, 20); churn 26,54 %.
- Split estratificado 80/20 (`random_state=42`): train (5634, 19), test (1409, 19).
- Pipeline: `ColumnTransformer` (mediana + `StandardScaler` / moda + `OneHotEncoder`) + `RandomForestClassifier(random_state=42)` en el paso `clf`.
- 🔒 Uso 1/2 del test set: recall 0,4759 · precision 0,6034 · F1 0,5321 · **F2 0,4969** · ROC-AUC 0,8162 · accuracy 0,7779. Matriz [[918, 117], [196, 178]].
- Métricas en `results/baseline_metrics.json`.

## Pendiente

- Fase 2 — RandomizedSearchCV.
- Fase 3 — GridSearchCV.
- Fase 4 — Análisis de estabilidad.
- Fase 5 — Modelo final y reporte.
