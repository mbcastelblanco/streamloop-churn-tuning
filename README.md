# StreamLoop · Ajustando el modelo de cancelación

Proyecto de 4Geeks Academy (AI Engineering): ajuste sistemático de hiperparámetros de un clasificador de cancelación (*churn*) de clientes.

## Objetivo

El tech lead quiere ver que se buscó de forma sistemática la mejor configuración del clasificador de churn y entender por qué se eligió la versión final. El proceso es:

1. **Línea base**: `RandomForestClassifier` con hiperparámetros por defecto.
2. **Búsqueda amplia y económica**: `RandomizedSearchCV`.
3. **Búsqueda precisa y focalizada**: `GridSearchCV` acotado alrededor de lo mejor del paso anterior.
4. **Análisis de estabilidad** de los mejores candidatos entre folds de validación cruzada.
5. **Modelo final** comparado con la línea base usando las mismas métricas.

## Dataset

[Telco Customer Churn (IBM)](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv). Se carga directamente desde la URL con `pandas.read_csv`.

- **Variable objetivo:** `Churn` (`Yes`/`No` → 1/0).
- `customerID` se descarta y `TotalCharges` se convierte a numérico (contiene cadenas vacías).

## Métrica: F2

Para el negocio, un cliente que cancela sin ser detectado (falso negativo) cuesta mucho más que una acción de retención innecesaria (falso positivo). Por eso las búsquedas optimizan **F2** (`make_scorer(fbeta_score, beta=2)`):

- da al recall el doble de peso que a la precision;
- no premia al modelo trivial «todos cancelan», que tendría recall 1.0 pero precision muy baja;
- evita la `accuracy`, engañosa con clases desbalanceadas.

## Garantías anti-fuga

- Todo el preprocesamiento (imputación, escalado, one-hot) vive dentro de un `Pipeline`.
- `train_test_split` estratificado (80/20, `random_state=42`) antes de cualquier modelado.
- Las búsquedas usan solo `X_train` / `y_train` con `StratifiedKFold(5)`.
- El test set se usa exactamente dos veces: línea base y modelo final.

## Resultados

Reporte completo: **[tuning_report.md](tuning_report.md)**.

Modelo final: `RandomForestClassifier` con `class_weight=balanced`, `max_depth=6`, `max_features=0.3`, `min_samples_leaf=15`, `min_samples_split=10` y `n_estimators=300`, elegido con `RandomizedSearchCV` (50 configuraciones) y después `GridSearchCV` (144 combinaciones), optimizando F2 con validación cruzada de 5 folds sobre train.

Comparación en el **mismo test set** (1409 clientes, 374 cancelan):

| Métrica | Línea base | Ajustado |
|---|---:|---:|
| Recall | 0,4759 | **0,7995** |
| Precision | 0,6034 | 0,5173 |
| F1 | 0,5321 | 0,6282 |
| **F2** | 0,4969 | **0,7208** |
| ROC-AUC | 0,8162 | 0,8435 |
| Accuracy | 0,7779 | 0,7488 |

El modelo ajustado detecta 299 de las 374 cancelaciones (frente a 178): pasa de 196 a 75 falsos negativos, a cambio de pasar de 117 a 279 retenciones innecesarias. El F2 de validación cruzada (0,7246) no se compara con estas cifras de test.

## Estructura del repositorio

| Ruta | Contenido |
|------|-----------|
| `notebooks/streamloop_churn_tuning.ipynb` | Notebook principal con todo el proceso |
| `results/` | Métricas (JSON), tablas (CSV) y gráficos generados por el notebook |
| `tuning_report.md` | Reporte final del ajuste |
| `memory-bank/` | Plan por fases y registro de avance |
| `requirements.txt` | Dependencias de Python |
| `learn.json` | Metadatos del proyecto en 4Geeks |

## Cómo ejecutar

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/streamloop_churn_tuning.ipynb
```

El notebook también se puede abrir y ejecutar de forma interactiva con Jupyter o VS Code. Todos los procesos aleatorios usan `random_state=42`.
