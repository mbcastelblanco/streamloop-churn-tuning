# Reporte de ajuste — Modelo de cancelación de StreamLoop

## 1. Resumen

Se ajustaron los hiperparámetros de un `RandomForestClassifier` que predice la cancelación (*churn*) de clientes (Telco Customer Churn, 7043 clientes, 26,5 % de churn) en dos etapas: una búsqueda amplia con `RandomizedSearchCV` (50 configuraciones) y una búsqueda focalizada con `GridSearchCV` (144 combinaciones). Ambas optimizan **F2** con validación cruzada estratificada de 5 folds, siempre sobre train.

El modelo final (`grid_search.best_estimator_`) detecta en test **299 de los 374 clientes que cancelan (recall 0,80)**, frente a 178 de 374 (0,48) de la línea base. Esto supone **121 cancelaciones detectadas más y 121 falsos negativos menos (de 196 a 75)**. A cambio, hay 162 retenciones innecesarias más (falsos positivos, de 117 a 279). El F2 en test sube de **0,4969 a 0,7208** (+0,22).

## 2. Línea base vs. modelo ajustado (test vs. test)

Las dos evaluaciones usan el mismo test set (1409 clientes, 20 % estratificado) y las mismas métricas. Es la **única comparación válida entre modelos**: test contra test.

| Métrica | Línea base | Ajustado | Diferencia |
|---|---:|---:|---:|
| Recall | 0,4759 | **0,7995** | +0,3235 |
| Precision | 0,6034 | 0,5173 | −0,0861 |
| F1 | 0,5321 | 0,6282 | +0,0960 |
| **F2** | 0,4969 | **0,7208** | **+0,2239** |
| ROC-AUC | 0,8162 | 0,8435 | +0,0274 |
| Accuracy | 0,7779 | 0,7488 | −0,0291 |

| Matriz de confusión (test) | Línea base | Ajustado |
|---|---:|---:|
| Verdaderos negativos (TN) | 918 | 756 |
| Falsos positivos (FP) | 117 | 279 |
| **Falsos negativos (FN)** | **196** | **75** |
| Verdaderos positivos (TP) | 178 | 299 |

> **El F2 de validación cruzada no se compara con el de test.** El 0,7246 de la búsqueda es una media sobre folds de *train* y sirve solo para comparar configuraciones entre sí dentro de la búsqueda. Los números de esta tabla salen todos de test. Que el F2 de test del modelo final (0,7208) quede muy cerca de su F2 de CV indica que la estimación de la validación cruzada era realista, pero no forma parte de la comparación con la línea base.

La caída de accuracy (−0,03) y de precision (−0,09) es el precio esperado y aceptado: el modelo marca más clientes como riesgo para no dejar escapar a los que cancelan. La ROC-AUC también sube (+0,03), así que el modelo ajustado no solo desplaza el umbral efectivo, sino que además ordena mejor a los clientes por riesgo.

Fuentes: `results/baseline_metrics.json`, `results/final_metrics.json`, `results/baseline_vs_final.csv`.

## 3. Hiperparámetros finales

Paso `clf` del pipeline, tal como los eligió `GridSearchCV` (`best_params_`):

| Hiperparámetro | Valor |
|---|---|
| `class_weight` | `balanced` |
| `max_depth` | 6 |
| `max_features` | 0.3 |
| `min_samples_leaf` | 15 |
| `min_samples_split` | 10 |
| `n_estimators` | 300 |
| `random_state` | 42 |

F2 medio en CV (train): 0,7246, con una std de 0,0172 entre folds. El modelo es `grid_search.best_estimator_`, reentrenado sobre todo `X_train` por `refit=True`, sin ningún reentrenamiento manual.

## 4. Métrica: F2, conectada al negocio

Para StreamLoop, un cliente que cancela sin ser detectado (falso negativo) cuesta mucho más que una acción de retención innecesaria (falso positivo): el primero es un ingreso perdido; el segundo, el coste de un descuento o una llamada.

- **F2** (`make_scorer(fbeta_score, beta=2)`) pondera el recall el doble que la precision, alineado con esa asimetría de costes.
- **No premia el modelo trivial** «todos cancelan» por encima de un modelo útil: tendría recall 1,0, pero con una precision de 0,265 su F2 en test sería ≈ 0,644, claramente por debajo del 0,7208 del modelo ajustado. Aun así, ese 0,644 es una referencia mínima a tener presente: F2 castiga la baja precision de forma moderada, no severa.
- **Se descarta la `accuracy`**: con un desbalance 73/27, un modelo que nunca predice cancelación ya rondaría el 73 %. La línea base lo ilustra: tiene la mayor accuracy (0,78) y, aun así, deja escapar a más de la mitad de los clientes que cancelan.

## 5. Proceso: Random → Grid

Las dos búsquedas usan solo `X_train` / `y_train`, el mismo `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` y el mismo `f2_scorer`, por lo que sus scores de CV son comparables entre sí.

### 5.1 `RandomizedSearchCV` (amplia y económica)

50 configuraciones muestreadas de un espacio amplio:

| Hiperparámetro | Espacio |
|---|---|
| `n_estimators` | `randint(100, 600)` |
| `max_depth` | `None`, 4, 6, 8, 10, 12, 16, 20 |
| `min_samples_split` | `randint(2, 30)` |
| `min_samples_leaf` | `randint(1, 20)` |
| `max_features` | `sqrt`, `log2`, 0.3, 0.5 |
| `class_weight` | `None`, `balanced`, `balanced_subsample` |

Mejor F2 medio en CV: **0,7221** (`balanced`, `max_depth=4`, `log2`, `min_samples_leaf=4`, `min_samples_split=15`, `n_estimators=450`). Top 10 en `results/random_search_top10.csv` (F2 de 0,7197 a 0,7221).

Lo que dejó claro:

- **`class_weight` es decisivo.** Sin pesos, el mejor F2 fue 0,5378; con `balanced` o `balanced_subsample` están las 10 mejores configuraciones.
- **Los árboles poco profundos (4–6) son los mejores.** Con `max_depth` 8–20 o `None`, el F2 medio baja a 0,69–0,71.
- **Más regularización en las hojas ayuda.** `min_samples_leaf` y `min_samples_split` tienen correlación de Spearman positiva con el F2 (ρ = 0,402 y 0,355).
- **`n_estimators` apenas influye**, y `sqrt` es el `max_features` más flojo.

### 5.2 `GridSearchCV` (precisa y focalizada)

Grid acotado alrededor de esa región, con 2 × 4 × 3 × 3 × 2 = **144 combinaciones**:

| Hiperparámetro | Valores | Motivo |
|---|---|---|
| `class_weight` | `balanced`, `balanced_subsample` | `None` muy inferior |
| `max_depth` | 3, 4, 5, 6 | Región buena; 3 explora por debajo |
| `max_features` | `log2`, 0.3, 0.5 | `sqrt` descartado |
| `min_samples_leaf` | 5, 10, 15 | Correlación positiva con el F2 |
| `min_samples_split` | 10, 25 | Correlación positiva, poco influyente |
| `n_estimators` | 300 (fijo) | Sin efecto claro; se fija para ahorrar cómputo |

Mejor F2 medio en CV: **0,7246**, +0,0025 sobre el Random.

El mejor quedó en el borde del grid (`max_depth=6`, `min_samples_leaf=15`), pero no se amplió:

- `max_depth` > 6 ya se exploró en el Random y fue peor.
- `min_samples_leaf` se exploró hasta 19 sin ventaja.
- La mejora Grid − Random (0,0025) es muy inferior a la std entre folds (0,0172), así que seguir buscando sería perseguir ruido.

## 6. Estabilidad entre folds y elección del modelo

Top 5 del Grid por F2 medio en CV (`results/grid_top5_stability.csv`, boxplot en `results/top5_folds_boxplot.png`):

| # | `max_depth` | `min_samples_leaf` | `min_samples_split` | Media | Std | Mín | Máx | Train | Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 6 | 15 | 10 | **0,7246** | 0,0172 | 0,6935 | 0,7417 | 0,7549 | 0,0303 |
| 2 | 6 | 15 | 25 | 0,7246 | 0,0172 | 0,6935 | 0,7417 | 0,7549 | 0,0303 |
| 3 | 6 | 10 | 25 | 0,7244 | 0,0139 | 0,6983 | 0,7362 | 0,7580 | 0,0336 |
| 4 | 6 | 5 | 10 | 0,7240 | 0,0139 | 0,6974 | 0,7366 | 0,7610 | 0,0370 |
| 5 | 5 | 10 | 25 | 0,7239 | 0,0149 | 0,6975 | 0,7407 | 0,7454 | 0,0215 |

Todos con `class_weight=balanced`, `max_features=0.3` y `n_estimators=300`. «Gap» = `mean_train_score − mean_test_score`.

**Se elige el candidato #1** (`grid_search.best_estimator_`):

1. **Las diferencias entre el top 5 son ruido.** Las medias difieren en ≤ 0,001 y las std van de 0,0139 a 0,0172, dentro del ruido de una estimación con 5 folds. La diferencia de peor fold (0,6935 en #1 frente a 0,6983 en #3) se concentra en el fold 1, que es el más difícil para los cinco candidatos.
2. **#1 es el más regularizado** (`min_samples_leaf=15`). El gap train−CV crece al bajar ese parámetro (0,030 → 0,034 → 0,037 con hojas de 15, 10 y 5). #3 y #4 son más estables por std, pero sobreajustan algo más.
3. **Elegir otro candidato exigiría reentrenar a mano** (prohibido) o repetir la búsqueda con un `refit` personalizado, todo para una diferencia que es ruido.
4. **#1 y #2 son idénticos.** Con hojas de 15, ningún nodo con menos de 30 muestras puede dividirse, así que `min_samples_split` no actúa.
5. **Alternativa considerada: #5** (`max_depth=5`, gap mínimo de 0,0215). Se descarta por tener menor media sin una ganancia de estabilidad relevante.

**Trade-off media vs. std:** se acepta la std algo mayor de #1 (0,0172 frente a 0,0139) porque esa diferencia es del mismo orden que el propio ruido entre folds. A cambio, se obtiene el modelo con más regularización y menor gap de entre los de profundidad 6. El F2 en test (0,7208) queda dentro del rango de los folds (0,6935–0,7417), lo que es coherente con esa estimación.

## 7. Garantías anti-fuga

- **Preprocesamiento dentro del `Pipeline`.** La imputación (mediana / moda), el `StandardScaler` y el `OneHotEncoder(handle_unknown="ignore")` viven en un `ColumnTransformer` dentro del pipeline, así que en cada fold se ajustan solo con los datos de entrenamiento de ese fold. Antes del split solo se hacen transformaciones que no aprenden de los datos: eliminar `customerID`, convertir `TotalCharges` a numérico y mapear `Churn` a 1/0.
- **Split antes de modelar.** `train_test_split(test_size=0.2, stratify=y, random_state=42)`.
- **Búsquedas solo en train.** `RandomizedSearchCV` y `GridSearchCV` se ajustan con `X_train` / `y_train`.
- **Test usado exactamente dos veces.** En el notebook, `X_test` / `y_test` solo aparecen en tres celdas de código: el split (celda 8) y las dos celdas marcadas `🔒 USO 1/2 DEL TEST SET — LÍNEA BASE` (celda 13) y `🔒 USO 2/2 DEL TEST SET — MODELO FINAL` (celda 36), verificado con `grep`. Reejecutar el notebook repite exactamente esas dos evaluaciones, porque todo es determinista con `random_state=42`. Ninguna decisión de ajuste se tomó mirando el test.
- **Sin reentrenamiento manual.** El modelo final es `grid_search.best_estimator_` tal cual.

## 8. Limitaciones y próximos pasos

- **Umbral de decisión.** Se usa el umbral por defecto (0,5). Ajustarlo con validación cruzada sobre train, por ejemplo con `TunedThresholdClassifierCV` optimizando F2 o un coste explícito FN/FP, podría mejorar el equilibrio recall/precision sin tocar los hiperparámetros.
- **Costes reales.** F2 es una aproximación de la asimetría de costes. Con el coste real de un FN (ingreso perdido) y de un FP (coste de retención), se podría optimizar directamente el beneficio esperado.
- **Ruido de la estimación.** Con 5 folds, diferencias de milésimas no son distinguibles. Usar `RepeatedStratifiedKFold` daría intervalos más estrechos para comparar candidatos.
- **Un único test set.** Las métricas de test vienen de 1409 clientes (374 churners), así que tienen su propia incertidumbre. Un intervalo por *bootstrap* las acotaría.
- **Otros modelos.** Solo se ajustó un Random Forest. Gradient boosting (`HistGradientBoostingClassifier`) o una regresión logística calibrada serían comparaciones naturales.
- **Calibración y monitorización.** Si las probabilidades se usan para priorizar campañas, convendría calibrarlas y vigilar la deriva de los datos en producción.
