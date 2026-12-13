# Práctica 1 · Análisis, procesamiento y predicción supervisada

**Aprendizaje Automático · Máster en Inteligencia Artificial · UCLM · Curso 2026-27**

**Autores:** Juan Manuel Porrero Almansa y Pablo Porrero Almansa

**Repositorio:** https://github.com/jmpa10/AprendizajeAutomatico-P1

## Objetivo

Predecir el riesgo cardiovascular (`riesgo_cv`) en cada visita de un paciente al hospital, es decir, si sufrirá un evento cardiovascular grave en los próximos cinco años. Es un problema de clasificación binaria con clases desbalanceadas (22 % de visitas con riesgo), y la métrica de la competición de Kaggle es el F1-Score.

## Resultado final

| Estimación | F1 |
|---|---|
| Validación cruzada (5 folds agrupados por paciente) | 0,772 |
| 20 % de pacientes apartados (medido una sola vez) | 0,766 |
| Kaggle, leaderboard público | 0,757 |

**Modelo final:** un `Pipeline` con un `ColumnTransformer` de seis carriles (variables numéricas y síntomas de las notas, hospital, provincia, horario nocturno, TF-IDF de la nota de la visita y TF-IDF de las notas de todas las visitas del paciente) y una `LogisticRegression(class_weight='balanced', C=0.5)`. La probabilidad final combina la de la visita (70 %) y la media del paciente (30 %), con umbral de decisión 0,62.

## Contenido

| Fichero | Contenido |
|---|---|
| `01_EDA.ipynb` | Análisis exploratorio: variable objetivo, valores faltantes, atípicos, actividad física, notas médicas, visitas por paciente y columnas descartadas. |
| `02_modelado.ipynb` | Baseline, las 17 mejoras probadas (aceptadas y descartadas), comparativa de versiones, estimación final con pacientes apartados y predicciones para Kaggle. |
| `cardio_risk_train.csv`, `cardio_risk_test.csv` | Datos de la competición. |
| `sample_submission.csv` | Formato de envío de Kaggle. |
| `submissions/` | Un CSV por cada envío a Kaggle, numerados en orden. El final es `13_logistica_texto_paciente.csv`. |
| `requirements.txt` | Versiones exactas de las librerías utilizadas. |
| `Historial del repositorio.pdf` | Línea de tiempo de los commits y tabla con los hitos del trabajo. |

## Cómo ejecutarlo

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Después se abren los notebooks en orden (`01_EDA.ipynb` y `02_modelado.ipynb`) y se ejecutan de principio a fin. Con versiones distintas de las librerías, los resultados pueden variar en el tercer decimal.

## Decisiones principales

- **Validación:** `StratifiedGroupKFold` de 5 folds agrupando por paciente (`nhc`). Ningún paciente del test aparece en train, así que las visitas de un mismo paciente nunca se reparten entre entrenamiento y validación.
- **Sin fuga de datos:** todo el preprocesamiento va dentro del `Pipeline`, de modo que en cada fold solo se aprende de los datos de entrenamiento.
- **Limpieza:** colesterol por encima de 400 tratado como nulo, mediana de las tres presiones sistólicas y actividad física convertida a horas. No se elimina ninguna fila.
- **Notas médicas:** se distingue si un síntoma se afirma o se niega, y después se usa TF-IDF sobre el texto de la visita y del historial del paciente.
- **Modelos:** se compararon Random Forest, árbol de decisión, gradient boosting y regresión logística. La regresión logística fue la mejor en los cinco folds.
- **Criterio:** cada cambio se acepta solo si mejora la validación cruzada. Los descartados se mantienen en el notebook con sus conclusiones.

## Historial del trabajo

El repositorio recoge el trabajo de los dos autores desde el 17 de noviembre hasta el 12 de diciembre de 2026, con el historial completo de commits. El resumen visual está en `Historial del repositorio.pdf`.
