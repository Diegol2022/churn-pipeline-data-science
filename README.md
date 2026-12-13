# Predicción de Churn en Telecomunicaciones: pipeline de ciencia de datos de punta a punta

Proyecto integrador del programa de Data Science. Cubre la cadena completa: **ingesta
desde una API → transformación con Polars y DuckDB → persistencia con SQLAlchemy → modelo
de Machine Learning con Scikit-Learn**, y termina con una predicción de churn por cliente.

## El problema

Una empresa de telecomunicaciones pierde clientes todos los meses (*churn*). Retener a un
cliente es mucho más barato que conseguir uno nuevo, así que el equipo comercial necesita
saber **qué clientes tienen más riesgo de irse** para ofrecerles una acción de retención
antes de que se vayan.

Es un problema de **clasificación binaria supervisada**: con el historial de 7.043
clientes del dataset *Telco Customer Churn* (IBM), el modelo estima la probabilidad de que
cada cliente se dé de baja.

## Arquitectura

```mermaid
flowchart LR
    A[API Kaggle<br/>o IBM GitHub] -->|CSV crudo| B[Ingesta]
    B -->|data/raw| C[ETL<br/>Polars + DuckDB]
    C -->|data/processed| D[(SQLite<br/>SQLAlchemy 2.0)]
    D -->|JOIN| E[Entrenamiento<br/>Scikit-Learn]
    E -->|predicciones| D
    E --> F[models/ y reports/]
```

Cada etapa consume la salida de la anterior. Las decisiones de diseño y el diccionario de
datos están en [docs/arquitectura.md](docs/arquitectura.md).

## Estructura del repositorio

```
.
├── config/
│   └── .env.example        # Plantilla de variables de entorno (copiar como config/.env)
├── data/
│   ├── raw/                # CSV descargado por la ingesta (generado)
│   ├── processed/          # Parquet limpio del ETL (generado)
│   └── churn.db            # Base SQLite (generada)
├── docs/
│   └── arquitectura.md     # Diseño, decisiones y diccionario de datos
├── models/                 # Modelo entrenado .joblib (generado)
├── reports/                # Métricas, resultados del GridSearch y gráficos
├── src/
│   ├── config.py           # Rutas relativas y lectura del .env
│   ├── ingesta.py          # Etapa 1: descarga desde la API
│   ├── etl.py              # Etapa 2: limpieza (Polars) y features (DuckDB)
│   ├── db.py               # Etapa 3: modelos ORM y carga con SQLAlchemy 2.0
│   └── train.py            # Etapa 4: Pipeline + GridSearchCV + métricas
├── tests/
│   └── test_pipeline.py    # Tests unitarios (pytest)
├── main.py                 # Orquestador: corre todo el pipeline
├── requirements.txt
└── README.md
```

## Instalación

**Requisitos:** Python 3.10 o superior y Git. Probado con Python 3.10 (DuckDB 1.5) y
Python 3.15 (DuckDB 2.0). `requirements.txt` fija un rango de versiones con cota superior
para cada librería, así una versión mayor futura no rompe la instalación.

```bash
git clone https://github.com/Diegol2022/churn-pipeline-data-science.git
cd churn-pipeline-data-science
```

Crear y activar el entorno virtual:

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

Instalar las dependencias:

```bash
pip install -r requirements.txt
```

### Configurar las credenciales (opcional)

```bash
# Windows
copy config\.env.example config\.env
# macOS / Linux
cp config/.env.example config/.env
```

Completá `KAGGLE_USERNAME` y `KAGGLE_KEY` en `config/.env` (se generan en
[kaggle.com/settings](https://www.kaggle.com/settings), sección **API → Create New
Token**). El archivo `config/.env` está en `.gitignore`, así que nunca se sube al repo.

> **Sin credenciales también funciona:** si `config/.env` no existe o las claves están
> vacías, la ingesta descarga el mismo dataset desde el repositorio público de IBM en
> GitHub.

## Uso

### Todo el pipeline con un solo comando

```bash
python main.py
```

Tarda unos 30 segundos y deja todo generado: CSV crudo, Parquet, base SQLite, modelo,
métricas y predicciones.

### Etapa por etapa

```bash
python -m src.ingesta   # 1. Descarga desde la API      -> data/raw/telco_churn_raw.csv
python -m src.etl       # 2. Limpieza y features         -> data/processed/telco_churn_procesado.parquet
python -m src.db        # 3. Carga en la base SQLite     -> data/churn.db
python -m src.train     # 4. GridSearchCV + evaluación   -> models/, reports/, tabla predicciones
```

También se puede retomar desde una etapa: `python main.py --desde train`.

### Tests

El proyecto incluye tests automáticos escritos con [pytest](https://docs.pytest.org/).
Cada test corre una parte del pipeline con datos de ejemplo y comprueba que el
resultado sea el esperado. No necesitan internet ni datos descargados: usan un
dataset mínimo armado en el propio test y una base SQLite temporal.

```bash
pytest
```

Están en [`tests/test_pipeline.py`](tests/test_pipeline.py) y cubren cada etapa:

| Test | Etapa | Qué verifica |
|---|---|---|
| `test_limpiar_tipos_y_nulos` | ETL (Polars) | Convierte bien los tipos y pasa los `cargo_total` en blanco a 0 |
| `test_enriquecer_con_duckdb` | ETL (DuckDB) | Calcula bien las variables nuevas, como `cantidad_servicios` |
| `test_enriquecer_rechaza_duplicados` | ETL (DuckDB) | Frena con un error si hay clientes con el ID repetido |
| `test_validar_csv_columnas_faltantes` | Ingesta | Rechaza un CSV al que le faltan columnas |
| `test_persistencia_y_lectura` | Base de datos | Guarda los datos en SQLite y los lee igual que como entraron |
| `test_seleccion_descarta_modelos_con_overfitting` | Modelo | Descarta los modelos con una brecha entre train y test mayor a 0,05 |

### Checklist: validar el pipeline en un entorno limpio

Para comprobar que el proyecto es reproducible desde cero, como lo haría otra persona
que clona el repo:

- [ ] Clonar el repo en una carpeta nueva (sin `.venv`, `data/churn.db` ni archivos generados).
- [ ] Crear un entorno virtual nuevo y activarlo (ver [Instalación](#instalación)).
- [ ] `pip install -r requirements.txt` termina sin errores.
- [ ] `pytest` muestra **6 passed**.
- [ ] `python main.py` termina con `Pipeline completo` y sin líneas `ERROR`.
- [ ] Se generaron `data/raw/telco_churn_raw.csv`, `data/processed/telco_churn_procesado.parquet`,
      `data/churn.db` y `models/modelo_churn.joblib`.
- [ ] La base tiene 7.043 filas en `clientes` y en `predicciones`:
  ```bash
  python -c "import sqlite3; c=sqlite3.connect('data/churn.db'); print([c.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ('clientes','predicciones')])"
  ```
- [ ] `reports/metricas.json` muestra `"hay_overfitting": false` y métricas de test parecidas
      a las de la sección [Resultados](#resultados).

Si ya tenías una base de una corrida anterior, borrá `data/churn.db` antes de ejecutar
`python main.py`. La carga es idempotente, pero así la validación arranca realmente desde cero.

### Consultar las predicciones

Las predicciones quedan en la tabla `predicciones` de `data/churn.db`. Por ejemplo, los
10 clientes con más riesgo de irse:

```bash
python -c "import sqlite3; c=sqlite3.connect('data/churn.db'); [print(r) for r in c.execute('SELECT customer_id, probabilidad_churn FROM predicciones ORDER BY probabilidad_churn DESC LIMIT 10')]"
```

## Resultados

`GridSearchCV` con validación cruzada estratificada de 5 folds comparó **20 combinaciones**
de Regresión Logística y Random Forest, optimizando F1. Para evitar overfitting, solo
se aceptan combinaciones con una brecha train-validación ≤ 0,05.

**Modelo elegido:** `RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=20, class_weight="balanced")`

| Métrica | CV (5 folds) | Train | **Test** (1.409 clientes) |
|---|---|---|---|
| Accuracy | — | 0,780 | **0,757** |
| Precision | 0,537 ± 0,022 | 0,558 | **0,528** |
| Recall | 0,787 ± 0,021 | 0,827 | **0,770** |
| F1 | 0,638 ± 0,017 | 0,666 | **0,627** |
| ROC-AUC | 0,847 ± 0,016 | 0,880 | **0,845** |

**Matriz de confusión (test):** VN = 778 · FP = 257 · FN = 86 · VP = 288

> Resultados obtenidos con Python 3.15, scikit-learn 1.10 y DuckDB 2.0. Con versiones
> anteriores de las librerías (por ejemplo, Python 3.10 con scikit-learn 1.7) los números
> pueden variar en el tercer decimal y el GridSearch puede elegir otra profundidad del
> Random Forest, siempre sin overfitting.

![Evaluación del modelo](reports/evaluacion_modelo.png)

### Interpretación

- **Sin overfitting evidente:** la brecha de F1 entre train y test es de 0,039 (por debajo
  del umbral de 0,05), y el desempeño en test coincide con la validación cruzada.
- **El modelo detecta el 77 % de los clientes que se van** (288 de 374). Para este
  negocio el recall es la métrica clave: un falso negativo es un cliente perdido sin
  chance de retenerlo, mientras que un falso positivo solo cuesta una acción de retención
  de más.
- Frente a la Regresión Logística base de la pre-entrega (recall 0,575), los falsos
  negativos bajan de 159 a 86.
- El ETL muestra que el **tipo de contrato** es el factor más fuerte: 42,7 % de churn en
  contratos mes a mes contra 2,8 % en contratos de dos años.

El detalle completo queda en `reports/metricas.json`, `reports/classification_report.txt`
y `reports/grid_search_resultados.csv`.

## Tecnologías

Python · requests · python-dotenv · **Polars** · **DuckDB** · **SQLAlchemy 2.0** · SQLite ·
pandas · **Scikit-Learn** · matplotlib · pytest

## Fuente de datos

- [Telco Customer Churn — Kaggle (blastchar)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- [Telco Customer Churn — IBM (GitHub)](https://github.com/IBM/telco-customer-churn-on-icp4d)

## Autor

Diego Boim
