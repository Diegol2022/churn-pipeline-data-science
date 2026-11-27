# Arquitectura del pipeline

## Flujo de datos

```mermaid
flowchart LR
    A[API Kaggle<br/>o IBM GitHub] -->|CSV crudo| B[src/ingesta.py]
    B -->|data/raw/telco_churn_raw.csv| C[src/etl.py<br/>Polars + DuckDB]
    C -->|data/processed/*.parquet| D[src/db.py<br/>SQLAlchemy 2.0]
    D -->|data/churn.db| E[src/train.py<br/>Scikit-Learn]
    E -->|tabla predicciones| D
    E --> F[models/ + reports/]
```

Cada etapa lee **solo** la salida de la etapa anterior, así que se pueden correr por
separado (`python -m src.<etapa>`) o todas juntas (`python main.py`).

| Etapa | Módulo | Entrada | Salida | Tecnologías |
|---|---|---|---|---|
| 1. Ingesta | `src/ingesta.py` | API (Kaggle / IBM GitHub) | `data/raw/telco_churn_raw.csv`, `ingesta_metadata.json` | requests, python-dotenv |
| 2. ETL | `src/etl.py` | CSV crudo | `data/processed/telco_churn_procesado.parquet` | Polars, DuckDB |
| 3. Persistencia | `src/db.py` | Parquet | `data/churn.db` (SQLite) | SQLAlchemy 2.0 |
| 4. Modelado | `src/train.py` | Base SQLite (JOIN) | `models/modelo_churn.joblib`, `reports/*`, tabla `predicciones` | Scikit-Learn |

## Decisiones de diseño

**Ingesta con dos fuentes.** La fuente principal es la API REST de Kaggle, que pide
credenciales (`config/.env`). Si no hay credenciales o la API falla, se usa el CSV
público del repositorio oficial de IBM. Así cualquier persona puede reproducir el
proyecto sin crearse una cuenta. El CSV se valida (columnas esperadas y mínimo de filas)
y se guarda junto a una metadata con la fuente, la fecha y el hash SHA-256.

**Polars para limpiar, DuckDB para SQL.** Polars tipa y normaliza: `TotalCharges` viene
como texto con blancos en clientes de antigüedad 0 (se imputa 0, porque todavía no
pagaron nada), las columnas Yes/No pasan a booleanas y los valores "No internet service"
y "No phone service" se tratan como "No". DuckDB consulta el DataFrame de Polars sin
copiarlo, corre los controles de calidad (IDs duplicados, valores negativos) y crea tres
variables nuevas:

- `cantidad_servicios`: cuántos servicios adicionales tiene el cliente (0 a 6).
- `cargo_promedio_mensual`: `cargo_total / antiguedad_meses`.
- `tramo_antiguedad`: 0-11, 12-23, 24-47 y 48+ meses.

**Modelo relacional normalizado.** Se separan los datos del cliente (`clientes`), la
facturación y el target (`contratos`) y los servicios contratados (`servicios`), todos
1:1 por `customer_id`. La carga es idempotente: se puede ejecutar varias veces sin
duplicar filas. La tabla `cargas` audita cada ejecución.

**Selección de modelo sin overfitting.** `GridSearchCV` (5 folds estratificados) compara
Regresión Logística y Random Forest. En lugar de quedarse con el F1 de CV más alto sin
más, el criterio de `refit` descarta las combinaciones con una brecha train-validación
mayor a 0,05 y elige la mejor entre las que quedan. El set de prueba (20 %) solo se usa
al final.

## Diccionario de datos (tablas de la base)

### `clientes`
| Columna | Tipo | Descripción |
|---|---|---|
| customer_id | TEXT (PK) | Identificador del cliente |
| genero | TEXT | Male / Female |
| adulto_mayor | BOOL | Mayor de 65 años |
| tiene_pareja | BOOL | Tiene pareja |
| tiene_dependientes | BOOL | Tiene personas a cargo |

### `contratos`
| Columna | Tipo | Descripción |
|---|---|---|
| customer_id | TEXT (PK, FK) | Cliente |
| antiguedad_meses | INT | Meses como cliente |
| tramo_antiguedad | TEXT | 0-11 / 12-23 / 24-47 / 48+ |
| tipo_contrato | TEXT | Month-to-month / One year / Two year |
| factura_digital | BOOL | Factura sin papel |
| metodo_pago | TEXT | Medio de pago |
| cargo_mensual | REAL | Cargo mensual actual |
| cargo_total | REAL | Total facturado histórico |
| cargo_promedio_mensual | REAL | cargo_total / antigüedad |
| churn | INT | **Target**: 1 = se dio de baja |

### `servicios`
| Columna | Tipo | Descripción |
|---|---|---|
| customer_id | TEXT (PK, FK) | Cliente |
| servicio_telefono, lineas_multiples | BOOL | Telefonía |
| tipo_internet | TEXT | DSL / Fiber optic / No |
| seguridad_online, backup_online, proteccion_dispositivo, soporte_tecnico, streaming_tv, streaming_peliculas | BOOL | Servicios adicionales |
| cantidad_servicios | INT | Suma de los 6 servicios adicionales |

### `predicciones`
| Columna | Tipo | Descripción |
|---|---|---|
| customer_id | TEXT (PK, FK) | Cliente |
| probabilidad_churn | REAL | Probabilidad estimada por el modelo |
| prediccion | INT | 1 si la probabilidad ≥ 0,5 |
| conjunto | TEXT | train / test |
| modelo | TEXT | Clasificador usado |
| fecha | DATETIME | Fecha de la predicción |
