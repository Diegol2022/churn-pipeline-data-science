"""Etapa 2 — Pipeline de transformación con Polars + DuckDB.

* **Polars**: lectura del CSV crudo, tipado, limpieza y normalización
  (nombres en snake_case, Yes/No -> booleanos, ``TotalCharges`` a numérico).
* **DuckDB**: controles de calidad y feature engineering en SQL directamente
  sobre el DataFrame de Polars (sin copiar datos).

Entrada: ``data/raw/telco_churn_raw.csv`` (generado por la ingesta).
Salida:  ``data/processed/telco_churn_procesado.parquet``.

Uso:  python -m src.etl
"""

from __future__ import annotations

import duckdb
import polars as pl

from src import config

log = config.get_logger("etl")

RENOMBRAR = {
    "customerID": "customer_id",
    "gender": "genero",
    "SeniorCitizen": "adulto_mayor",
    "Partner": "tiene_pareja",
    "Dependents": "tiene_dependientes",
    "tenure": "antiguedad_meses",
    "PhoneService": "servicio_telefono",
    "MultipleLines": "lineas_multiples",
    "InternetService": "tipo_internet",
    "OnlineSecurity": "seguridad_online",
    "OnlineBackup": "backup_online",
    "DeviceProtection": "proteccion_dispositivo",
    "TechSupport": "soporte_tecnico",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_peliculas",
    "Contract": "tipo_contrato",
    "PaperlessBilling": "factura_digital",
    "PaymentMethod": "metodo_pago",
    "MonthlyCharges": "cargo_mensual",
    "TotalCharges": "cargo_total",
    "Churn": "churn",
}

# Columnas Yes/No (o "No internet service" / "No phone service", que equivalen a No)
COLUMNAS_BOOLEANAS = [
    "tiene_pareja", "tiene_dependientes", "servicio_telefono", "lineas_multiples",
    "seguridad_online", "backup_online", "proteccion_dispositivo", "soporte_tecnico",
    "streaming_tv", "streaming_peliculas", "factura_digital",
]
SERVICIOS_ADICIONALES = [
    "seguridad_online", "backup_online", "proteccion_dispositivo",
    "soporte_tecnico", "streaming_tv", "streaming_peliculas",
]


def leer_crudo() -> pl.DataFrame:
    """Lee el CSV crudo. ``TotalCharges`` se lee como texto porque trae blancos."""
    if not config.RAW_FILE.exists():
        raise FileNotFoundError(
            f"No existe {config.RAW_FILE.relative_to(config.ROOT_DIR)}. "
            "Ejecutá primero la ingesta: python -m src.ingesta"
        )
    return pl.read_csv(config.RAW_FILE, schema_overrides={"TotalCharges": pl.Utf8})


def limpiar(df: pl.DataFrame) -> pl.DataFrame:
    """Tipado, normalización de categorías y manejo de nulos con Polars."""
    df = df.rename(RENOMBRAR)

    df = df.with_columns(
        pl.col(pl.Utf8).str.strip_chars(),
    ).with_columns(
        # Clientes con antigüedad 0 traen cargo_total vacío: todavía no pagaron nada
        pl.col("cargo_total").cast(pl.Float64, strict=False).fill_null(0.0),
        pl.col("adulto_mayor").cast(pl.Boolean),
        (pl.col("churn") == "Yes").cast(pl.Int8),
        *[(pl.col(c) == "Yes").alias(c) for c in COLUMNAS_BOOLEANAS],
    )
    return df


def consultar_escalar(con: duckdb.DuckDBPyConnection, query: str):
    """Devuelve el primer valor de una consulta SQL.

    Usa ``limit(1).fetchall()`` porque DuckDB 2.0 eliminó ``fetchone()`` de las
    relaciones; esta forma funciona igual en DuckDB 1.x y 2.x.
    """
    return con.sql(query).limit(1).fetchall()[0][0]


def enriquecer_con_duckdb(df: pl.DataFrame) -> pl.DataFrame:
    """Controles de calidad y nuevas variables en SQL con DuckDB."""
    con = duckdb.connect()
    con.register("clientes", df)

    duplicados = consultar_escalar(
        con, "SELECT COUNT(*) - COUNT(DISTINCT customer_id) FROM clientes"
    )
    if duplicados:
        raise ValueError(f"Hay {duplicados} customer_id duplicados en los datos")

    negativos = consultar_escalar(
        con, "SELECT COUNT(*) FROM clientes WHERE cargo_mensual < 0 OR antiguedad_meses < 0"
    )
    if negativos:
        raise ValueError(f"Hay {negativos} filas con valores negativos")

    suma_servicios = " + ".join(f"CAST({c} AS INTEGER)" for c in SERVICIOS_ADICIONALES)
    resultado = con.sql(f"""
        SELECT
            *,
            {suma_servicios} AS cantidad_servicios,
            CASE
                WHEN antiguedad_meses = 0 THEN cargo_mensual
                ELSE ROUND(cargo_total / antiguedad_meses, 2)
            END AS cargo_promedio_mensual,
            CASE
                WHEN antiguedad_meses < 12 THEN '0-11'
                WHEN antiguedad_meses < 24 THEN '12-23'
                WHEN antiguedad_meses < 48 THEN '24-47'
                ELSE '48+'
            END AS tramo_antiguedad
        FROM clientes
        ORDER BY customer_id
    """).pl()
    con.register("resultado", resultado)

    resumen = con.sql("""
        SELECT tipo_contrato, COUNT(*) AS clientes, ROUND(AVG(churn) * 100, 1) AS tasa_churn_pct
        FROM resultado GROUP BY tipo_contrato ORDER BY tasa_churn_pct DESC
    """).pl()
    log.info("Tasa de churn por tipo de contrato:\n%s", resumen)
    con.close()
    return resultado


def ejecutar() -> pl.DataFrame:
    """Corre el ETL completo y guarda el resultado en Parquet."""
    config.ensure_dirs()
    crudo = leer_crudo()
    log.info("Leídas %s filas x %s columnas del CSV crudo", *crudo.shape)

    procesado = enriquecer_con_duckdb(limpiar(crudo))

    nulos = procesado.null_count().sum_horizontal().item()
    if nulos:
        raise ValueError(f"Quedaron {nulos} valores nulos después de la limpieza")

    procesado.write_parquet(config.PROCESSED_FILE)
    log.info(
        "ETL OK: %s filas x %s columnas -> %s",
        *procesado.shape, config.PROCESSED_FILE.relative_to(config.ROOT_DIR).as_posix(),
    )
    return procesado


if __name__ == "__main__":
    ejecutar()
