"""Tests unitarios de las funciones clave del pipeline (no requieren internet)."""

import numpy as np
import polars as pl
import pytest
from sqlalchemy import create_engine

from src import db, etl, ingesta, train

ENCABEZADO = (
    "customerID,gender,SeniorCitizen,Partner,Dependents,tenure,PhoneService,MultipleLines,"
    "InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,"
    "StreamingMovies,Contract,PaperlessBilling,PaymentMethod,MonthlyCharges,TotalCharges,Churn"
)


@pytest.fixture
def crudo() -> pl.DataFrame:
    filas = [
        ["0001-A", "Female", 0, "Yes", "No", 0, "No", "No phone service", "DSL", "No", "Yes", "No",
         "No", "No", "No", "Month-to-month", "Yes", "Electronic check", 29.85, " ", "No"],
        ["0002-B", "Male", 1, "No", "No", 34, "Yes", "No", "Fiber optic", "Yes", "No", "Yes", "No",
         "Yes", "No internet service", "One year", "No", "Mailed check", 56.95, "1889.5", "Yes"],
    ]
    columnas = ENCABEZADO.split(",")
    return pl.DataFrame(filas, schema=columnas, orient="row").with_columns(pl.col("TotalCharges").cast(pl.Utf8))


def test_limpiar_tipos_y_nulos(crudo):
    df = etl.limpiar(crudo)
    assert df["cargo_total"].to_list() == [0.0, 1889.5]  # blanco -> 0 para antigüedad 0
    assert df["churn"].to_list() == [0, 1]
    assert df["lineas_multiples"].to_list() == [False, False]  # "No phone service" -> False
    assert df["adulto_mayor"].dtype == pl.Boolean


def test_enriquecer_con_duckdb(crudo):
    df = etl.enriquecer_con_duckdb(etl.limpiar(crudo))
    assert df["cantidad_servicios"].to_list() == [1, 3]
    assert df["tramo_antiguedad"].to_list() == ["0-11", "24-47"]
    assert df["cargo_promedio_mensual"][0] == pytest.approx(29.85)


def test_enriquecer_rechaza_duplicados(crudo):
    duplicado = pl.concat([crudo, crudo.head(1)])
    with pytest.raises(ValueError, match="duplicados"):
        etl.enriquecer_con_duckdb(etl.limpiar(duplicado))


def test_validar_csv_columnas_faltantes():
    with pytest.raises(ingesta.IngestaError, match="Faltan columnas"):
        ingesta.validar_csv(b"customerID,gender\n1,Male\n")


def test_persistencia_y_lectura(crudo, tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    procesado = etl.enriquecer_con_duckdb(etl.limpiar(crudo))
    assert db.cargar(procesado, engine) == 2
    assert db.cargar(procesado, engine) == 2  # idempotente: no duplica filas
    leido = db.leer_dataset(engine)
    assert len(leido) == 2
    assert set(train.COLS_NUMERICAS + train.COLS_CATEGORICAS + train.COLS_BOOLEANAS) <= set(leido.columns)


def test_seleccion_descarta_modelos_con_overfitting():
    cv_results = {
        "mean_test_f1": np.array([0.70, 0.65, 0.60]),
        "mean_train_f1": np.array([0.90, 0.67, 0.61]),  # el primero tiene brecha 0.20
    }
    assert train.elegir_mejor_sin_overfitting(cv_results) == 1
