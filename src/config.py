"""Configuración central del proyecto.

Todas las rutas se construyen a partir de la raíz del repositorio, así el código
funciona en cualquier computadora sin rutas absolutas. Las variables sensibles
(credenciales de la API) se leen desde ``config/.env``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# Raíz del repositorio: la carpeta que contiene src/
ROOT_DIR = Path(__file__).resolve().parent.parent

CONFIG_DIR = ROOT_DIR / "config"
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

load_dotenv(CONFIG_DIR / ".env")

# --- Ingesta -----------------------------------------------------------------
KAGGLE_USERNAME = os.getenv("KAGGLE_USERNAME", "").strip()
KAGGLE_KEY = os.getenv("KAGGLE_KEY", "").strip()
KAGGLE_DATASET = os.getenv("KAGGLE_DATASET", "blastchar/telco-customer-churn")
KAGGLE_API_URL = "https://www.kaggle.com/api/v1/datasets/download/{dataset}"

# Fuente pública de respaldo (repositorio oficial de IBM), no requiere credenciales
FALLBACK_URL = os.getenv(
    "FALLBACK_URL",
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv",
)
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "30"))

RAW_FILE = RAW_DIR / "telco_churn_raw.csv"
RAW_METADATA_FILE = RAW_DIR / "ingesta_metadata.json"
PROCESSED_FILE = PROCESSED_DIR / "telco_churn_procesado.parquet"

# --- Base de datos -----------------------------------------------------------
DB_PATH = DATA_DIR / os.getenv("DB_NAME", "churn.db")
DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

# --- Modelo ------------------------------------------------------------------
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))
MODEL_FILE = MODELS_DIR / "modelo_churn.joblib"
METRICS_FILE = REPORTS_DIR / "metricas.json"


def ensure_dirs() -> None:
    """Crea las carpetas de salida si no existen."""
    for folder in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    """Logger con un formato común para todos los módulos."""
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)
