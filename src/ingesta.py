"""Etapa 1 — Ingesta de datos desde API.

Descarga el dataset *Telco Customer Churn*:

1. **API de Kaggle** (fuente principal). Usa las credenciales ``KAGGLE_USERNAME`` y
   ``KAGGLE_KEY`` definidas en ``config/.env``; nunca se escriben en el código.
2. **Repositorio público de IBM en GitHub** (respaldo). Se usa si no hay
   credenciales o si la API de Kaggle falla, para que el pipeline sea reproducible.

Salida: ``data/raw/telco_churn_raw.csv`` + ``data/raw/ingesta_metadata.json``.

Uso:  python -m src.ingesta
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone

import requests

from src import config

log = config.get_logger("ingesta")

COLUMNAS_ESPERADAS = {
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
}
MIN_FILAS = 1000


class IngestaError(RuntimeError):
    """Error controlado durante la ingesta."""


def descargar_desde_kaggle() -> bytes:
    """Descarga el dataset vía API REST de Kaggle y devuelve el CSV en bytes."""
    if not (config.KAGGLE_USERNAME and config.KAGGLE_KEY):
        raise IngestaError("Credenciales de Kaggle no configuradas en config/.env")

    url = config.KAGGLE_API_URL.format(dataset=config.KAGGLE_DATASET)
    log.info("Consultando API de Kaggle: %s", config.KAGGLE_DATASET)
    resp = requests.get(
        url,
        auth=(config.KAGGLE_USERNAME, config.KAGGLE_KEY),
        timeout=config.REQUEST_TIMEOUT,
    )
    if resp.status_code == 401:
        raise IngestaError("Kaggle rechazó las credenciales (HTTP 401)")
    resp.raise_for_status()

    # Kaggle devuelve un .zip con el CSV adentro
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csvs:
            raise IngestaError("El .zip de Kaggle no contiene ningún CSV")
        return zf.read(csvs[0])


def descargar_desde_respaldo() -> bytes:
    """Descarga el CSV desde la fuente pública de respaldo."""
    log.info("Descargando desde la fuente pública de respaldo (IBM GitHub)")
    resp = requests.get(config.FALLBACK_URL, timeout=config.REQUEST_TIMEOUT)
    resp.raise_for_status()
    return resp.content


def validar_csv(contenido: bytes) -> int:
    """Chequea que el CSV tenga las columnas esperadas y un mínimo de filas."""
    texto = contenido.decode("utf-8-sig")
    lineas = texto.strip().splitlines()
    if not lineas:
        raise IngestaError("El archivo descargado está vacío")

    encabezado = set(lineas[0].split(","))
    faltantes = COLUMNAS_ESPERADAS - encabezado
    if faltantes:
        raise IngestaError(f"Faltan columnas en el CSV: {sorted(faltantes)}")

    filas = len(lineas) - 1
    if filas < MIN_FILAS:
        raise IngestaError(f"El CSV tiene muy pocas filas ({filas})")
    return filas


def ejecutar() -> dict:
    """Corre la ingesta completa y devuelve la metadata generada."""
    config.ensure_dirs()

    fuentes = [("kaggle_api", descargar_desde_kaggle), ("ibm_github", descargar_desde_respaldo)]
    contenido, fuente, errores = None, None, []
    for nombre, funcion in fuentes:
        try:
            contenido = funcion()
            fuente = nombre
            break
        except (IngestaError, requests.RequestException, zipfile.BadZipFile) as exc:
            log.warning("Fuente '%s' no disponible: %s", nombre, exc)
            errores.append(f"{nombre}: {exc}")

    if contenido is None:
        raise IngestaError("No se pudo descargar el dataset de ninguna fuente:\n" + "\n".join(errores))

    filas = validar_csv(contenido)
    config.RAW_FILE.write_bytes(contenido)

    metadata = {
        "fuente": fuente,
        "dataset": config.KAGGLE_DATASET,
        "fecha_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filas": filas,
        "bytes": len(contenido),
        "sha256": hashlib.sha256(contenido).hexdigest(),
        "archivo": config.RAW_FILE.relative_to(config.ROOT_DIR).as_posix(),
    }
    config.RAW_METADATA_FILE.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("Ingesta OK: %s filas desde '%s' -> %s", filas, fuente, metadata["archivo"])
    return metadata


if __name__ == "__main__":
    ejecutar()
