"""Orquestador: ejecuta el pipeline completo de punta a punta.

    Ingesta (API) -> ETL (Polars + DuckDB) -> Base de datos (SQLAlchemy) -> ML (Scikit-Learn)

Uso:
    python main.py              # corre todas las etapas
    python main.py --desde etl  # retoma desde una etapa (ingesta, etl, db, train)
"""

from __future__ import annotations

import argparse
import sys
import time

from src import config, db, etl, ingesta, train

log = config.get_logger("main")

ETAPAS = {
    "ingesta": ingesta.ejecutar,
    "etl": etl.ejecutar,
    "db": db.ejecutar,
    "train": train.ejecutar,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Pipeline de predicción de churn")
    parser.add_argument("--desde", choices=list(ETAPAS), default="ingesta",
                        help="etapa desde la cual arrancar (por defecto: ingesta)")
    args = parser.parse_args()

    nombres = list(ETAPAS)
    inicio_total = time.perf_counter()
    for nombre in nombres[nombres.index(args.desde):]:
        log.info("=== Etapa: %s ===", nombre.upper())
        inicio = time.perf_counter()
        try:
            ETAPAS[nombre]()
        except Exception:
            log.exception("Falló la etapa '%s'. El pipeline se detuvo.", nombre)
            return 1
        log.info("Etapa '%s' completada en %.1f s", nombre, time.perf_counter() - inicio)

    log.info("Pipeline completo en %.1f s", time.perf_counter() - inicio_total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
