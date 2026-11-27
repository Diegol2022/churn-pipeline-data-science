"""Etapa 3 — Persistencia con SQLAlchemy 2.0 (SQLite).

Modelo relacional normalizado en tres tablas 1:1 por cliente, más una tabla de
predicciones y un registro de cargas:

    clientes (PK customer_id) ──┬── contratos   (facturación y target churn)
                                ├── servicios   (servicios contratados)
                                └── predicciones (salida del modelo)
    cargas  (auditoría de cada ejecución del pipeline)

Uso:  python -m src.db      (carga el Parquet procesado en la base)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd
import polars as pl
from sqlalchemy import (
    Boolean, DateTime, Float, ForeignKey, Integer, String, create_engine, delete, insert, select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

from src import config

log = config.get_logger("db")


class Base(DeclarativeBase):
    pass


class Cliente(Base):
    __tablename__ = "clientes"

    customer_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    genero: Mapped[str] = mapped_column(String(10))
    adulto_mayor: Mapped[bool] = mapped_column(Boolean)
    tiene_pareja: Mapped[bool] = mapped_column(Boolean)
    tiene_dependientes: Mapped[bool] = mapped_column(Boolean)

    contrato: Mapped["Contrato"] = relationship(back_populates="cliente", cascade="all, delete-orphan")
    servicio: Mapped["Servicio"] = relationship(back_populates="cliente", cascade="all, delete-orphan")


class Contrato(Base):
    __tablename__ = "contratos"

    customer_id: Mapped[str] = mapped_column(ForeignKey("clientes.customer_id"), primary_key=True)
    antiguedad_meses: Mapped[int] = mapped_column(Integer)
    tramo_antiguedad: Mapped[str] = mapped_column(String(10))
    tipo_contrato: Mapped[str] = mapped_column(String(20))
    factura_digital: Mapped[bool] = mapped_column(Boolean)
    metodo_pago: Mapped[str] = mapped_column(String(40))
    cargo_mensual: Mapped[float] = mapped_column(Float)
    cargo_total: Mapped[float] = mapped_column(Float)
    cargo_promedio_mensual: Mapped[float] = mapped_column(Float)
    churn: Mapped[int] = mapped_column(Integer)

    cliente: Mapped[Cliente] = relationship(back_populates="contrato")


class Servicio(Base):
    __tablename__ = "servicios"

    customer_id: Mapped[str] = mapped_column(ForeignKey("clientes.customer_id"), primary_key=True)
    servicio_telefono: Mapped[bool] = mapped_column(Boolean)
    lineas_multiples: Mapped[bool] = mapped_column(Boolean)
    tipo_internet: Mapped[str] = mapped_column(String(20))
    seguridad_online: Mapped[bool] = mapped_column(Boolean)
    backup_online: Mapped[bool] = mapped_column(Boolean)
    proteccion_dispositivo: Mapped[bool] = mapped_column(Boolean)
    soporte_tecnico: Mapped[bool] = mapped_column(Boolean)
    streaming_tv: Mapped[bool] = mapped_column(Boolean)
    streaming_peliculas: Mapped[bool] = mapped_column(Boolean)
    cantidad_servicios: Mapped[int] = mapped_column(Integer)

    cliente: Mapped[Cliente] = relationship(back_populates="servicio")


class Prediccion(Base):
    __tablename__ = "predicciones"

    customer_id: Mapped[str] = mapped_column(ForeignKey("clientes.customer_id"), primary_key=True)
    probabilidad_churn: Mapped[float] = mapped_column(Float)
    prediccion: Mapped[int] = mapped_column(Integer)
    conjunto: Mapped[str] = mapped_column(String(10))  # train / test
    modelo: Mapped[str] = mapped_column(String(50))
    fecha: Mapped[datetime] = mapped_column(DateTime)


class Carga(Base):
    __tablename__ = "cargas"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    fecha: Mapped[datetime] = mapped_column(DateTime)
    fuente: Mapped[str] = mapped_column(String(30))
    filas: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64))


TABLAS_DATOS = {
    Cliente: [c.name for c in Cliente.__table__.columns],
    Contrato: [c.name for c in Contrato.__table__.columns],
    Servicio: [c.name for c in Servicio.__table__.columns],
}


def get_engine() -> Engine:
    config.ensure_dirs()
    return create_engine(config.DATABASE_URL)


def cargar(df: pl.DataFrame, engine: Engine | None = None) -> int:
    """Reemplaza el contenido de las tablas con el DataFrame procesado (idempotente)."""
    engine = engine or get_engine()
    Base.metadata.create_all(engine)

    registros = df.to_dicts()
    metadata = {}
    if config.RAW_METADATA_FILE.exists():
        metadata = json.loads(config.RAW_METADATA_FILE.read_text(encoding="utf-8"))

    with Session(engine) as session, session.begin():
        # Orden: primero hijos, después padres (por las claves foráneas)
        for modelo in (Prediccion, Contrato, Servicio, Cliente):
            session.execute(delete(modelo))
        for modelo in (Cliente, Contrato, Servicio):
            columnas = TABLAS_DATOS[modelo]
            session.execute(insert(modelo), [{k: r[k] for k in columnas} for r in registros])
        session.add(Carga(
            fecha=datetime.now(timezone.utc),
            fuente=metadata.get("fuente", "desconocida"),
            filas=len(registros),
            sha256=metadata.get("sha256", ""),
        ))

    log.info("Persistidos %s clientes en %s", len(registros), config.DB_PATH.relative_to(config.ROOT_DIR).as_posix())
    return len(registros)


def leer_dataset(engine: Engine | None = None) -> pd.DataFrame:
    """Devuelve el dataset de modelado uniendo las tres tablas (JOIN)."""
    engine = engine or get_engine()
    columnas = (
        [getattr(Cliente, c) for c in TABLAS_DATOS[Cliente]]
        + [getattr(Contrato, c) for c in TABLAS_DATOS[Contrato] if c != "customer_id"]
        + [getattr(Servicio, c) for c in TABLAS_DATOS[Servicio] if c != "customer_id"]
    )
    stmt = (
        select(*columnas)
        .join(Contrato, Contrato.customer_id == Cliente.customer_id)
        .join(Servicio, Servicio.customer_id == Cliente.customer_id)
        .order_by(Cliente.customer_id)
    )
    with Session(engine) as session:
        filas = session.execute(stmt).mappings().all()
    if not filas:
        raise RuntimeError("La base no tiene datos. Ejecutá antes: python -m src.db")
    return pd.DataFrame(filas)


def guardar_predicciones(df: pd.DataFrame, engine: Engine | None = None) -> None:
    """Guarda las predicciones del modelo (reemplaza las anteriores)."""
    engine = engine or get_engine()
    with Session(engine) as session, session.begin():
        session.execute(delete(Prediccion))
        session.execute(insert(Prediccion), df.to_dict(orient="records"))
    log.info("Guardadas %s predicciones en la tabla 'predicciones'", len(df))


def ejecutar() -> int:
    if not config.PROCESSED_FILE.exists():
        raise FileNotFoundError("No existe el Parquet procesado. Ejecutá antes: python -m src.etl")
    return cargar(pl.read_parquet(config.PROCESSED_FILE))


if __name__ == "__main__":
    ejecutar()
