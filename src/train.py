"""Etapa 4 — Entrenamiento del modelo con Pipelines de Scikit-Learn.

* Lee el dataset **directamente de la base SQLite** (JOIN vía SQLAlchemy).
* Pipeline = ColumnTransformer (escalado + One-Hot) + clasificador.
* ``GridSearchCV`` con validación cruzada estratificada (5 folds) compara
  Regresión Logística y Random Forest con distintos hiperparámetros.
* Evalúa en un set de prueba que el GridSearch nunca vio y compara train vs test
  para detectar overfitting.
* Exporta: modelo (``models/``), métricas y gráficos (``reports/``) y las
  predicciones de churn de cada cliente a la tabla ``predicciones``.

Uso:  python -m src.train
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")  # backend sin ventana: guarda los gráficos a archivo
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config, db

log = config.get_logger("train")

TARGET = "churn"
ID = "customer_id"
COLS_NUMERICAS = [
    "antiguedad_meses", "cargo_mensual", "cargo_total",
    "cargo_promedio_mensual", "cantidad_servicios",
]
COLS_CATEGORICAS = ["genero", "tipo_internet", "tipo_contrato", "metodo_pago", "tramo_antiguedad"]
COLS_BOOLEANAS = [
    "adulto_mayor", "tiene_pareja", "tiene_dependientes", "servicio_telefono",
    "lineas_multiples", "seguridad_online", "backup_online", "proteccion_dispositivo",
    "soporte_tecnico", "streaming_tv", "streaming_peliculas", "factura_digital",
]
SCORING = {"roc_auc": "roc_auc", "f1": "f1", "recall": "recall", "precision": "precision"}
METRICA_REFIT = "f1"  # equilibrio entre detectar churners (recall) y no generar falsas alarmas
UMBRAL_OVERFITTING = 0.05


def construir_pipeline() -> Pipeline:
    preprocesador = ColumnTransformer([
        ("num", StandardScaler(), COLS_NUMERICAS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), COLS_CATEGORICAS),
        ("bool", "passthrough", COLS_BOOLEANAS),
    ])
    return Pipeline([
        ("preprocesamiento", preprocesador),
        ("clasificador", LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE)),
    ])


def grilla_regularizacion(valores_c: list[float]) -> dict:
    """Grilla de regularización de la Regresión Logística.

    Scikit-Learn 1.10 reemplazó ``C`` por ``alpha = 1 / C`` (mismo modelo). Se usa el
    parámetro que tenga la versión instalada, así el código funciona en ambas.
    """
    if "alpha" in LogisticRegression().get_params():
        return {"clasificador__alpha": [1 / c for c in valores_c]}
    return {"clasificador__C": valores_c}


def grilla_hiperparametros() -> list[dict]:
    return [
        {
            "clasificador": [LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE)],
            **grilla_regularizacion([0.01, 0.1, 1.0, 10.0]),
            "clasificador__class_weight": [None, "balanced"],
        },
        {
            "clasificador": [RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=-1)],
            "clasificador__n_estimators": [300],
            "clasificador__max_depth": [6, 8, 10],
            "clasificador__min_samples_leaf": [10, 20],
            "clasificador__class_weight": [None, "balanced"],
        },
    ]


def elegir_mejor_sin_overfitting(cv_results: dict) -> int:
    """Criterio de ``refit`` para GridSearchCV.

    Elige la combinación con mejor F1 de validación cruzada entre las que tienen una
    brecha train-validación <= ``UMBRAL_OVERFITTING``. Así se descartan modelos que
    memorizan el set de entrenamiento aunque tengan un F1 de CV apenas mayor.
    """
    val = np.asarray(cv_results[f"mean_test_{METRICA_REFIT}"])
    brecha = np.asarray(cv_results[f"mean_train_{METRICA_REFIT}"]) - val
    candidatos = np.where(brecha <= UMBRAL_OVERFITTING, val, -np.inf)
    if np.isinf(candidatos).all():  # ningún modelo cumple: se queda con el de menor brecha
        return int(np.argmin(brecha))
    return int(np.argmax(candidatos))


def calcular_metricas(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
    }


def guardar_graficos(modelo: Pipeline, X_test, y_test) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_estimator(
        modelo, X_test, y_test, display_labels=["No churn", "Churn"], cmap="Blues",
        colorbar=False, ax=axes[0],
    )
    axes[0].set_title("Matriz de confusión (test)")
    RocCurveDisplay.from_estimator(modelo, X_test, y_test, ax=axes[1])
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="grey")
    axes[1].set_title("Curva ROC (test)")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "evaluacion_modelo.png", dpi=120)
    plt.close(fig)


def ejecutar() -> dict:
    config.ensure_dirs()
    df = db.leer_dataset()
    log.info("Dataset leído desde la base: %s filas, churn = %.1f%%", len(df), df[TARGET].mean() * 100)

    X = df[COLS_NUMERICAS + COLS_CATEGORICAS + COLS_BOOLEANAS].copy()
    X[COLS_BOOLEANAS] = X[COLS_BOOLEANAS].astype(int)
    y = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, df[ID], test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE,
    )

    busqueda = GridSearchCV(
        construir_pipeline(),
        grilla_hiperparametros(),
        scoring=SCORING,
        refit=elegir_mejor_sin_overfitting,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE),
        n_jobs=-1,
        return_train_score=True,
    )
    log.info("Ejecutando GridSearchCV (%s combinaciones x 5 folds)...",
             sum(np.prod([len(v) for v in g.values()]) for g in grilla_hiperparametros()))
    busqueda.fit(X_train, y_train)
    modelo = busqueda.best_estimator_

    mejor = busqueda.best_index_
    cv = busqueda.cv_results_
    mejores_params = {
        k.replace("clasificador__", ""): (type(v).__name__ if k == "clasificador" else v)
        for k, v in busqueda.best_params_.items()
    }
    log.info("Mejor modelo: %s | F1 CV = %.4f", mejores_params, cv[f"mean_test_{METRICA_REFIT}"][mejor])

    proba_train = modelo.predict_proba(X_train)[:, 1]
    proba_test = modelo.predict_proba(X_test)[:, 1]
    metricas_train = calcular_metricas(y_train, modelo.predict(X_train), proba_train)
    metricas_test = calcular_metricas(y_test, modelo.predict(X_test), proba_test)
    brecha_f1 = round(metricas_train["f1"] - metricas_test["f1"], 4)
    tn, fp, fn, tp = confusion_matrix(y_test, modelo.predict(X_test)).ravel()

    resultado = {
        "fecha_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filas": {"total": len(df), "train": len(X_train), "test": len(X_test)},
        "mejor_modelo": mejores_params,
        "metrica_optimizada": METRICA_REFIT,
        "criterio_seleccion": f"mejor F1 de CV con brecha train-validación <= {UMBRAL_OVERFITTING}",
        "cv_5_folds": {
            m: {"media": round(cv[f"mean_test_{m}"][mejor], 4), "desvio": round(cv[f"std_test_{m}"][mejor], 4)}
            for m in SCORING
        },
        "train": metricas_train,
        "test": metricas_test,
        "matriz_confusion_test": {"VN": int(tn), "FP": int(fp), "FN": int(fn), "VP": int(tp)},
        "overfitting": {
            "brecha_f1_train_test": brecha_f1,
            "umbral": UMBRAL_OVERFITTING,
            "hay_overfitting": bool(brecha_f1 > UMBRAL_OVERFITTING),
        },
    }

    # --- Exportar resultados --------------------------------------------------
    config.METRICS_FILE.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    (config.REPORTS_DIR / "classification_report.txt").write_text(
        classification_report(y_test, modelo.predict(X_test), target_names=["No churn", "Churn"], digits=4),
        encoding="utf-8",
    )
    tabla_cv = pd.DataFrame(cv)[["params", "mean_test_f1", "std_test_f1", "mean_train_f1", "mean_test_roc_auc"]]
    tabla_cv["brecha_f1"] = tabla_cv["mean_train_f1"] - tabla_cv["mean_test_f1"]
    tabla_cv["seleccionado"] = tabla_cv.index == mejor
    (tabla_cv.sort_values("mean_test_f1", ascending=False).round(4)
       .to_csv(config.REPORTS_DIR / "grid_search_resultados.csv", index=False))
    guardar_graficos(modelo, X_test, y_test)
    joblib.dump(modelo, config.MODEL_FILE)

    ahora = datetime.now(timezone.utc)
    nombre_modelo = mejores_params["clasificador"]
    predicciones = pd.concat([
        pd.DataFrame({"customer_id": id_train, "probabilidad_churn": proba_train, "conjunto": "train"}),
        pd.DataFrame({"customer_id": id_test, "probabilidad_churn": proba_test, "conjunto": "test"}),
    ])
    predicciones["probabilidad_churn"] = predicciones["probabilidad_churn"].round(4)
    predicciones["prediccion"] = (predicciones["probabilidad_churn"] >= 0.5).astype(int)
    predicciones["modelo"] = nombre_modelo
    predicciones["fecha"] = ahora
    db.guardar_predicciones(predicciones)

    log.info("Métricas test: %s", metricas_test)
    log.info("Brecha F1 train-test: %.4f -> %s", brecha_f1,
             "posible overfitting" if resultado["overfitting"]["hay_overfitting"] else "sin overfitting evidente")
    log.info("Modelo guardado en %s", config.MODEL_FILE.relative_to(config.ROOT_DIR).as_posix())
    return resultado


if __name__ == "__main__":
    ejecutar()
