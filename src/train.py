"""Обучение моделей направления движения цены на gold-слое.

Сравниваются две модели Spark ML: логистическая регрессия (baseline)
и градиентный бустинг. Инструмент кодируется one-hot, сплит по времени:
последние дни — тест.
"""

from __future__ import annotations

import json
import os
import time

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, functions as F

from .config import (
    GOLD_FEATURES, INSTRUMENTS, METRICS_JSON, MODEL_DIR, PREDICTIONS, SEED, TEST_FRACTION,
    TRAIN_SAMPLE,
)
from .spark import get_spark

# Служебные поля, которые не являются числовыми признаками модели.
META = {
    "instrument_uid", "ticker", "date", "ts_ms", "mid", "microprice", "bid", "ask",
    "tick", "label", "future_ret_bps", "future_move_ticks",
}


def load_data(spark) -> DataFrame:
    df = spark.read.parquet(str(GOLD_FEATURES)).cache()
    print(f"gold: {df.count():,} rows")
    return df


def time_split(df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Хронологический сплит по датам: прошлое — train, последние дни — test."""
    days = [r.date for r in df.select("date").distinct().orderBy("date").collect()]
    cut = days[int(len(days) * (1 - TEST_FRACTION))]
    print(f"{len(days)} days; test from {cut} ({len(days) - days.index(cut)} days)")
    return df.filter(F.col("date") < cut), df.filter(F.col("date") >= cut)


def evaluate(pred: DataFrame, name: str) -> dict:
    """AUC/AUPR, accuracy, precision/recall и матрица ошибок."""
    auc = BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(pred)
    aupr = BinaryClassificationEvaluator(metricName="areaUnderPR").evaluate(pred)
    cm = {
        f"label_{int(l)}_pred_{int(p)}": n
        for l, p, n in pred.groupBy("label", "prediction").count().collect()
    }
    tp, fp = cm.get("label_1_pred_1", 0), cm.get("label_0_pred_1", 0)
    fn, tn = cm.get("label_1_pred_0", 0), cm.get("label_0_pred_0", 0)
    return {
        "model": name,
        "auc": round(auc, 4),
        "aupr": round(aupr, 4),
        "accuracy": round((tp + tn) / max(tp + tn + fp + fn, 1), 4),
        "precision": round(tp / max(tp + fp, 1), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def build_pipeline(name: str, features: list[str]) -> Pipeline:
    indexer = StringIndexer(inputCol="instrument_uid", outputCol="instrument_idx")
    encoder = OneHotEncoder(inputCols=["instrument_idx"], outputCols=["instrument_vec"])
    assembler = VectorAssembler(
        inputCols=features + ["instrument_vec"], outputCol="raw_features", handleInvalid="skip"
    )
    if name == "logreg":
        scaler = StandardScaler(inputCol="raw_features", outputCol="features")
        clf = LogisticRegression(maxIter=100, regParam=1e-3)
        return Pipeline(stages=[indexer, encoder, assembler, scaler, clf])
    clf = GBTClassifier(
        featuresCol="raw_features", maxIter=80, maxDepth=5,
        stepSize=0.1, subsamplingRate=0.8, seed=SEED,
    )
    return Pipeline(stages=[indexer, encoder, assembler, clf])


def save_importance(model: PipelineModel, features: list[str], name: str) -> None:
    """Топ-20 признаков по важности (дерево) или |коэффициенту| (регрессия)."""
    last = model.stages[-1]
    values = (
        last.featureImportances.toArray()
        if hasattr(last, "featureImportances")
        else [abs(c) for c in last.coefficients]
    )
    # one-hot вектор инструментов идёт в конце и в отчёт по признакам не входит
    top = sorted(zip(features, values[: len(features)]), key=lambda kv: kv[1], reverse=True)[:20]
    (METRICS_JSON.parent / f"feature_importance_{name}.csv").write_text(
        "feature,importance\n" + "\n".join(f"{f},{v:.6f}" for f, v in top) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    spark = get_spark("orderbook-train")
    spark.sparkContext.setLogLevel("WARN")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)

    df = load_data(spark)
    train, test = time_split(df)
    sample = float(os.getenv("TRAIN_SAMPLE", TRAIN_SAMPLE))
    if sample < 1.0:
        train = train.sample(sample, seed=SEED)
    features = [c for c in df.columns if c not in META]
    print(f"features: {len(features)}; train: {train.count():,}; test: {test.count():,}")

    results, models = [], {}
    for name in ("logreg", "gbt"):
        t0 = time.perf_counter()
        model = build_pipeline(name, features).fit(train)
        seconds = time.perf_counter() - t0
        pred = model.transform(test).cache()
        metrics = evaluate(pred, name) | {"train_seconds": round(seconds, 1)}
        results.append(metrics)
        models[name] = model
        print(f"{name}: {metrics}")
        pred.select(
            "date", "ticker", "ts_ms", "mid", "label", "prediction",
            vector_to_array("probability")[1].alias("p_up"),
        ).write.mode("overwrite").parquet(str(PREDICTIONS / name))
        pred.unpersist()

    best = max(results, key=lambda m: m["auc"])
    models[best["model"]].write().overwrite().save(str(MODEL_DIR / best["model"]))
    save_importance(models[best["model"]], features, best["model"])

    report = {
        "instruments": list(INSTRUMENTS),
        "features": len(features),
        "train_sample": sample,
        "train_rows": train.count(),
        "test_rows": test.count(),
        "test_days": [r.date.isoformat() for r in test.select("date").distinct().collect()],
        "best_model": best["model"],
        "results": results,
    }
    METRICS_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"best: {best['model']} (AUC {best['auc']}); metrics -> {METRICS_JSON}")
    spark.stop()


if __name__ == "__main__":
    main()
