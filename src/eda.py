"""EDA и итоговые графики по gold-слою и результатам модели."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import functions as F

from .config import FIGURES, GOLD_FEATURES, METRICS_JSON, PLOT_TICKER, PREDICTIONS
from .spark import get_spark

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=130)
    plt.close(fig)
    print(f"figure -> {FIGURES / name}")


def main() -> None:
    spark = get_spark("orderbook-eda")
    spark.sparkContext.setLogLevel("WARN")
    FIGURES.mkdir(parents=True, exist_ok=True)

    gold = spark.read.parquet(str(GOLD_FEATURES))
    last_day = gold.agg(F.max("date")).first()[0]
    day = (
        gold.filter((F.col("date") == last_day) & (F.col("ticker") == PLOT_TICKER))
        .orderBy("ts_ms")
        .select("ts_ms", "mid", "spread_ticks", "imbalance")
        .toPandas()
    )
    day["time"] = pd.to_datetime(day["ts_ms"], unit="ms", utc=True).dt.tz_convert("Europe/Moscow")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    a1.plot(day["time"], day["mid"], lw=0.7, color="#1f77b4")
    a1.set_ylabel("mid, RUB")
    a1.set_title(f"{PLOT_TICKER}: цена и спред, {last_day}")
    a2.plot(day["time"], day["spread_ticks"], lw=0.4, color="#d62728")
    a2.set_ylabel("спред, тиков")
    save(fig, "price_spread.png")

    sample = gold.select("future_ret_bps", "label", "imbalance").sample(0.1, seed=1).toPandas()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.hist(sample["future_ret_bps"].clip(-20, 20), bins=80, color="#2ca02c")
    a1.set_title("Будущая доходность через горизонт, bps")
    a1.set_xlabel("bps (обрезано до ±20)")
    counts = sample["label"].value_counts().sort_index()
    a2.bar(["вниз (0)", "вверх (1)"], counts.values, color=["#d62728", "#1f77b4"])
    a2.set_title(f"Баланс классов: {counts.to_dict()}")
    save(fig, "target.png")

    decile = (
        gold.withColumn("bucket", F.least(F.floor((F.col("imbalance") + 1) * 5), F.lit(9)))
        .groupBy("bucket")
        .agg(F.avg("future_ret_bps").alias("ret_bps"), F.count("*").alias("n"))
        .orderBy("bucket")
        .toPandas()
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(decile["bucket"].astype(int), decile["ret_bps"], color="#9467bd")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("дециль дисбаланса стакана (0 = перевес продавцов, 9 = покупателей)")
    ax.set_ylabel("средняя будущая доходность, bps")
    ax.set_title("Сигнал дисбаланса стакана")
    save(fig, "imbalance_signal.png")

    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    pred = spark.read.parquet(str(PREDICTIONS / metrics["best_model"]))
    per_day = (
        pred.groupBy("date")
        .agg(F.avg((F.col("label") == F.col("prediction")).cast("double")).alias("accuracy"))
        .orderBy("date")
        .toPandas()
    )
    importance = pd.read_csv(METRICS_JSON.parent / f"feature_importance_{metrics['best_model']}.csv")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.5))
    a1.bar(per_day["date"].astype(str), per_day["accuracy"], color="#17becf")
    a1.axhline(0.5, color="black", ls="--", lw=0.8)
    a1.set_title("Accuracy по дням теста")
    a1.tick_params(axis="x", rotation=60)
    a2.barh(importance["feature"][::-1], importance["importance"][::-1], color="#ff7f0e")
    a2.set_title("Топ-20 признаков")
    save(fig, "model_quality.png")

    print(f"rows={gold.count():,}, days={gold.select('date').distinct().count()}, last_day={last_day}")
    spark.stop()


if __name__ == "__main__":
    main()
