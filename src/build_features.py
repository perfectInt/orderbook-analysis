"""Преобразование bronze -> silver (уровни стакана) -> gold (признаки + метка).

Silver: каждая строка — один уровень стакана (2 стороны x 20 уровней на снапшот).
Gold: одна строка на снапшот, широкие признаки и target.
Все оконные функции считаются внутри (инструмент, дата).
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

from .config import (
    BRONZE_BOOKS, BRONZE_TRADES, DEADBAND_TICKS, GOLD_FEATURES, HORIZON, INSTRUMENTS_PARQUET,
    LEVELS, SILVER_LEVELS, TOP_LEVELS,
)
from .spark import get_spark

BOOK_TYPE = "array<struct<p:long,q:int>>"
DEPTHS = (1, 2, 3, 5, 10, LEVELS)
BPS = 1e4
BY_INSTRUMENT_DAY = ("instrument_uid", "date")


def read_books(spark) -> DataFrame:
    """Bronze-стаканы + справочник (ticker, tick) + разбор JSON в массивы."""
    meta = (
        spark.read.parquet(str(INSTRUMENTS_PARQUET))
        .select(F.col("uid").alias("instrument_uid"), "ticker", "tick")
    )
    return (
        spark.read.parquet(str(BRONZE_BOOKS))
        .join(F.broadcast(meta), "instrument_uid")
        .withColumn("bids", F.from_json("bids_json", BOOK_TYPE))
        .withColumn("asks", F.from_json("asks_json", BOOK_TYPE))
        .drop("bids_json", "asks_json")
    )


def to_levels(books: DataFrame) -> DataFrame:
    """Silver: нормализованная таблица уровней (2 стороны x LEVELS уровней)."""

    def side(column: str, sign: int) -> DataFrame:
        return (
            books.select(
                "instrument_uid", "ticker", "date", "ts_ms", "mid", "spread_ticks",
                F.posexplode(F.col(column)).alias("idx", "lvl"),
            )
            .select(
                "instrument_uid", "ticker", "date", "ts_ms", "mid", "spread_ticks",
                (F.col("idx") + 1).cast("tinyint").alias("level"),
                F.lit(sign).cast("tinyint").alias("side"),  # 1 = bid, -1 = ask
                (F.col("lvl.p") / 1e9).alias("price"),
                F.col("lvl.q").alias("qty"),
            )
            .where(F.col("qty") > 0)
        )

    return side("bids", 1).unionByName(side("asks", -1))


def _qty(book: Column, depth: int) -> Column:
    """Суммарный объём первых `depth` уровней."""
    return F.aggregate(F.slice(book, 1, depth), F.lit(0.0), lambda acc, x: acc + x["q"])


def _vwap(book: Column, depth: int) -> Column:
    """Средневзвешенная по объёму цена первых `depth` уровней."""
    value = F.aggregate(
        F.slice(book, 1, depth), F.lit(0.0), lambda acc, x: acc + x["p"] * x["q"]
    )
    return value / _qty(book, depth) / 1e9


def _book_features(df: DataFrame) -> DataFrame:
    mid = F.col("mid")
    out = df.select(
        "instrument_uid", "ticker", "date", "ts_ms", "mid", "microprice",
        "imbalance", "spread_ticks", "tick",
        (F.col("bid_nano") / 1e9).alias("bid"),
        (F.col("ask_nano") / 1e9).alias("ask"),
        "bids", "asks",
    )
    out = out.withColumn(
        "spread_bps", (F.col("ask") - F.col("bid")) / mid * BPS
    ).withColumn(
        "microprice_gap_bps", (F.col("microprice") - mid) / mid * BPS
    )

    for i in range(TOP_LEVELS):
        out = out.withColumn(f"bid_qty_l{i + 1}", F.col("bids")[i]["q"]).withColumn(
            f"ask_qty_l{i + 1}", F.col("asks")[i]["q"]
        ).withColumn(
            f"bid_off_bps_l{i + 1}", (F.col("bids")[i]["p"] / 1e9 / mid - 1) * BPS
        ).withColumn(
            f"ask_off_bps_l{i + 1}", (F.col("asks")[i]["p"] / 1e9 / mid - 1) * BPS
        )

    for d in DEPTHS:
        bid_qty, ask_qty = _qty(F.col("bids"), d), _qty(F.col("asks"), d)
        out = (
            out.withColumn(f"bid_qty_{d}", bid_qty)
            .withColumn(f"ask_qty_{d}", ask_qty)
            .withColumn(f"imbalance_{d}", (bid_qty - ask_qty) / (bid_qty + ask_qty))
            .withColumn(f"bid_vwap_off_bps_{d}", (_vwap(F.col("bids"), d) / mid - 1) * BPS)
            .withColumn(f"ask_vwap_off_bps_{d}", (_vwap(F.col("asks"), d) / mid - 1) * BPS)
        )
    return out.drop("bids", "asks")


def _trade_flow(trades: DataFrame) -> DataFrame:
    """Поток тейкерских сделок по секундам и его сумма за последние 5 секунд."""
    per_sec = (
        trades.withColumn("sec", (F.col("ts_ms") / 1000).cast("long"))
        .groupBy("instrument_uid", "date", "sec")
        .agg(
            F.sum(F.when(F.col("direction") > 0, F.col("qty")).otherwise(0)).alias("buy_vol"),
            F.sum(F.when(F.col("direction") < 0, F.col("qty")).otherwise(0)).alias("sell_vol"),
        )
    )
    win = Window.partitionBy(*BY_INSTRUMENT_DAY).orderBy("sec").rangeBetween(-5, 0)
    return per_sec.select(
        "instrument_uid", "date", "sec",
        F.sum("buy_vol").over(win).alias("buy_vol_5s"),
        F.sum("sell_vol").over(win).alias("sell_vol_5s"),
    )


def _time_features(df: DataFrame) -> DataFrame:
    """Сезонность внутри торгового дня (МСК = UTC+3)."""
    sec = ((F.col("ts_ms") + 3 * 3_600_000) % 86_400_000) / 1000
    return df.withColumn("tod_sin", F.sin(2 * F.pi() * sec / 86_400)).withColumn(
        "tod_cos", F.cos(2 * F.pi() * sec / 86_400)
    )


def _add_labels(df: DataFrame) -> DataFrame:
    """Направление движения цены через HORIZON снапшотов (в тиках)."""
    win = Window.partitionBy(*BY_INSTRUMENT_DAY).orderBy("ts_ms")
    future = F.lead("mid", HORIZON).over(win)
    move_ticks = (future - F.col("mid")) / F.col("tick")
    return (
        df.withColumn("future_move_ticks", move_ticks)
        .withColumn("future_ret_bps", (future / F.col("mid") - 1) * BPS)
        .withColumn(
            "label",
            F.when(move_ticks >= DEADBAND_TICKS, 1.0)
            .when(move_ticks <= -DEADBAND_TICKS, 0.0),
        )
    )


def build_gold(books: DataFrame, trades: DataFrame) -> DataFrame:
    """Gold: широкие признаки на снапшот + метка направления."""
    flow = _trade_flow(trades)
    df = (
        _book_features(books)
        .withColumn("sec", (F.col("ts_ms") / 1000).cast("long"))
        .join(flow, ["instrument_uid", "date", "sec"], "left")
        .fillna(0.0, subset=["buy_vol_5s", "sell_vol_5s"])
        .withColumn(
            "flow_imbalance_5s",
            (F.col("buy_vol_5s") - F.col("sell_vol_5s"))
            / (F.col("buy_vol_5s") + F.col("sell_vol_5s") + 1),
        )
    )

    win = Window.partitionBy(*BY_INSTRUMENT_DAY).orderBy("ts_ms")
    ret_1 = F.col("mid") / F.lag("mid", 1).over(win) - 1
    return (
        df.withColumn("ret_1", ret_1)
        .withColumn("ret_10", F.col("mid") / F.lag("mid", 10).over(win) - 1)
        .withColumn("ret_100", F.col("mid") / F.lag("mid", 100).over(win) - 1)
        .withColumn("vol_20", F.stddev_pop("ret_1").over(win.rowsBetween(-20, 0)))
        .withColumn("vol_100", F.stddev_pop("ret_1").over(win.rowsBetween(-100, 0)))
        .transform(_time_features)
        .transform(_add_labels)
        .drop("sec")
        .dropna()
    )


def build_features() -> None:
    spark = get_spark("orderbook-features")
    spark.sparkContext.setLogLevel("WARN")

    books = read_books(spark).cache()
    trades = spark.read.parquet(str(BRONZE_TRADES))
    print(f"books: {books.count():,} snapshots; instruments: {books.select('ticker').distinct().count()}")

    to_levels(books).repartition("date").write.mode("overwrite").partitionBy("date").parquet(
        str(SILVER_LEVELS), compression="zstd"
    )
    print(f"silver levels -> {SILVER_LEVELS}")

    df = build_gold(books, trades)
    df.repartition("date").write.mode("overwrite").partitionBy("date").parquet(
        str(GOLD_FEATURES), compression="zstd"
    )
    rows = spark.read.parquet(str(GOLD_FEATURES)).count()
    print(f"gold features -> {GOLD_FEATURES}; rows: {rows:,}; cols: {len(df.columns)}")
    books.unpersist()
    spark.stop()


if __name__ == "__main__":
    build_features()
