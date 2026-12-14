"""Создание Spark-сессии с настройками для локального узла и DataSphere."""

from __future__ import annotations

import os

from pyspark.sql import SparkSession

from .config import ROOT
from .java import ensure_java


def get_spark(app: str = "orderbook-ml") -> SparkSession:
    """Сессия с AQE, zstd-сжатием parquet и Kryo-сериализацией."""
    ensure_java()
    # В локальном режиме драйвер = исполнитель, поэтому ему нужна память
    # побольше (в DataSphere ресурсы задаёт кластер, переменная игнорируется).
    os.environ.setdefault(
        "PYSPARK_SUBMIT_ARGS",
        f"--driver-memory {os.getenv('DRIVER_MEMORY', '8g')} pyspark-shell",
    )
    spill = ROOT / ".spark-tmp"
    spill.mkdir(exist_ok=True)
    return (
        SparkSession.builder.appName(app)
        .config("spark.local.dir", os.getenv("SPARK_LOCAL_DIR", str(spill)))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.shuffle.partitions", os.getenv("SHUFFLE_PARTITIONS", "48"))
        .config("spark.sql.parquet.compression.codec", "zstd")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .getOrCreate()
    )
