"""Единая конфигурация проекта: пути, параметры пайплайна и модели."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- Источник данных -------------------------------------------------------
DB_PATH = Path(os.getenv("SCALPER_DB", r"D:\trading\scalping-project\data\scalper.db"))

# Ликвидные фьючерсы MOEX: CNY, USD/RUB, индекс, серебро, золото, Газпром.
INSTRUMENTS = tuple(
    t.strip()
    for t in os.getenv("INSTRUMENTS", "CRZ6,SiZ6,MMZ6,SVZ6,GDZ6,GZZ6").split(",")
    if t.strip()
)
PLOT_TICKER = os.getenv("PLOT_TICKER", "SiZ6")

# --- Слои озера данных -----------------------------------------------------
DATA = ROOT / "data" / "parquet"
BRONZE_BOOKS = DATA / "bronze" / "books"
BRONZE_TRADES = DATA / "bronze" / "trades"
INSTRUMENTS_PARQUET = DATA / "bronze" / "instruments.parquet"
SILVER_LEVELS = DATA / "silver" / "levels"
GOLD_FEATURES = DATA / "gold" / "features"

# --- Артефакты -------------------------------------------------------------
ARTIFACTS = ROOT / "artifacts"
MODEL_DIR = ARTIFACTS / "models"
PREDICTIONS = ARTIFACTS / "predictions"
FIGURES = ARTIFACTS / "figures"
METRICS_JSON = ARTIFACTS / "metrics.json"

# --- Параметры обработки и обучения ---------------------------------------
LEVELS = 20          # глубина стакана в источнике
TOP_LEVELS = 5       # сколько уровней идёт в модель как отдельные признаки
HORIZON = 100        # горизонт предсказания, в снапшотах
DEADBAND_TICKS = 1.0 # мёртвая зона метки: движение меньше одного тика не размечаем
TEST_FRACTION = 0.2  # последние по времени дни уходят в тест
TRAIN_SAMPLE = float(os.getenv("TRAIN_SAMPLE", "1.0"))  # доля train для обучения
SEED = 42
