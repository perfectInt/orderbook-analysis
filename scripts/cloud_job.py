"""Точка входа задания DataSphere: обучение на gold-датасете из S3-коннектора.

Запускается через CLI (из корня репозитория):

    datasphere project job execute -p <project_id> -c scripts/datasphere.yaml

DataSphere монтирует бакет (s3-mounts), скрипт копирует gold/features на
локальный диск, обучает модель локальным Spark'ом и складывает артефакты
обратно в бакет. Ключи и токены не нужны — доступ даёт S3-коннектор.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "parquet" / "gold" / "features"
ARTIFACTS = ROOT / "artifacts"

sys.path.insert(0, str(ROOT))
from src import eda, train  # noqa: E402  (envzy по этим импортам загрузит пакет src)
from src.java import ensure_java  # noqa: E402


def copy_tree(src: Path, dst: Path) -> None:
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="gold/features: локальный путь или S3-моунт")
    parser.add_argument("--out", help="куда вернуть artifacts: локальный путь или S3-моунт")
    parser.add_argument("--sample", type=float, default=1.0, help="доля train для обучения")
    parser.add_argument("--eda", action="store_true", help="построить графики")
    args = parser.parse_args()

    os.environ.setdefault("DRIVER_MEMORY", "12g")
    os.environ["TRAIN_SAMPLE"] = str(args.sample)
    ensure_java()

    data = Path(args.data)
    if data.resolve() != GOLD.resolve():
        print(f"copy {data} -> {GOLD}")
        copy_tree(data, GOLD)
    parquet = sum(1 for _ in GOLD.rglob("*.parquet"))
    if parquet == 0:
        raise SystemExit(f"нет parquet-файлов в {GOLD}")
    print(f"gold: {parquet} parquet files")

    shutil.rmtree(ARTIFACTS, ignore_errors=True)
    train.main()
    if args.eda:
        eda.main()

    if args.out:
        dst = Path(args.out)
        # полностью заменяем каталог артефактов, чтобы не смешивать файлы
        # прошлых запусков (иначе в models/ остаются два metadata/part-*)
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(ARTIFACTS, dst)
        print(f"artifacts -> {dst}")


if __name__ == "__main__":
    main()
