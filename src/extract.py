"""ETL: SQLite (источник) -> Parquet bronze-слой, партиционированный по дате.

DuckDB читает SQLite-файл напрямую (расширение sqlite) и пишет колоночный
parquet со сжатием zstd. Выбранные инструменты выгружаются одним проходом.
Фильтр идёт по первичному ключу books (instrument_uid, ts_ms),
поэтому SQLite читает только страницы нужных инструментов.
"""

from __future__ import annotations

import shutil

import duckdb

from .config import (
    BRONZE_BOOKS, BRONZE_TRADES, DB_PATH, INSTRUMENTS, INSTRUMENTS_PARQUET,
)

BOOKS_SQL = """
COPY (
    SELECT instrument_uid,
           ts_ms,
           to_timestamp(ts_ms / 1000.0)::DATE AS date,
           bid_nano,
           ask_nano,
           mid,
           microprice,
           imbalance,
           spread_ticks,
           bids_json,
           asks_json
    FROM src.books
    WHERE instrument_uid IN ({uids})
) TO '{out}' (FORMAT parquet, PARTITION_BY (date), COMPRESSION zstd,
              FILENAME_PATTERN 'part-{{i}}', OVERWRITE_OR_IGNORE)
"""

TRADES_SQL = """
COPY (
    SELECT instrument_uid,
           ts_ms,
           to_timestamp(ts_ms / 1000.0)::DATE AS date,
           trade_id,
           price_nano,
           qty,
           direction
    FROM src.market_trades
    WHERE instrument_uid IN ({uids})
) TO '{out}' (FORMAT parquet, PARTITION_BY (date), COMPRESSION zstd,
              FILENAME_PATTERN 'part-{{i}}', OVERWRITE_OR_IGNORE)
"""


def extract(instruments: tuple[str, ...] = INSTRUMENTS) -> None:
    """Выгружает стаканы, сделки и справочник инструментов в parquet."""
    for out in (BRONZE_BOOKS, BRONZE_TRADES):
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("INSTALL sqlite; LOAD sqlite;")
    con.execute(f"ATTACH '{DB_PATH}' AS src (TYPE sqlite, READ_ONLY)")

    meta = con.execute(
        """
        SELECT uid, ticker, min_price_increment_nano / 1e9 AS tick, lot
        FROM src.instruments WHERE list_contains(?, ticker)
        ORDER BY ticker
        """,
        [list(instruments)],
    ).fetchdf()
    missing = set(instruments) - set(meta["ticker"])
    if missing:
        raise SystemExit(f"инструменты не найдены в БД: {sorted(missing)}")

    con.register("meta_df", meta)
    con.execute(
        f"COPY (SELECT * FROM meta_df) TO '{INSTRUMENTS_PARQUET.as_posix()}' "
        "(FORMAT parquet, COMPRESSION zstd)"
    )
    uids = ", ".join(f"'{uid}'" for uid in meta["uid"])

    for sql, out in ((BOOKS_SQL, BRONZE_BOOKS), (TRADES_SQL, BRONZE_TRADES)):
        con.execute(sql.format(uids=uids, out=out.as_posix()))
        rows = con.execute(f"SELECT count(*) FROM read_parquet('{out}/**/*.parquet')").fetchone()[0]
        print(f"{out.relative_to(BRONZE_BOOKS.parents[1])}: {rows:,} rows")

    print(f"instruments: {', '.join(meta['ticker'])}")
    con.close()


if __name__ == "__main__":
    extract()
