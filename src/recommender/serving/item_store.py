"""SQLite item feature store used to enrich recommendations with lightweight metadata.

SQLite is the default per the spec (Redis only if measured performance justifies it — see
DECISIONS.md). The store holds per-item popularity, event counts and first/last-seen timestamps,
built from the training split.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from recommender.data.schemas import EVENT_WEIGHTS


class ItemStore:
    def __init__(self, path: str):
        self.path = path

    @classmethod
    def build(cls, train_df: pd.DataFrame, path: str) -> ItemStore:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if Path(path).exists():
            Path(path).unlink()
        w = train_df["type"].map(EVENT_WEIGHTS).astype(float)
        agg = (
            train_df.assign(w=w)
            .groupby("aid")
            .agg(
                n_events=("aid", "size"),
                popularity=("w", "sum"),
                first_ts=("ts", "min"),
                last_ts=("ts", "max"),
            )
            .reset_index()
        )
        con = sqlite3.connect(path)
        try:
            con.execute(
                "CREATE TABLE items (aid INTEGER PRIMARY KEY, n_events INTEGER, "
                "popularity REAL, first_ts INTEGER, last_ts INTEGER)"
            )
            con.executemany(
                "INSERT INTO items VALUES (?,?,?,?,?)",
                [
                    (
                        int(r.aid),
                        int(r.n_events),
                        float(r.popularity),
                        int(r.first_ts),
                        int(r.last_ts),
                    )
                    for r in agg.itertuples()
                ],
            )
            con.commit()
        finally:
            con.close()
        return cls(path)

    def get(self, aid: int) -> dict | None:
        con = sqlite3.connect(self.path)
        try:
            cur = con.execute(
                "SELECT aid, n_events, popularity, first_ts, last_ts FROM items WHERE aid=?",
                (int(aid),),
            )
            row = cur.fetchone()
        finally:
            con.close()
        if row is None:
            return None
        return {
            "aid": row[0],
            "n_events": row[1],
            "popularity": row[2],
            "first_ts": row[3],
            "last_ts": row[4],
        }

    def get_many(self, aids: list[int]) -> dict[int, dict]:
        if not aids:
            return {}
        con = sqlite3.connect(self.path)
        try:
            placeholders = ",".join("?" * len(aids))
            q = (
                "SELECT aid, n_events, popularity, first_ts, last_ts "
                f"FROM items WHERE aid IN ({placeholders})"
            )
            rows = con.execute(q, [int(a) for a in aids]).fetchall()
        finally:
            con.close()
        return {
            r[0]: {
                "aid": r[0],
                "n_events": r[1],
                "popularity": r[2],
                "first_ts": r[3],
                "last_ts": r[4],
            }
            for r in rows
        }
