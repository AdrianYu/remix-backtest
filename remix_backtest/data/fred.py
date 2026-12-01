"""FRED (Federal Reserve Bank of St. Louis) as a macro source.

The public CSV endpoint needs no key: https://fred.stlouisfed.org/graph/fredgraph.csv?id=<series>. It carries
observation dates and values but no release dates, so every point is visible from its reference date plus the
catalog's publication lag. Cached under <cache_dir>/<id>.json with the provider's freshness rule.
"""
from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API = "https://api.stlouisfed.org/fred/series/observations"
REFRESH_AFTER_S = 6 * 3600
API_PAGE = 100_000


class FredError(RuntimeError):
    pass


def apply_transform(df: pd.DataFrame, transform: str | None) -> pd.DataFrame:
    """`yoy_pct`: percent change against the value 12 observations earlier (monthly series -> year-over-year rate).
    `mom_pct`: against the previous observation. None: the raw level."""
    if not transform or transform == "none":
        return df
    out = df.sort_values("reference_date").reset_index(drop=True).copy()
    periods = {"yoy_pct": 12, "mom_pct": 1}[transform]
    out["value"] = out["value"].pct_change(periods=periods) * 100.0  # release_date stays that of the later print
    return out.dropna(subset=["value"]).reset_index(drop=True)


def _date_by_period_end(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly and quarterly readings without a release date (the public CSV, used when the vintage API has no answer)
    are stamped with the first day of the period they describe. The publication lag has to count from the period's last
    day: October's reading, stamped Oct 1, is not known in mid-October. Moves those stamps to the period end."""
    out = df.sort_values("reference_date").reset_index(drop=True)
    missing = out["release_date"].isna()
    step = out["reference_date"].diff().median()
    if not missing.any() or pd.isna(step) or step <= pd.Timedelta(days=8):  # daily and weekly series are dated as they are
        return out
    end = out["reference_date"].shift(-1).fillna(out["reference_date"] + step) - pd.Timedelta(days=1)
    out.loc[missing, "reference_date"] = end[missing]
    return out


class FredClient:
    """With an API key, observations come from the vintage-aware API: each reading is the value as first published
    (the print the market saw) with its real release date. Without a key, the public CSV: latest revisions, no
    release dates, so the catalog lag applies."""

    def __init__(self, cache_dir: Path, transport: httpx.BaseTransport | None = None, api_key: str | None = None, user_agent: str = "remix-backtest") -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_key = api_key if api_key is not None else os.environ.get("FRED_API_KEY")
        self._client = httpx.Client(timeout=60, transport=transport, follow_redirects=True, headers={"User-Agent": user_agent})

    def _fetch_csv(self, series_id: str) -> list[list[Any]]:
        r = self._client.get(FRED_CSV, params={"id": series_id})
        if r.status_code != 200 or not r.text.startswith("observation_date"):
            raise FredError(f"FRED {series_id} -> HTTP {r.status_code}: {r.text[:80]!r}")
        df = pd.read_csv(io.StringIO(r.text), na_values=["."])
        df.columns = ["date", "value"]
        df = df.dropna(subset=["value"])
        return [[str(d), float(v), None] for d, v in zip(df["date"], df["value"])]

    def _fetch_vintages(self, series_id: str) -> list[list[Any]]:
        """First print of every observation with its release date (ALFRED vintages)."""
        first: dict[str, tuple[str, float]] = {}
        offset = 0
        while True:
            r = self._client.get(FRED_API, params={"series_id": series_id, "api_key": self.api_key, "file_type": "json",
                                                   "realtime_start": "1776-07-04", "realtime_end": "9999-12-31", "limit": API_PAGE, "offset": offset})
            if r.status_code != 200:
                raise FredError(f"FRED API {series_id} -> HTTP {r.status_code}: {r.text[:100]!r}")
            j = r.json()
            obs = j.get("observations") or []
            for o in obs:
                if o.get("value") in (None, "", "."):
                    continue
                d, rs = o["date"], o["realtime_start"]
                if d not in first or rs < first[d][0]:
                    first[d] = (rs, float(o["value"]))
            offset += len(obs)
            if len(obs) < API_PAGE or offset >= int(j.get("count") or 0):
                break
        if not first:
            raise FredError(f"FRED API {series_id}: no vintage observations")
        return [[d, v, rs] for d, (rs, v) in sorted(first.items())]

    def _fetch(self, series_id: str, vintages: bool = True) -> list[list[Any]]:
        if self.api_key and vintages:
            try:
                return self._fetch_vintages(series_id)
            except FredError:
                pass  # a series without vintages falls back to the public CSV (no release dates)
        return self._fetch_csv(series_id)

    def series(self, series_id: str, start: str, end: str, transform: str | None = None, vintages: bool = True) -> pd.DataFrame:
        """`vintages=False` for daily market series (yields, spot prices): they are rarely revised, the API refuses
        their thousands of vintage dates, and a one-day lag is the truth anyway."""
        f = self.cache_dir / f"{series_id}.json"
        if f.exists() and (time.time() - f.stat().st_mtime) <= REFRESH_AFTER_S:
            rows = json.loads(f.read_text())
        else:
            rows = self._fetch(series_id, vintages=vintages)
            f.write_text(json.dumps(rows))
        rows = [r if len(r) == 3 else [r[0], r[1], None] for r in rows]  # caches written before release dates existed
        df = pd.DataFrame(rows, columns=["reference_date", "value", "release_date"])
        df["reference_date"] = pd.to_datetime(df["reference_date"])
        df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
        if vintages:
            df = _date_by_period_end(df)
        df = apply_transform(df, transform)
        lo = pd.Timestamp(start) - pd.Timedelta(days=400)
        return df[(df["reference_date"] >= lo) & (df["reference_date"] <= pd.Timestamp(end))].reset_index(drop=True)
