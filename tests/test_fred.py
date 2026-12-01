"""FRED as a macro source: CSV parsing, transforms, first prints with their release dates, and the lag rule."""
import httpx
import pandas as pd

from remix_backtest.data.fred import FredClient, apply_transform
from remix_backtest.testing import fred_csv_handler as _fred_handler


def test_fred_csv_parses_and_transforms(tmp_path):
    c = FredClient(tmp_path / "fred", transport=httpx.MockTransport(_fred_handler), api_key="")
    df = c.series("CPILFESL", "2025-01-01", "2025-12-31")
    assert list(df.columns) == ["reference_date", "value", "release_date"] and df["release_date"].isna().all()
    assert df["value"].iloc[-1] == 124.0 and df["reference_date"].iloc[-1] == pd.Timestamp("2025-12-31")  # the "." row is dropped; dated by period end
    yoy = c.series("CPILFESL", "2025-01-01", "2025-12-31", transform="yoy_pct")
    assert yoy["reference_date"].iloc[0] == pd.Timestamp("2025-01-31") and abs(yoy["value"].iloc[0] - 12 / 101 * 100) < 1e-9
    assert (tmp_path / "fred" / "CPILFESL.json").exists()


def test_apply_transform_variants():
    df = pd.DataFrame({"reference_date": pd.date_range("2024-01-01", periods=3, freq="MS"), "value": [100.0, 110.0, 121.0], "release_date": pd.NaT})
    assert apply_transform(df, None).equals(df)
    mom = apply_transform(df, "mom_pct")
    assert list(mom["value"].round(6)) == [10.0, 10.0]


def _vintage_handler(request: httpx.Request) -> httpx.Response:
    q = dict(request.url.params)
    if request.url.host == "api.stlouisfed.org":
        assert q["api_key"] == "fred-key" and q["realtime_start"] == "1776-07-04"
        if q["series_id"] == "NOVINT":
            return httpx.Response(400, json={"error_message": "Bad Request"})
        obs = [  # Jan: first print 100.0 on Feb 13, revised to 100.5 on Mar 11; Feb: first print 101.0 on Mar 11
            {"date": "2026-01-01", "value": "100.0", "realtime_start": "2026-02-13", "realtime_end": "2026-03-10"},
            {"date": "2026-01-01", "value": "100.5", "realtime_start": "2026-03-11", "realtime_end": "9999-12-31"},
            {"date": "2026-02-01", "value": "101.0", "realtime_start": "2026-03-11", "realtime_end": "9999-12-31"},
            {"date": "2026-03-01", "value": ".", "realtime_start": "2026-04-10", "realtime_end": "9999-12-31"},
        ]
        return httpx.Response(200, json={"count": len(obs), "observations": obs})
    return httpx.Response(200, text="observation_date,NOVINT\n2026-01-01,5.0\n")


def test_api_key_gives_first_prints_with_real_release_dates(tmp_path):
    c = FredClient(tmp_path / "fred", transport=httpx.MockTransport(_vintage_handler), api_key="fred-key")
    df = c.series("CPILFESL", "2026-01-01", "2026-12-31")
    assert list(df["value"]) == [100.0, 101.0]  # the first print, not the revision; the "." vintage is skipped
    assert list(df["release_date"].dt.strftime("%Y-%m-%d")) == ["2026-02-13", "2026-03-11"]
    from remix_backtest.data.align import step_series, visible_from
    s = step_series(visible_from(df, lag_days=15), pd.bdate_range("2026-01-01", "2026-03-31"))
    assert pd.isna(s.loc["2026-02-12"]) and s.loc["2026-02-13"] == 100.0 and s.loc["2026-03-11"] == 101.0  # release dates win over the lag
    # a series without vintages falls back to the CSV and the lag rule
    df2 = c.series("NOVINT", "2026-01-01", "2026-12-31")
    assert list(df2["value"]) == [5.0] and df2["release_date"].isna().all()


def test_csv_fallback_counts_the_lag_from_the_end_of_the_period(tmp_path):
    """October's reading is stamped Oct 1 in the public CSV. With the 15-day catalog lag it must not be visible on
    Oct 16, two weeks before the month it describes is over; it is visible from Oct 31 + 15 days."""
    from remix_backtest.data.align import step_series, visible_from
    c = FredClient(tmp_path / "fred", transport=httpx.MockTransport(_fred_handler), api_key="")
    df = c.series("CPILFESL", "2025-01-01", "2025-12-31")
    days = pd.date_range("2025-10-01", "2025-12-15", freq="D")
    seen = step_series(visible_from(df, 15), days)
    october = 100 + 12 + 10
    assert seen.loc["2025-10-16"] < october and seen.loc["2025-11-14"] < october  # still September's (and earlier) reading
    assert seen.loc["2025-11-15"] == october
