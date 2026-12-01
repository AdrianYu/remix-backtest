"""Alpaca Market Data: price history and dividend records.

- daily history: US stocks and ETFs from 2016 and the main coins from 2021, adjusted for splits and spin-offs, not
  for dividends;
- five-minute bars of the regular session, and of coins around the clock;
- cash dividends with their ex-dates, which the backtester pays as cash.

`AlpacaProvider` (data/public.py) builds a data provider on this client. The same client can also serve as the
history source behind another feed that is on the same adjustment: the two then join without a step.

Free-plan facts this code relies on: `feed=sip` gives full-market daily bars back to 2016-01-04 (the default feed
does not); bars from the last 15 minutes are refused, which never matters for history; 200 calls a minute.
"""
from __future__ import annotations

import os
import time
from typing import Any

import httpx
import pandas as pd

DATA_URL = "https://data.alpaca.markets"
HISTORY_START = "2016-01-01"
ADJUSTMENT = "split,spin-off"  # checked against a second feed on the same adjustment on Nov 17, 2026: 0.03% apart on the worst day across 108 symbols
PAGE = 10_000
BATCH = 25  # symbols per bars request
FIELDS = ["open", "high", "low", "close", "volume"]


class AlpacaError(RuntimeError):
    pass


def alpaca_symbol(ticker: str) -> tuple[str, str] | None:
    """Our ticker -> (kind, Alpaca's symbol), or None when Alpaca has no history for that class.
    'AAPL' -> ('stock', 'AAPL'); 'crypto:BTC' -> ('crypto', 'BTC/USD'); indices, commodities, currencies -> None."""
    if ":" not in ticker:
        return "stock", ticker.upper()
    cls, sym = ticker.split(":", 1)
    if cls.lower() == "crypto":
        return "crypto", f"{sym.upper()}/USD"
    return None


class AlpacaClient:
    def __init__(self, key: str | None = None, secret: str | None = None, transport: httpx.BaseTransport | None = None) -> None:
        self.key = key if key is not None else os.environ.get("ALPACA_API_KEY_ID", "")
        self.secret = secret if secret is not None else os.environ.get("ALPACA_API_SECRET_KEY", "")
        if not self.key or not self.secret:
            raise AlpacaError("ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are not set")
        self._client = httpx.Client(timeout=60, transport=transport, headers={"APCA-API-KEY-ID": self.key, "APCA-API-SECRET-KEY": self.secret})

    @staticmethod
    def configured() -> bool:
        return bool(os.environ.get("ALPACA_API_KEY_ID") and os.environ.get("ALPACA_API_SECRET_KEY"))

    # ---------------------------------------------------------------- http
    def _get(self, path: str, **params: Any) -> dict[str, Any]:
        for attempt in range(4):
            r = self._client.get(DATA_URL + path, params=params)
            if r.status_code == 429:  # the per-minute limit: wait for the window the server names, then go on
                reset = float(r.headers.get("x-ratelimit-reset") or 0)
                time.sleep(min(60.0, max(1.0, reset - time.time())) if reset else 5.0 * (attempt + 1))
                continue
            if r.status_code != 200:
                raise AlpacaError(f"{path} -> HTTP {r.status_code}: {r.text[:120]}")
            try:
                return r.json()
            except ValueError as e:
                raise AlpacaError(f"{path} -> not JSON") from e
        raise AlpacaError(f"{path} -> rate limited four times in a row")

    def _pages(self, path: str, key: str, **params: Any) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        token: str | None = None
        while True:
            body = self._get(path, **params, **({"page_token": token} if token else {}))
            for name, rows in (body.get(key) or {}).items():
                out.setdefault(name, []).extend(rows or [])
            token = body.get("next_page_token")
            if not token:
                return out

    # ---------------------------------------------------------------- daily bars
    @staticmethod
    def _frame(rows: list[dict[str, Any]], crypto: bool) -> pd.DataFrame:
        """Alpaca bars -> our daily frame. Stock bars are stamped at New York midnight in UTC, so the date is the
        Eastern date; coin bars are stamped at 00:00Z, the UTC date."""
        df = pd.DataFrame(rows)
        stamp = pd.to_datetime(df["t"], utc=True)
        idx = stamp.dt.normalize().dt.tz_localize(None) if crypto else stamp.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
        out = pd.DataFrame({"open": df["o"].astype(float).values, "high": df["h"].astype(float).values, "low": df["l"].astype(float).values,
                            "close": df["c"].astype(float).values, "volume": df["v"].astype(float).values}, index=pd.DatetimeIndex(idx, name="date"))
        return out[~out.index.duplicated(keep="last")].sort_index()

    def daily_bars(self, tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        """Daily bars per ticker (ours, not Alpaca's symbol) for [start, end], split- and spin-off-adjusted.
        Tickers Alpaca has no history for, or returns nothing for, are simply absent from the result."""
        stocks = {alpaca_symbol(t)[1]: t for t in tickers if (alpaca_symbol(t) or ("", ""))[0] == "stock"}  # type: ignore[index]
        coins = {alpaca_symbol(t)[1]: t for t in tickers if (alpaca_symbol(t) or ("", ""))[0] == "crypto"}  # type: ignore[index]
        out: dict[str, pd.DataFrame] = {}
        names = list(stocks)
        for i in range(0, len(names), BATCH):
            got = self._pages("/v2/stocks/bars", "bars", symbols=",".join(names[i:i + BATCH]), timeframe="1Day", start=start, end=end, limit=PAGE,
                              adjustment=ADJUSTMENT, feed="sip")
            for sym, rows in got.items():
                if rows:
                    out[stocks[sym]] = self._frame(rows, crypto=False)
        names = list(coins)
        for i in range(0, len(names), BATCH):
            got = self._pages("/v1beta3/crypto/us/bars", "bars", symbols=",".join(names[i:i + BATCH]), timeframe="1Day", start=start, end=end, limit=PAGE)
            for sym, rows in got.items():
                if rows:
                    out[coins[sym]] = self._frame(rows, crypto=True)
        return out

    # ---------------------------------------------------------------- five-minute bars
    def intraday_bars(self, tickers: list[str], start: str, end: str, now: pd.Timestamp | None = None) -> dict[str, pd.DataFrame]:
        """Five-minute bars of the regular session for US stocks and funds, for the days [start, end], on New York
        wall-clock time (data/intraday.py), split- and spin-off-adjusted like the daily bars. Tickers Alpaca has
        nothing for are absent. The free plan refuses the last 15 minutes, so the request stops 20 minutes before `now`."""
        from remix_backtest.data.intraday import regular_hours

        coins = {alpaca_symbol(t)[1]: t for t in tickers if (alpaca_symbol(t) or ("", ""))[0] == "crypto"}  # type: ignore[index]
        names = {alpaca_symbol(t)[1]: t for t in tickers if (alpaca_symbol(t) or ("", ""))[0] == "stock"}  # type: ignore[index]
        if coins:  # coins have their own endpoint and their own clock (UTC, around the clock)
            return {**self._coin_bars(coins, start, end, now), **(self.intraday_bars(list(names.values()), start, end, now) if names else {})}
        first = pd.Timestamp(start, tz="America/New_York").tz_convert("UTC")
        last = (pd.Timestamp(end, tz="America/New_York") + pd.Timedelta(days=1)).tz_convert("UTC")
        cutoff = (now if now is not None else pd.Timestamp.now(tz="UTC")).tz_convert("UTC") - pd.Timedelta(minutes=20)
        last = min(last, cutoff)
        out: dict[str, pd.DataFrame] = {}
        if last <= first:
            return out
        stamp = "%Y-%m-%dT%H:%M:%SZ"
        for sym, ticker in names.items():  # one symbol a call: a page is 10,000 bars whatever the number of symbols
            rows = self._pages("/v2/stocks/bars", "bars", symbols=sym, timeframe="5Min", start=first.strftime(stamp), end=last.strftime(stamp),
                               limit=PAGE, adjustment=ADJUSTMENT, feed="sip").get(sym) or []
            if not rows:
                continue
            df = pd.DataFrame(rows)
            frame = pd.DataFrame({"open": df["o"].astype(float).values, "high": df["h"].astype(float).values, "low": df["l"].astype(float).values,
                                  "close": df["c"].astype(float).values, "volume": df["v"].astype(float).values},
                                 index=pd.DatetimeIndex(pd.to_datetime(df["t"], utc=True)))
            frame = regular_hours(frame)
            if len(frame):
                out[ticker] = frame
        return out

    def _coin_bars(self, names: dict[str, str], start: str, end: str, now: pd.Timestamp | None) -> dict[str, pd.DataFrame]:
        """Five-minute coin bars for the UTC days [start, end], stamped on UTC time with no zone attached: 288 a day,
        every day, from 2021. Alpaca gives a bar for every five minutes; most carry no volume (measured Nov 17, 2026:
        a third of Bitcoin's bars, nine in ten of Litecoin's), so coin volume is not something to build a rule on."""
        first = pd.Timestamp(start, tz="UTC")
        last = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
        last = min(last, (now if now is not None else pd.Timestamp.now(tz="UTC")).tz_convert("UTC") - pd.Timedelta(minutes=1))
        out: dict[str, pd.DataFrame] = {}
        if last <= first:
            return out
        stamp = "%Y-%m-%dT%H:%M:%SZ"
        for sym, ticker in names.items():
            rows = self._pages("/v1beta3/crypto/us/bars", "bars", symbols=sym, timeframe="5Min", start=first.strftime(stamp), end=last.strftime(stamp), limit=PAGE).get(sym) or []
            if not rows:
                continue
            df = pd.DataFrame(rows)
            idx = pd.DatetimeIndex(pd.to_datetime(df["t"], utc=True)).tz_localize(None)
            frame = pd.DataFrame({"open": df["o"].astype(float).values, "high": df["h"].astype(float).values, "low": df["l"].astype(float).values,
                                  "close": df["c"].astype(float).values, "volume": df["v"].astype(float).values}, index=idx)
            frame = frame[(frame.index >= first.tz_localize(None)) & (frame.index < last.tz_localize(None))]
            frame = frame[~frame.index.duplicated(keep="last")].sort_index()
            if len(frame):
                out[ticker] = frame
        return out

    # ---------------------------------------------------------------- dividends
    def dividends(self, tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
        """Cash dividends per stock or fund ticker with an ex-date in [start, end]: columns `date` (ex-date), `amount`
        (dollars per share on today's split-adjusted basis, the basis the prices are on), `raw` (per share as paid at the
        time) and `special`. Alpaca reports the amount per share as it was on the day; a share then is `new/old` shares
        now for every split since, so the amount is divided by the splits that came after it. Spin-off adjustments,
        which move old prices by a few percent, are not applied to old dividends."""
        names = {alpaca_symbol(t)[1]: t for t in tickers if (alpaca_symbol(t) or ("", ""))[0] == "stock"}  # type: ignore[index]
        out: dict[str, pd.DataFrame] = {t: pd.DataFrame(columns=["date", "amount", "raw", "special"]) for t in names.values()}
        syms = list(names)
        for i in range(0, len(syms), BATCH):
            got = self._pages("/v1/corporate-actions", "corporate_actions", symbols=",".join(syms[i:i + BATCH]), types="cash_dividend,forward_split,reverse_split",
                              start=start, end="2100-01-01", limit=1000)  # splits after `end` still rescale dividends before it
            splits: dict[str, list[tuple[str, float]]] = {}
            for s in (got.get("forward_splits") or []) + (got.get("reverse_splits") or []):
                if s.get("symbol") in names and float(s.get("new_rate") or 0) > 0 and float(s.get("old_rate") or 0) > 0:
                    splits.setdefault(s["symbol"], []).append((s["ex_date"], float(s["old_rate"]) / float(s["new_rate"])))
            rows: dict[str, list[dict[str, Any]]] = {}
            for d in got.get("cash_dividends") or []:
                sym = d.get("symbol")
                if sym not in names or not d.get("ex_date") or d["ex_date"] > end or float(d.get("rate") or 0) <= 0:
                    continue
                factor = 1.0
                for ex, f in splits.get(sym, []):
                    if ex > d["ex_date"]:
                        factor *= f
                rows.setdefault(sym, []).append({"date": d["ex_date"], "amount": round(float(d["rate"]) * factor, 6), "raw": float(d["rate"]), "special": bool(d.get("special"))})
            for sym, items in rows.items():
                df = pd.DataFrame(items)
                df["date"] = pd.to_datetime(df["date"])
                out[names[sym]] = df.sort_values("date").drop_duplicates(["date", "raw"]).reset_index(drop=True)
        return out
