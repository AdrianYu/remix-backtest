"""What a ticker is, as far as trading it goes.

Today every instrument that can be traded is traded the same way: in units, paid for in full, in US dollars. The record
exists so that this is stated once, here, instead of being assumed wherever a trade is made; and so that the two
kinds of series that are prices of nothing one can own, an index and a bond yield, are refused when a rule tries to
buy them.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from remix_backtest.data.assets import PREFIX_TYPE

KIND_OF_TYPE = {"coins": "coin", "commodities": "commodity", "currencies": "currency", "funds": "mutual_fund", "indices": "index", "bonds": "yield"}
"""An asset type (data/assets.py, named by a ticker's prefix) -> the kind of instrument it is. No prefix: a share."""

NOT_TRADABLE = {
    "index": "an index is a published number, not something that can be bought; trade a fund that tracks it",
    "yield": "a bond yield is a rate, not something that can be bought; trade a bond fund",
}


@dataclass(frozen=True)
class Instrument:
    ticker: str
    kind: str = "share"            # share (a stock or an exchange-traded fund), coin, commodity, currency, mutual_fund, index, yield
    currency: str = "USD"          # what its price is in, and what the account pays in
    session: str = "exchange"      # "exchange": the stock market's hours; "around_the_clock": every day, UTC, no close
    tradable: bool = True
    why_not: str | None = None     # when it cannot be traded, the reason in plain words

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"kind": self.kind, "currency": self.currency, "session": self.session, "tradable": self.tradable}
        if self.why_not:
            out["why_not"] = self.why_not
        return out


@lru_cache(maxsize=4096)
def instrument(ticker: str) -> Instrument:
    """The instrument a ticker names, read from its prefix (`crypto:BTC`, `index:SPX`; none for a share)."""
    prefix = ticker.split(":", 1)[0].lower() if ":" in ticker else ""
    kind = KIND_OF_TYPE.get(PREFIX_TYPE.get(prefix, ""), "share")
    why = NOT_TRADABLE.get(kind)
    return Instrument(ticker=ticker, kind=kind, session="around_the_clock" if kind == "coin" else "exchange", tradable=why is None, why_not=why)
