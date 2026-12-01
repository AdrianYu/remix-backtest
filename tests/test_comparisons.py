"""Reference curves: buy and hold of one ticker, scaled to the starting cash, with its own receipt."""
from remix_backtest.backtest.receipts import ReceiptStore
from remix_backtest.backtest.reference import reference_curve, resolve_reference
from remix_backtest.data.synthetic import SyntheticProvider


def test_reference_curve_is_buy_and_hold_scaled_to_cash():
    provider = SyntheticProvider()
    receipts = ReceiptStore()
    start, end = provider.default_window()
    rc = reference_curve(provider, "index:DJI", start, end, 10_000.0, label="DJI", receipts=receipts)
    assert rc["receipt_id"].startswith("rs_") and rc["kind"] == "reference" and receipts.get(rc["receipt_id"]) is rc
    assert rc["equity"][0]["equity"] == 10_000.0 and len(rc["equity"]) == rc["summary"]["bars"] > 100
    close = provider.get_bars(["index:DJI"], start, end).close["index:DJI"]
    assert abs(rc["summary"]["total_return"] - (close.iloc[-1] / close.iloc[0] - 1)) < 1e-6
    assert rc["summary"]["max_drawdown"] <= 0
    assert resolve_reference(provider, "index:DJI")["ticker"] == "index:DJI"
