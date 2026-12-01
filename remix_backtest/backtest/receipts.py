"""Receipts: every engine result gets an id the UI can cite.

Process-local store with optional JSON persistence (a directory given to the store, or REMIX_RECEIPTS_DIR).
Also tracks how many backtests each strategy version has been through
(the disclosed "backtest_iterations" count).
"""
from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path
from typing import Any


class ReceiptStore:
    def __init__(self, persist_dir: Path | None = None) -> None:
        self._mem: dict[str, dict[str, Any]] = {}
        self._iterations: dict[tuple[str, int], int] = {}
        env = os.environ.get("REMIX_RECEIPTS_DIR")
        self.dir = persist_dir or (Path(env) if env else None)
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def new_id(prefix: str = "bt") -> str:
        return f"{prefix}_{int(time.time() * 1000):x}{secrets.token_hex(3)}"

    def bump_iterations(self, strategy_id: str, version: int) -> int:
        k = (strategy_id, version)
        self._iterations[k] = self._iterations.get(k, 0) + 1
        return self._iterations[k]

    def put(self, receipt: dict[str, Any]) -> str:
        rid = receipt["receipt_id"]
        self._mem[rid] = receipt
        if self.dir:
            (self.dir / f"{rid}.json").write_text(json.dumps(receipt, default=str))
        return rid

    def delete(self, rid: str) -> None:
        """Forget a receipt nothing points at any more (a paper record's superseded run)."""
        self._mem.pop(rid, None)
        if self.dir:
            (self.dir / f"{rid}.json").unlink(missing_ok=True)

    def get(self, rid: str) -> dict[str, Any] | None:
        if rid in self._mem:
            return self._mem[rid]
        if self.dir and (self.dir / f"{rid}.json").exists():
            return json.loads((self.dir / f"{rid}.json").read_text())
        return None


RECEIPTS = ReceiptStore()
