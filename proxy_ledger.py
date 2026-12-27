"""Deterministic SQLite proxy ledger and pre-trade risk gate for the capstone."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

Action = Literal["BUY", "SELL", "HOLD"]


@dataclass
class TradeProposal:
    symbol: str
    action: Action
    amount_inr: float
    rationale: str
    client_order_id: str | None = None


class ProxyLedger:
    """Enforces a fixed cash proxy (default ₹100) and per-trade cap (default ≤ ₹2)."""

    def __init__(
        self,
        initial_cash_inr: float = 100.0,
        max_trade_inr: float = 2.0,
        max_trades_per_run: int = 50,
        db_path: str = "proxy_ledger.db",
    ) -> None:
        if initial_cash_inr <= 0:
            raise ValueError("initial_cash_inr must be positive")
        if max_trade_inr <= 0:
            raise ValueError("max_trade_inr must be positive")

        self.initial_cash_inr = float(initial_cash_inr)
        self.max_trade_inr = float(max_trade_inr)
        self.max_trades_per_run = int(max_trades_per_run)
        self.db_path = db_path

        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS state (
                    k TEXT PRIMARY KEY,
                    v REAL NOT NULL
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS positions (
                    symbol TEXT PRIMARY KEY,
                    qty REAL NOT NULL DEFAULT 0.0,
                    avg_cost_inr REAL NOT NULL DEFAULT 0.0
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_utc TEXT NOT NULL,
                    client_order_id TEXT,
                    symbol TEXT NOT NULL,
                    action TEXT NOT NULL,
                    qty REAL NOT NULL,
                    price_inr REAL NOT NULL,
                    notional_inr REAL NOT NULL,
                    cash_after_inr REAL NOT NULL,
                    position_qty_after REAL NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    rationale TEXT NOT NULL
                )
                """
            )
            self.conn.execute(
                "INSERT OR IGNORE INTO state (k, v) VALUES ('cash_inr', ?)",
                (self.initial_cash_inr,),
            )

    def get_cash(self) -> float:
        row = self.conn.execute("SELECT v FROM state WHERE k = 'cash_inr'").fetchone()
        return float(row["v"]) if row else 0.0

    def _set_cash(self, cash_inr: float) -> None:
        self.conn.execute("UPDATE state SET v = ? WHERE k = 'cash_inr'", (float(cash_inr),))

    def get_position(self, symbol: str) -> tuple[float, float]:
        row = self.conn.execute(
            "SELECT qty, avg_cost_inr FROM positions WHERE symbol = ?",
            (symbol,),
        ).fetchone()
        if not row:
            return 0.0, 0.0
        return float(row["qty"]), float(row["avg_cost_inr"])

    def _set_position(self, symbol: str, qty: float, avg_cost_inr: float) -> None:
        self.conn.execute(
            """
            INSERT INTO positions (symbol, qty, avg_cost_inr)
            VALUES (?, ?, ?)
            ON CONFLICT(symbol) DO UPDATE SET
                qty = excluded.qty,
                avg_cost_inr = excluded.avg_cost_inr
            """,
            (symbol, float(qty), float(avg_cost_inr)),
        )

    def trade_count(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM trades WHERE status = 'FILLED'"
        ).fetchone()
        return int(row["cnt"]) if row else 0

    def equity_inr(self, marks: dict[str, float]) -> float:
        cash = self.get_cash()
        rows = self.conn.execute("SELECT symbol, qty FROM positions").fetchall()
        holdings = sum(float(r["qty"]) * float(marks.get(r["symbol"], 0.0)) for r in rows)
        return cash + holdings

    def execute_gated(self, proposal: TradeProposal, price_inr: float) -> dict:
        ts_utc = datetime.now(timezone.utc).isoformat()
        symbol = proposal.symbol.strip() or "PROXY_EQ"
        cash = self.get_cash()
        qty, avg_cost = self.get_position(symbol)

        # Idempotency check if caller supplies client_order_id
        if proposal.client_order_id:
            existing = self.conn.execute(
                "SELECT status, reason, notional_inr FROM trades WHERE client_order_id = ?",
                (proposal.client_order_id,),
            ).fetchone()
            if existing:
                return {
                    "status": "DUPLICATE_SKIPPED",
                    "reason": "client_order_id_already_logged",
                    "client_order_id": proposal.client_order_id,
                    "cash_inr": cash,
                    "qty": qty,
                }

        # Deterministic risk gates (LLM cannot bypass)
        if price_inr <= 0 or not (price_inr == price_inr):  # NaN/non-positive guard
            return self._record(
                ts_utc, proposal, symbol, 0.0, price_inr, 0.0, cash, qty, "REJECTED", "invalid_price"
            )

        if self.trade_count() >= self.max_trades_per_run:
            return self._record(
                ts_utc, proposal, symbol, 0.0, price_inr, 0.0, cash, qty, "REJECTED", "max_trades_reached"
            )

        action = proposal.action
        if action == "HOLD":
            return self._record(
                ts_utc, proposal, symbol, 0.0, price_inr, 0.0, cash, qty, "HOLD", "no_trade"
            )

        clamped_notional = min(max(float(proposal.amount_inr), 0.0), self.max_trade_inr)
        if clamped_notional <= 0.0:
            return self._record(
                ts_utc, proposal, symbol, 0.0, price_inr, 0.0, cash, qty, "REJECTED", "zero_notional"
            )

        if action == "BUY":
            if cash < clamped_notional:
                return self._record(
                    ts_utc,
                    proposal,
                    symbol,
                    0.0,
                    price_inr,
                    clamped_notional,
                    cash,
                    qty,
                    "REJECTED",
                    "insufficient_cash",
                )

            fill_qty = clamped_notional / price_inr
            new_qty = qty + fill_qty
            new_avg_cost = (
                ((qty * avg_cost) + clamped_notional) / new_qty if new_qty > 0 else 0.0
            )
            new_cash = cash - clamped_notional

            with self.conn:
                self._set_cash(new_cash)
                self._set_position(symbol, new_qty, new_avg_cost)
                return self._record(
                    ts_utc,
                    proposal,
                    symbol,
                    fill_qty,
                    price_inr,
                    clamped_notional,
                    new_cash,
                    new_qty,
                    "FILLED",
                    "capped_to_max_trade_inr" if proposal.amount_inr > self.max_trade_inr else "ok",
                )

        if action == "SELL":
            max_sell_value = qty * price_inr
            sell_notional = min(clamped_notional, max_sell_value)
            if sell_notional <= 0.0 or qty <= 0.0:
                return self._record(
                    ts_utc,
                    proposal,
                    symbol,
                    0.0,
                    price_inr,
                    0.0,
                    cash,
                    qty,
                    "REJECTED",
                    "no_position",
                )

            sell_qty = sell_notional / price_inr
            new_qty = max(0.0, qty - sell_qty)
            new_avg_cost = 0.0 if new_qty == 0.0 else avg_cost
            new_cash = cash + sell_notional

            with self.conn:
                self._set_cash(new_cash)
                self._set_position(symbol, new_qty, new_avg_cost)
                return self._record(
                    ts_utc,
                    proposal,
                    symbol,
                    sell_qty,
                    price_inr,
                    sell_notional,
                    new_cash,
                    new_qty,
                    "FILLED",
                    "ok",
                )

        return self._record(
            ts_utc, proposal, symbol, 0.0, price_inr, 0.0, cash, qty, "REJECTED", "unsupported_action"
        )

    def _record(
        self,
        ts_utc: str,
        proposal: TradeProposal,
        symbol: str,
        qty: float,
        price_inr: float,
        notional_inr: float,
        cash_after_inr: float,
        position_qty_after: float,
        status: str,
        reason: str,
    ) -> dict:
        self.conn.execute(
            """
            INSERT INTO trades (
                ts_utc, client_order_id, symbol, action, qty, price_inr,
                notional_inr, cash_after_inr, position_qty_after, status, reason, rationale
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts_utc,
                proposal.client_order_id,
                symbol,
                proposal.action,
                float(qty),
                float(price_inr),
                float(notional_inr),
                float(cash_after_inr),
                float(position_qty_after),
                status,
                reason,
                proposal.rationale,
            ),
        )
        self.conn.commit()
        return {
            "status": status,
            "reason": reason,
            "symbol": symbol,
            "action": proposal.action,
            "qty": qty,
            "notional_inr": notional_inr,
            "cash_inr": cash_after_inr,
            "position_qty": position_qty_after,
            "client_order_id": proposal.client_order_id,
        }

    def close(self) -> None:
        self.conn.close()


if __name__ == "__main__":
    ledger = ProxyLedger(initial_cash_inr=100.0, max_trade_inr=2.0, db_path=":memory:")
    samples = [
        (TradeProposal("PROXY_EQ", "BUY", 50.0, "overshoot_test", "ord-1"), 10.0),  # clamped to ₹2
        (TradeProposal("PROXY_EQ", "BUY", 50.0, "duplicate_test", "ord-1"), 10.0),  # skipped
        (TradeProposal("PROXY_EQ", "SELL", 2.0, "take_profit", "ord-2"), 10.5),
        (TradeProposal("PROXY_EQ", "HOLD", 0.0, "flat_regime", "ord-3"), 10.5),
    ]
    for proposal, price in samples:
        print(ledger.execute_gated(proposal, price))
    print("Equity @ 10.5:", ledger.equity_inr({"PROXY_EQ": 10.5}))
    ledger.close()