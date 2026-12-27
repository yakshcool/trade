import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

@dataclass
class OrderRequest:
    symbol: str          # e.g. "NSE:RELIANCE" or "AAPL"
    side: Literal["BUY", "SELL"]
    notional_inr: float  # capped <= 2.0 in your proxy mode
    price: float
    client_order_id: str # idempotency key (prevents duplicate orders on retries)
    tag: str = "capstone_ai"

class BrokerAdapter(ABC):
    @abstractmethod
    def submit_order(self, req: OrderRequest) -> dict: ...

class PaperProxyAdapter(BrokerAdapter):
    """Wraps your existing ProxyLedger (₹100 cap, <= ₹2 per trade)."""
    def __init__(self, ledger):
        self.ledger = ledger

    def submit_order(self, req: OrderRequest) -> dict:
        # Adapt OrderRequest -> TradeProposal and call ledger.execute_gated(...)
        return {"mode": "paper_proxy", "client_order_id": req.client_order_id, "status": "ACCEPTED"}

class KiteConnectAdapter(BrokerAdapter):
    """Skeleton for Kite Connect / Sandbox (requires env secrets + daily token)."""
    def __init__(self, kite_client, live_enabled: bool = False):
        self.kite = kite_client
        self.live_enabled = live_enabled

    def submit_order(self, req: OrderRequest) -> dict:
        if not self.live_enabled:
            return {"mode": "dry_run", "status": "SKIPPED", "reason": "LIVE_TRADING_NOT_ARMED"}

        # Whole-share rounding only (NSE equities don't use fractional shares)
        qty = int(req.notional_inr // req.price)
        if qty < 1:
            return {"mode": "kite", "status": "REJECTED", "reason": "qty_below_1_for_notional"}

        exchange, symbol = req.symbol.split(":", 1)
        tx = "BUY" if req.side == "BUY" else "SELL"
        order_id = self.kite.place_order(
            variety="regular",
            exchange=exchange,
            tradingsymbol=symbol,
            transaction_type=tx,
            quantity=qty,
            product="CNC",
            order_type="MARKET",
            tag=req.tag[:20],
        )
        return {"mode": "kite", "status": "SUBMITTED", "order_id": order_id}