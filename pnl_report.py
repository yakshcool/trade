import sys
from proxy_ledger import ProxyLedger

mark_price = float(sys.argv[1]) if len(sys.argv) > 1 else 10.2
symbol = sys.argv[2] if len(sys.argv) > 2 else "PROXY_EQ"

ledger = ProxyLedger(db_path="proxy_ledger.db")
cash = ledger.get_cash()
qty, avg_cost = ledger.get_position(symbol)
holdings_val = qty * mark_price
equity = cash + holdings_val
pnl_inr = equity - ledger.initial_cash_inr
pnl_pct = (pnl_inr / ledger.initial_cash_inr) * 100.0

print(f"Symbol:        {symbol}")
print(f"Cash:          ₹{cash:.2f}")
print(f"Position qty:  {qty:.6f} (avg cost ₹{avg_cost:.2f})")
print(f"Mark value:    ₹{holdings_val:.2f} @ ₹{mark_price:.2f}")
print(f"Total equity:  ₹{equity:.2f}")
print(f"PnL:           {pnl_inr:+.2f} INR ({pnl_pct:+.2f}%)")
print(f"Filled trades: {ledger.trade_count()}")
ledger.close()