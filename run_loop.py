import json
import os
import random
import time
import uuid
from collections import deque

import torch
from pydantic import BaseModel, Field

from proxy_ledger import ProxyLedger, TradeProposal
from train_llm_and_nn import PriceEncoderNN, fuse_nn_into_prompt


class LLMDecision(BaseModel):
    action: str
    amount_inr: float = Field(ge=0.0)
    rationale: str = ""


def parse_decision(raw_text: str) -> LLMDecision:
    try:
        start, end = raw_text.find("{"), raw_text.rfind("}") + 1
        data = json.loads(raw_text[start:end])
        return LLMDecision(**data)
    except Exception:
        return LLMDecision(action="HOLD", amount_inr=0.0, rationale="schema_fallback")


def decide_from_probs(probs: list[float], max_trade_inr: float) -> str:
    """Stub LLM response driven by PriceEncoderNN probs. Replace with your LoRA/Ollama call."""
    bear_p, chop_p, bull_p = probs
    if bull_p > 0.42:
        return json.dumps({"action": "BUY", "amount_inr": max_trade_inr, "rationale": "nn_bull_tilt"})
    if bear_p > 0.42:
        return json.dumps({"action": "SELL", "amount_inr": max_trade_inr, "rationale": "nn_bear_tilt"})
    return json.dumps({"action": "HOLD", "amount_inr": 0.0, "rationale": "nn_chop"})


def main() -> None:
    symbol = "PROXY_EQ"
    max_trade_inr = 2.0
    interval_sec = 2.0  # seconds between simulated ticks

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    price_nn = PriceEncoderNN().to(device)
    if os.path.exists("./price_encoder_nn.pt"):
        price_nn.load_state_dict(torch.load("./price_encoder_nn.pt", map_location=device))
    price_nn.eval()

    # Raise max_trades_per_run so the loop can keep trading until you stop it
    ledger = ProxyLedger(
        initial_cash_inr=100.0,
        max_trade_inr=max_trade_inr,
        max_trades_per_run=100_000,
        db_path="proxy_ledger.db",
    )

    price = 10.0
    window = deque([[0.0, 0.01, 0.01] for _ in range(16)], maxlen=16)

    print("Starting continuous PROXY paper loop. Press Ctrl+C to stop.\n")
    step = 0
    try:
        while True:
            step += 1
            # Simulated random-walk tick (not linked to any real stock market)
            ret = random.gauss(0.0, 0.018)
            price = max(1.0, round(price * (1.0 + ret), 4))
            vol = abs(ret)
            hl_range = vol * random.uniform(1.0, 2.0)
            window.append([ret, vol, hl_range])

            x = torch.tensor([list(window)], dtype=torch.float32, device=device)
            with torch.no_grad():
                probs = price_nn(x)[0].cpu().tolist()

            cash = ledger.get_cash()
            _ = fuse_nn_into_prompt(symbol, price, cash, probs, max_trade_inr)

            raw_llm_out = decide_from_probs(probs, max_trade_inr)
            decision = parse_decision(raw_llm_out)
            action = decision.action if decision.action in ("BUY", "SELL", "HOLD") else "HOLD"
            clamped_inr = min(max(decision.amount_inr, 0.0), max_trade_inr)

            proposal = TradeProposal(
                symbol=symbol,
                action=action,
                amount_inr=clamped_inr,
                rationale=decision.rationale,
                client_order_id=str(uuid.uuid4()),
            )
            res = ledger.execute_gated(proposal, price)
            equity = ledger.equity_inr({symbol: price})
            pnl = equity - ledger.initial_cash_inr

            print(
                f"#{step:04d} | price=₹{price:6.2f} | {res['action']:4s} ({res['status']:8s}) "
                f"| cash=₹{res['cash_inr']:6.2f} | qty={res['position_qty']:.4f} "
                f"| equity=₹{equity:6.2f} | PnL={pnl:+.2f}"
            )
            time.sleep(interval_sec)

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        equity = ledger.equity_inr({symbol: price})
        pnl = equity - ledger.initial_cash_inr
        print(
            f"Final snapshot @ ₹{price:.2f} -> Cash: ₹{ledger.get_cash():.2f} | "
            f"Equity: ₹{equity:.2f} | PnL: {pnl:+.2f} INR | Filled trades: {ledger.trade_count()}"
        )
        ledger.close()


if __name__ == "__main__":
    main()
    