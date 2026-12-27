import json
import os
import uuid
import torch
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from proxy_ledger import ProxyLedger, TradeProposal
from train_llm_and_nn import PriceEncoderNN, fuse_nn_into_prompt
from broker_adapter import OrderRequest, PaperProxyAdapter

load_dotenv()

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

def main():
    live_armed = os.getenv("LIVE_TRADING", "false").lower() == "true"
    max_trade_inr = 2.0

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    price_nn = PriceEncoderNN().to(device)
    if os.path.exists("./price_encoder_nn.pt"):
        price_nn.load_state_dict(torch.load("./price_encoder_nn.pt", map_location=device))
    price_nn.eval()

    ledger = ProxyLedger(initial_cash_inr=100.0, max_trade_inr=max_trade_inr)
    broker = PaperProxyAdapter(ledger)

    # Example market snapshots (replace with point-in-time replay or scheduled feed)
    snapshots = [
        {"symbol": "PROXY_EQ", "price": 10.0, "window": torch.randn(1, 16, 3)},
        {"symbol": "PROXY_EQ", "price": 10.2, "window": torch.randn(1, 16, 3)},
    ]

    for snap in snapshots:
        with torch.no_grad():
            probs = price_nn(snap["window"].to(device))[0].cpu().tolist()

        prompt = fuse_nn_into_prompt(snap["symbol"], snap["price"], 100.0, probs)
        # Stubbed LLM output; swap in your loaded PEFT model / Ollama JSON call
        raw_llm_out = '{"action":"BUY","amount_inr":2.0,"rationale":"nn_bull_tilt"}'

        decision = parse_decision(raw_llm_out)
        clamped_inr = min(decision.amount_inr, max_trade_inr)

        proposal = TradeProposal(
            symbol=snap["symbol"],
            action=decision.action if decision.action in ("BUY", "SELL", "HOLD") else "HOLD",
            amount_inr=clamped_inr,
            rationale=decision.rationale,
        )
        ledger_res = ledger.execute_gated(proposal, snap["price"])

        req = OrderRequest(
            symbol=snap["symbol"],
            side="BUY" if proposal.action == "SELL" else "BUY",  # map SELL appropriately
            notional_inr=clamped_inr,
            price=snap["price"],
            client_order_id=str(uuid.uuid4()),
        )
        broker_res = broker.submit_order(req) if live_armed else {"mode": "paper_only"}
        print(json.dumps({"ledger": ledger_res, "broker": broker_res}))

if __name__ == "__main__":
    main()