# Risk-Gated AI Stock Trading Agent (Paper-Trading Capstone)

A modular, human-in-the-loop paper-trading prototype that separates **neural/LLM reasoning** from **deterministic execution, risk gating, and SQLite audit logging**.

By default, the agent runs strictly against a local **₹100 proxy account** with a hard **≤ ₹2 per-trade cap** (`ProxyLedger`) and `LIVE_TRADING=false`. No real money or live brokerage orders are placed during standard execution.

---

## Architecture Overview

1. **Market Regime Encoder (`PriceEncoderNN`)**: A GRU-based PyTorch neural network (`train_llm_and_nn.py`) that consumes a rolling window of return/volatility/range features and outputs market-state probabilities (`bear`, `chop`, `bull`).
2. **LLM Decision Bridge**: Fuses `PriceEncoderNN` probabilities and current ledger state into a prompt for a LoRA-tuned Transformer (or stubbed fallback) and validates the structured JSON output with **Pydantic** (`BUY` / `SELL` / `HOLD`, `amount_inr`, `rationale`).
3. **Deterministic Risk Gate (`proxy_ledger.py`)**: Enforces hard capital rules in SQLite (`proxy_ledger.db`)—starting cash (`₹100`), per-trade cap (`≤ ₹2`), position checks, and idempotency keys (`client_order_id`).
4. **Swappable Broker Layer (`BrokerAdapter`)**: Isolates paper simulation (`PaperProxyAdapter`) from optional external broker integrations (Alpaca Paper / Zerodha Kite Connect), locked behind `LIVE_TRADING=false`.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `proxy_ledger.py` | SQLite-backed deterministic ledger, position tracker, and risk gate (`₹100` cash, `≤ ₹2`/trade). |
| `train_llm_and_nn.py` | PyTorch `PriceEncoderNN` (GRU regime classifier), prompt-fusion helper, and LoRA training setup. |
| `run_agent.py` | Single-shot end-to-end inference, Pydantic validation, and risk-gated ledger execution. |
| `run_loopy.py` | Continuous local proxy-trading loop on simulated price ticks with graceful `c` + Enter stop command. |
| `pnl_report.py` | Utility to compute cash, holdings value, total equity, and unrealized PnL from `proxy_ledger.db`. |

---

## Quick Start (macOS / Linux)

### 1. Create and Activate Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -U torch transformers peft trl datasets pydantic python-dotenv alpaca-py
