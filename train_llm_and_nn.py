"""Train PriceEncoderNN (GRU regime classifier) and LoRA-adapted LLM for JSON trade proposals."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

Action = Literal["BUY", "SELL", "HOLD"]


@dataclass
class TrainConfig:
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    nn_weights_path: str = "./price_encoder_nn.pt"
    adapter_dir: str = "./lora_trader_adapter"
    sft_output_dir: str = "./lora_trader_out"
    seq_len: int = 16
    input_dim: int = 3  # [return, rolling_vol, high_low_range]
    hidden_dim: int = 64
    max_trade_inr: float = 2.0
    nn_epochs: int = 5
    nn_batch_size: int = 32
    nn_lr: float = 1e-3
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    sft_max_steps: int = 20
    sft_batch_size: int = 2
    sft_lr: float = 1e-4
    max_length: int = 512
    seed: int = 42


class PriceEncoderNN(nn.Module):
    """Compact GRU over recent return/volatility windows predicting [bear, chop, bull]."""

    def __init__(self, input_dim: int = 3, hidden_dim: int = 64) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h_n = self.gru(x)
        return torch.softmax(self.head(h_n[-1]), dim=-1)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_synthetic_regime_data(
    num_samples: int = 1024,
    seq_len: int = 16,
    input_dim: int = 3,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate point-in-time-style synthetic return windows for Stage 1 pre-training."""
    rng = torch.Generator().manual_seed(seed)
    windows = torch.randn(num_samples, seq_len, input_dim, generator=rng) * 0.02
    # Scale volatility & range channels to stay non-negative
    windows[:, :, 1] = windows[:, :, 1].abs()
    windows[:, :, 2] = windows[:, :, 2].abs()

    mean_ret = windows[:, :, 0].mean(dim=1)
    labels = torch.ones(num_samples, dtype=torch.long)  # 1 = chop
    labels[mean_ret < -0.004] = 0  # 0 = bear
    labels[mean_ret > 0.004] = 2  # 2 = bull
    return windows, labels


def train_price_encoder(cfg: TrainConfig, device: torch.device) -> PriceEncoderNN:
    torch.manual_seed(cfg.seed)
    x_train, y_train = make_synthetic_regime_data(
        num_samples=1024,
        seq_len=cfg.seq_len,
        input_dim=cfg.input_dim,
        seed=cfg.seed,
    )
    loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=cfg.nn_batch_size,
        shuffle=True,
    )

    model = PriceEncoderNN(input_dim=cfg.input_dim, hidden_dim=cfg.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.nn_lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(cfg.nn_epochs):
        total_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            probs = model(xb).clamp(min=1e-6, max=1.0)
            loss = criterion(torch.log(probs), yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * xb.size(0)
        avg = total_loss / len(x_train)
        print(f"[PriceEncoderNN] epoch={epoch + 1}/{cfg.nn_epochs} loss={avg:.4f}")

    Path(cfg.nn_weights_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), cfg.nn_weights_path)
    print(f"[PriceEncoderNN] saved weights -> {cfg.nn_weights_path}")
    return model


def fuse_nn_into_prompt(
    symbol: str,
    price_inr: float,
    cash_inr: float,
    probs: list[float],
    max_trade_inr: float = 2.0,
) -> str:
    bear_p, chop_p, bull_p = [round(float(p), 3) for p in probs[:3]]
    return (
        "You are a disciplined trading analyst. Output ONLY valid JSON with keys "
        '{"action":"BUY|SELL|HOLD","amount_inr":float,"rationale":"short"}. '
        f"Never exceed amount_inr {max_trade_inr:.1f}.\n"
        f"Snapshot: symbol={symbol}, price_inr={price_inr:.2f}, cash_inr={cash_inr:.2f}, "
        f"nn_probs={{bear:{bear_p},chop:{chop_p},bull:{bull_p}}}\n"
        "JSON: "
    )


def oracle_target_json(probs: list[float], cash_inr: float, max_trade_inr: float) -> str:
    bear_p, chop_p, bull_p = probs[:3]
    if bull_p > 0.55 and cash_inr >= max_trade_inr:
        payload = {"action": "BUY", "amount_inr": max_trade_inr, "rationale": "nn_bull_regime"}
    elif bear_p > 0.55:
        payload = {"action": "SELL", "amount_inr": max_trade_inr, "rationale": "nn_bear_regime"}
    elif chop_p >= 0.5:
        payload = {"action": "HOLD", "amount_inr": 0.0, "rationale": "nn_chop_regime"}
    else:
        payload = {"action": "HOLD", "amount_inr": 0.0, "rationale": "uncertain_regime"}
    return json.dumps(payload, separators=(",", ":"))


def build_sft_dataset(price_nn: PriceEncoderNN, cfg: TrainConfig, device: torch.device) -> Dataset:
    windows, _ = make_synthetic_regime_data(
        num_samples=64,
        seq_len=cfg.seq_len,
        input_dim=cfg.input_dim,
        seed=cfg.seed + 100,
    )
    price_nn.eval()
    with torch.no_grad():
        probs_batch = price_nn(windows.to(device)).cpu().tolist()

    rows = []
    for idx, probs in enumerate(probs_batch):
        symbol = "PROXY_EQ"
        price_inr = round(10.0 + (idx % 10) * 0.25, 2)
        cash_inr = max(0.0, 100.0 - (idx % 12) * 1.5)
        prompt = fuse_nn_into_prompt(symbol, price_inr, cash_inr, probs, cfg.max_trade_inr)
        target = oracle_target_json(probs, cash_inr, cfg.max_trade_inr)
        rows.append({"text": prompt + target})

    return Dataset.from_list(rows)


def build_lora_llm(cfg: TrainConfig, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(cfg.model_id, torch_dtype=dtype)

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()
    return model, tokenizer


def train_lora_llm(price_nn: PriceEncoderNN, cfg: TrainConfig, device: torch.device) -> None:
    dataset = build_sft_dataset(price_nn, cfg, device)
    model, tokenizer = build_lora_llm(cfg, device)

    sft_cfg = SFTConfig(
        output_dir=cfg.sft_output_dir,
        dataset_text_field="text",
        max_length=cfg.max_length,
        per_device_train_batch_size=cfg.sft_batch_size,
        gradient_accumulation_steps=2,
        max_steps=cfg.sft_max_steps,
        learning_rate=cfg.sft_lr,
        bf16=(device.type == "cuda"),
        logging_steps=5,
        save_strategy="no",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()

    Path(cfg.adapter_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(cfg.adapter_dir)
    tokenizer.save_pretrained(cfg.adapter_dir)
    print(f"[LoRA LLM] saved adapter -> {cfg.adapter_dir}")


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train PriceEncoderNN and LoRA LLM trader.")
    parser.add_argument("--model-id", default=os.getenv("LLM_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct"))
    parser.add_argument("--nn-only", action="store_true", help="Only train and save PriceEncoderNN.")
    parser.add_argument("--skip-nn", action="store_true", help="Load existing PriceEncoderNN weights.")
    parser.add_argument("--nn-epochs", type=int, default=5)
    parser.add_argument("--sft-steps", type=int, default=20)
    args = parser.parse_args()

    return TrainConfig(
        model_id=args.model_id,
        nn_epochs=args.nn_epochs,
        sft_max_steps=args.sft_steps,
        nn_weights_path="./price_encoder_nn.pt",
        adapter_dir="./lora_trader_adapter",
    )


def main() -> None:
    cfg = parse_args()
    device = select_device()
    print(f"Using device: {device}")

    if cfg.skip_nn and os.path.exists(cfg.nn_weights_path):
        price_nn = PriceEncoderNN(input_dim=cfg.input_dim, hidden_dim=cfg.hidden_dim).to(device)
        price_nn.load_state_dict(torch.load(cfg.nn_weights_path, map_location=device))
        print(f"[PriceEncoderNN] loaded <- {cfg.nn_weights_path}")
    else:
        price_nn = train_price_encoder(cfg, device)

    if cfg.nn_only:
        return

    train_lora_llm(price_nn, cfg, device)


if __name__ == "__main__":
    main()