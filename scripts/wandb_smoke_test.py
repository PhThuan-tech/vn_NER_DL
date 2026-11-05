"""Smoke test cho Weights & Biases: log vài metric giả để kiểm tra kết nối.

Cách chạy (từ thư mục gốc repo):
    python scripts/wandb_smoke_test.py

Cần biến môi trường (hoặc file .env):
    WANDB_API_KEY   (hoặc đã chạy `wandb login` trước đó)
    WANDB_PROJECT   (mặc định: vi-ner-phoner)
    WANDB_ENTITY    (tuỳ chọn)
"""
import math
import os
import time

import wandb
from dotenv import load_dotenv


def main() -> None:
    load_dotenv()

    run = wandb.init(
        project=os.getenv("WANDB_PROJECT", "vi-ner-phoner"),
        entity=os.getenv("WANDB_ENTITY") or None,
        name="smoke-test",
        config={"purpose": "smoke_test", "steps": 10},
        tags=["smoke-test"],
    )

    steps = 10
    for step in range(1, steps + 1):
        loss = 2.0 * math.exp(-0.3 * step)          # giảm dần
        f1 = 0.9 * (1 - math.exp(-0.3 * step))      # tăng dần
        wandb.log({"train/loss": loss, "val/f1": f1}, step=step)
        time.sleep(0.2)

    print(f"Run URL: {run.url}")
    wandb.finish()


if __name__ == "__main__":
    main()
