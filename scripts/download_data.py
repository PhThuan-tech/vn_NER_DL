"""Tải PhoNER_COVID19 (word-level + syllable-level) từ repo chính thức của VinAI.

https://github.com/VinAIResearch/PhoNER_COVID19

Chạy từ thư mục gốc repo (không cần bash/WSL, chạy được trên Windows/Linux/macOS):
    python scripts/download_data.py
"""
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/main/data"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    for level in ("word", "syllable"):
        out_dir = DATA_DIR / level
        out_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "dev", "test"):
            for ext in ("conll", "json"):
                name = f"{split}_{level}.{ext}"
                print(f"-> {level}/{name}")
                urllib.request.urlretrieve(f"{BASE_URL}/{level}/{name}", out_dir / name)
    print(f"Done. Data saved to: {DATA_DIR}")


if __name__ == "__main__":
    main()
