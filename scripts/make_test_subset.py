"""Sinh configs/test_subset_500.json: 500 câu test được chọn ngẫu nhiên nhưng CỐ ĐỊNH.

Mục đích (proposal, Mục 3(c)): LLM few-shot chỉ chạy trên 500 câu test vì chi phí, còn các mô hình
fine-tune được chấm lại trên đúng 500 câu đó để so sánh công bằng. File lưu CHỈ SỐ câu nên cả nhóm
dùng chung một tập con, không phụ thuộc vào phiên bản Python hay máy chạy.

Bình thường KHÔNG cần chạy lại (file đã được commit). Đổi seed/số câu sẽ làm lệch kết quả đã chạy.

Cách chạy (từ thư mục gốc repo):
    python scripts/make_test_subset.py
"""
import json
import random
import sys
from pathlib import Path

# Cho phép `from src...` khi chạy script bằng đường dẫn (thêm thư mục gốc repo vào sys.path).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.data import TEST_SUBSET_PATH, load_split  # noqa: E402

SEED = 42
N = 500


def main() -> None:
    n_test = len(load_split("test", "word"))
    assert n_test == len(load_split("test", "syllable")), "word và syllable phải cùng số câu"

    indices = sorted(random.Random(SEED).sample(range(n_test), N))   # sắp xếp cho dễ đọc/so sánh
    payload = {"split": "test", "seed": SEED, "n": N, "n_test_total": n_test, "indices": indices}
    TEST_SUBSET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TEST_SUBSET_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
        f.write("\n")
    print(f"Wrote {N} of {n_test} test indices to {TEST_SUBSET_PATH}")


if __name__ == "__main__":
    main()
