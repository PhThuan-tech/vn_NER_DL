"""Sinh configs/labels.json (danh sách nhãn BIO dùng chung cho cả nhóm) từ dữ liệu.

Chỉ cần chạy khi đổi bộ dữ liệu. Với PhoNER_COVID19 file đã được tạo sẵn và commit,
nên bình thường KHÔNG cần chạy lại. Không tự ý sửa tay file JSON: thứ tự nhãn quyết định
id của nhãn, đổi thứ tự sẽ làm hỏng mọi checkpoint đã huấn luyện.

Cách chạy (từ thư mục gốc repo):
    python scripts/make_labels.py
"""
import sys
from pathlib import Path

# Cho phép `from src...` khi chạy script từ thư mục scripts/ (thêm thư mục gốc repo vào sys.path).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.data import LABELS_PATH, SPLITS, bio_spans, load_dataset, save_labels  # noqa: E402


def main() -> None:
    data = load_dataset("word")

    # Lấy loại thực thể từ cả ba tập để chắc chắn không bỏ sót loại nào.
    entity_types = sorted({
        span[0]
        for split in SPLITS
        for _, tags in data[split]
        for span in bio_spans(tags)
    })

    labels = save_labels(entity_types)
    # In bằng tiếng Anh/ASCII để không lỗi trên terminal Windows dùng bảng mã cũ (cp1252).
    print(f"{len(entity_types)} entity types: {entity_types}")
    print(f"{len(labels)} BIO labels written to {LABELS_PATH}")


if __name__ == "__main__":
    main()
