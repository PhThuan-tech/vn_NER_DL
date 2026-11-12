"""Lưu / đọc dự đoán của mô hình theo MỘT định dạng chung cho cả nhóm.

Vì sao cần: Nam phân tích lỗi (sai biên, nhầm loại...) cho cả BiLSTM-CRF, PhoBERT/XLM-R và LLM.
Nếu mỗi người lưu một kiểu thì phải đọc code của nhau; còn nếu ai cũng gọi `save_predictions(...)`
thì một script phân tích chạy được cho mọi mô hình.

Định dạng: JSON Lines (.jsonl), MỖI DÒNG LÀ MỘT CÂU, theo đúng thứ tự câu trong file dữ liệu:

    {"idx": 0, "tokens": ["Bộ", "Y_tế", ...], "gold": ["B-ORGANIZATION", ...], "pred": ["B-ORGANIZATION", ...]}

- `tokens`/`gold`/`pred` ở CÙNG mức token mà mô hình xử lý (word hoặc syllable).
- `idx` là chỉ số câu trong tập đó (0 .. n-1). Với 500 câu test cố định của phần LLM, `idx` là chỉ số
  trong CẢ tập test (3000 câu), không phải thứ tự trong tập con.
- Dòng đầu tiên KHÔNG có metadata; thông tin về lần chạy (mô hình, seed...) ghi trong TÊN FILE và trên W&B.

Quy ước tên file (thư mục `results/predictions/`, đã gitignore vì nhiều file):

    results/predictions/<tên_run>_<split>.jsonl      ví dụ: bilstm-crf-word-seed42_val.jsonl

Cách dùng:

    from src.common.predictions import save_predictions, load_predictions

    # sentences: list[(tokens, gold_tags)] của tập val/test;  pred_tags: list[list[str]] cùng thứ tự
    save_predictions("results/predictions/bilstm-crf-word-seed42_val.jsonl", sentences, pred_tags)

    rows = load_predictions("results/predictions/bilstm-crf-word-seed42_val.jsonl")
    # rows[0] == {"idx": 0, "tokens": [...], "gold": [...], "pred": [...]}
"""
import json
from pathlib import Path

from src.common.data import Sentence


def save_predictions(
    path: str | Path,
    sentences: list[Sentence],
    pred_tags: list[list[str]],
    indices: list[int] | None = None,
) -> None:
    """Ghi dự đoán ra file .jsonl (xem định dạng ở đầu file).

    Args:
        path: đường dẫn file; thư mục cha được tạo nếu chưa có.
        sentences: danh sách (tokens, gold_tags) của các câu đã dự đoán.
        pred_tags: nhãn dự đoán, cùng số câu và cùng độ dài từng câu với `sentences`.
        indices: chỉ số câu trong tập gốc (mặc định 0..n-1). Truyền vào khi chỉ dự đoán một
            tập con, ví dụ 500 câu test cố định: truyền đúng danh sách chỉ số của tập con đó.
    """
    if len(sentences) != len(pred_tags):
        raise ValueError(f"Số câu không khớp: sentences={len(sentences)}, pred_tags={len(pred_tags)}")
    if indices is None:
        indices = list(range(len(sentences)))
    if len(indices) != len(sentences):
        raise ValueError(f"indices ({len(indices)}) phải cùng số lượng với sentences ({len(sentences)})")

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for idx, (tokens, gold), pred in zip(indices, sentences, pred_tags):
            if not (len(tokens) == len(gold) == len(pred)):
                raise ValueError(f"Câu idx={idx}: độ dài tokens/gold/pred không khớp "
                                 f"({len(tokens)}/{len(gold)}/{len(pred)})")
            f.write(json.dumps({"idx": idx, "tokens": tokens, "gold": gold, "pred": pred},
                               ensure_ascii=False) + "\n")


def load_predictions(path: str | Path) -> list[dict]:
    """Đọc file .jsonl do save_predictions ghi; trả về list các dict {idx, tokens, gold, pred}."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows
