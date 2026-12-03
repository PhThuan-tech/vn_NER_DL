"""Dữ liệu cho chế độ "ví dụ từ tập test": nhãn gốc, dự đoán đã lưu của từng mô hình, ví dụ chọn sẵn, bảng kết quả.

Mọi thứ đọc từ file đã có (data/, results/predictions/), không chạy lại mô hình, không gọi API.
"""
from dataclasses import dataclass
from pathlib import Path

from src.common.data import load_split
from src.common.predictions import load_predictions
from src.common.score import PREDICTIONS_DIR, mean_std, score_file, subset_indices


@dataclass(frozen=True)
class CachedModel:
    name: str          # tên hiển thị
    run: str           # tên file dự đoán (không kèm _test.jsonl)
    note: str = ""


# Một seed đại diện cho mỗi mô hình (cùng seed với các ví dụ trong phụ lục B của báo cáo).
CACHED_MODELS = [
    CachedModel("BiLSTM-CRF · mức từ", "bilstm-crf-word-seed42", "seed 42"),
    CachedModel("BiLSTM-CRF · mức âm tiết", "bilstm-crf-syllable-seed42", "seed 42"),
    CachedModel("PhoBERT · mức từ", "phobert-word-seed42", "seed 42"),
    CachedModel("XLM-R · mức âm tiết", "xlmr-syllable-seed43", "seed 43, lần chạy duy nhất"),
    CachedModel("Gemini k=5 (few-shot)", "llm-k5-word-seed42", "chỉ có trên 500 câu test cố định"),
    CachedModel("Gemini k=0 (zero-shot)", "llm-k0-word-seed42", "chỉ có trên 500 câu test cố định"),
]

# Ví dụ chọn sẵn: mỗi câu đã được đối chiếu với file dự đoán (xem mô tả).
EXAMPLES = [
    (676, "Mọi mô hình đều đúng (11 thực thể, 6 loại)"),
    (1455, "Gemini đoán thừa nghề nghiệp và số đếm (trái quy ước gán nhãn)"),
    (2600, "Gemini đoán thừa và nhầm loại \"siêu thị\""),
    (241, "Nhầm loại: \"Viện Pasteur\" LOCATION bị đoán ORGANIZATION"),
    (1491, "Nhầm loại bệnh viện ORGANIZATION/LOCATION; XLM-R đúng, các mô hình khác sai"),
    (585, "Sai ranh giới: tên bệnh viện dài bị cắt"),
    (644, "Sai ranh giới chung mọi mô hình: bỏ tiền tố \"BN\""),
    (1292, "Nhãn gốc không có thực thể nào; bốn mô hình đoán bốn kiểu"),
]


class CachedData:
    def __init__(self, predictions_dir: Path = PREDICTIONS_DIR):
        self.gold = load_split("test", "syllable")                 # văn bản và nhãn gốc để hiển thị
        self.subset = set(subset_indices())
        self.rows: dict[str, dict[int, dict] | None] = {}
        self.missing: dict[str, str] = {}
        for m in CACHED_MODELS:
            path = predictions_dir / f"{m.run}_test.jsonl"
            if not path.exists():
                self.rows[m.run] = None
                self.missing[m.run] = f"Không có dự đoán đã lưu: thiếu file {path.name}"
                continue
            self.rows[m.run] = {r["idx"]: r for r in load_predictions(path)}

    def n_sentences(self) -> int:
        return len(self.gold)

    def prediction(self, run: str, idx: int) -> tuple[dict | None, str]:
        """(dòng dự đoán, thông báo nếu không có)."""
        table = self.rows.get(run)
        if table is None:
            return None, self.missing.get(run, "Không có dự đoán cho mô hình này.")
        row = table.get(idx)
        if row is None:
            return None, ("Không có dự đoán cho câu này: Gemini chỉ chạy trên 500 câu test cố định."
                          if run.startswith("llm-") else "Không có dự đoán cho câu này.")
        return row, ""


# ------------------------------------------------------------------ bảng kết quả (tính lại từ file dự đoán)
_FULL = [("BiLSTM-CRF · mức từ", "bilstm-crf-word", [42, 43, 44]), ("BiLSTM-CRF · mức âm tiết", "bilstm-crf-syllable", [42, 43, 44]),
         ("PhoBERT · mức từ", "phobert-word", [42, 43, 44]), ("XLM-R · mức âm tiết", "xlmr-syllable", [43])]
_SUBSET = _FULL + [("Gemini k=5 (few-shot)", "llm-k5-word", [42]), ("Gemini k=0 (zero-shot)", "llm-k0-word", [42])]


def _table(models, subset) -> list[str]:
    lines = ["| Mô hình | Số lần chạy | micro-F1 | macro-F1 |", "|---|---|---|---|"]
    for name, run, seeds in models:
        paths = [PREDICTIONS_DIR / f"{run}-seed{s}_test.jsonl" for s in seeds]
        paths = [p for p in paths if p.exists()]
        if not paths:
            lines.append(f"| {name} | 0 | không có file dự đoán | |")
            continue
        res = [score_file(p, split="test", subset=subset) for p in paths]
        cells = []
        for key in ("micro", "macro"):
            m, s = mean_std([r[key]["f1"] for r in res])
            cells.append(f"{m:.4f} ± {s:.4f}" if s is not None else f"{m:.4f}")
        lines.append(f"| {name} | {len(paths)} | {cells[0]} | {cells[1]} |")
    return lines


def results_markdown() -> str:
    sub = subset_indices()
    return "\n".join([
        "### Toàn bộ tập test (3.000 câu, 11.735 thực thể)",
        "Gemini không có ở bảng này vì chỉ chạy trên 500 câu (giới hạn lượt gọi API).", "",
        *_table(_FULL, None), "",
        f"### {len(sub)} câu test cố định (2.068 thực thể, chọn ngẫu nhiên với seed 42)",
        "Đây là bảng duy nhất so sánh trực tiếp được cả năm hướng trên cùng dữ liệu.", "",
        *_table(_SUBSET, sub), "",
        "F1 mức thực thể (trùng cả ranh giới và loại), tính lại từ các file trong `results/predictions/`. "
        "Nhiều lần chạy: trung bình ± độ lệch chuẩn mẫu. Mỗi mô hình chấm ở mức token của chính nó "
        "(mức từ hoặc mức âm tiết), giống bảng 2 của báo cáo.",
    ])


# ------------------------------------------------------------------ danh sách câu có lỗi
_SHORT = {"bilstm-crf-word-seed42": "BiLSTM từ", "bilstm-crf-syllable-seed42": "BiLSTM âm tiết", "phobert-word-seed42": "PhoBERT",
          "xlmr-syllable-seed43": "XLM-R", "llm-k5-word-seed42": "Gemini k=5", "llm-k0-word-seed42": "Gemini k=0"}


def error_examples(data: CachedData) -> list[tuple[int, str]]:
    """Mọi câu trong 500 câu test cố định mà ít nhất một mô hình sai, kèm số lỗi từng mô hình.

    Các ví dụ chọn sẵn (EXAMPLES) đứng đầu danh sách, còn lại theo chỉ số câu tăng dần.
    """
    from src.demo.render import classify          # tránh vòng import khi render cần cached trong tương lai

    curated = dict(EXAMPLES)
    rest = []
    for idx in sorted(data.subset):
        parts = []
        for m in CACHED_MODELS:
            row, _ = data.prediction(m.run, idx)
            if row is None:
                continue
            ents, missed = classify(row["gold"], row["pred"])
            n = sum(st != "đúng" for _, st in ents) + len(missed)
            if n:
                parts.append(f"{_SHORT[m.run]} {n}")
        if parts and idx not in curated:
            rest.append((idx, "lỗi: " + ", ".join(parts)))
    return list(EXAMPLES) + rest
