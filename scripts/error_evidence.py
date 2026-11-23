"""Bằng chứng số cho phần phân tích lỗi (việc 44): nhãn trong tập train có nhất quán không, mô hình sai ở chuỗi nào.

Chạy từ THƯ MỤC GỐC repo (cần file dự đoán test của bilstm-crf-word, llm-k5-word, llm-k0-word):

    python scripts/error_evidence.py            # in ra màn hình và lưu reports/tables/error_evidence.md

Gồm ba bảng:
  1. Cách gán nhãn của các từ mở đầu tên cơ quan/địa điểm trong tập train (bệnh viện: LOCATION hay ORGANIZATION?).
  2. Tỉ lệ một từ đơn được gán nhãn thực thể trong tập train (ví dụ "bác sĩ" hầu như KHÔNG được gán JOB).
  3. Chuỗi mà mô hình hay đoán thừa, hay bỏ sót, và từ mở đầu/kết thúc bị cắt trong lỗi sai ranh giới "ngắn hơn" (500 câu test).
Số của BiLSTM-CRF là trung bình 3 seed; của Gemini là một lần chạy.
"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.common.data import bio_spans, load_split                 # noqa: E402
from src.common.errors import classify_sentence                    # noqa: E402
from src.common.predictions import load_predictions                # noqa: E402
from src.common.score import PREDICTIONS_DIR, select_rows, subset_indices   # noqa: E402

PREFIX_WORDS = ["bệnh_viện", "trung_tâm", "viện", "sở", "khoa", "bộ", "ubnd", "công_ty", "sân_bay", "trường"]
SINGLE_WORDS = ["bác_sĩ", "việt_nam", "nữ", "nam", "sốt", "ho", "phi_công", "công_an", "bệnh_viện"]
MODELS = {"BiLSTM-CRF": "bilstm-crf-word", "Gemini k=5": "llm-k5-word", "Gemini k=0": "llm-k0-word"}


def text(tokens, start, end) -> str:
    return " ".join(tokens[start:end]).replace("_", " ")


def train_tables() -> list[str]:
    train = load_split("train", "word")
    first_word = {w: Counter() for w in PREFIX_WORDS}
    single = {w: Counter() for w in SINGLE_WORDS}
    for tokens, tags in train:
        spans = bio_spans(tags)
        for etype, s, e in spans:
            w = tokens[s].lower()
            if w in first_word:
                first_word[w][etype] += 1
        by_span = {(s, e): etype for etype, s, e in spans}
        for i, tok in enumerate(tokens):
            w = tok.lower()
            if w in single:
                single[w][by_span.get((i, i + 1), "không gán")] += 1
    out = ["## 1. Thực thể bắt đầu bằng từ sau trong tập train: loại nào?", "",
           "| Từ đầu | Số thực thể | Phân bố loại |", "|---|---|---|"]
    for w, c in sorted(first_word.items(), key=lambda kv: -sum(kv[1].values())):
        total = sum(c.values())
        out.append(f"| {w.replace('_', ' ')} | {total} | " + ", ".join(f"{k} {v} ({v / total:.0%})" for k, v in c.most_common()) + " |")
    out += ["", "## 2. Từ đơn trong tập train: bao nhiêu lần được gán nhãn thực thể?", "",
            "| Từ | Số lần xuất hiện | Được gán (loại, số lần) | Không gán |", "|---|---|---|---|"]
    for w, c in single.items():
        total = sum(c.values())
        labelled = ", ".join(f"{k} {v}" for k, v in c.most_common() if k != "không gán") or "không lần nào"
        out.append(f"| {w.replace('_', ' ')} | {total} | {labelled} | {c['không gán']} ({c['không gán'] / total:.0%}) |")
    return out


def model_tables(top: int = 12) -> list[str]:
    subset = subset_indices()
    out = []
    for label, prefix in MODELS.items():
        files = sorted(PREDICTIONS_DIR.glob(f"{prefix}-seed*_test.jsonl"))
        extra, miss, first_cut, last_cut = Counter(), Counter(), Counter(), Counter()
        for f in files:
            for r in select_rows(load_predictions(f), subset):
                items, _ = classify_sentence(r["gold"], r["pred"])
                for it in items:
                    if it.kind == "thừa":
                        etype, s, e = it.pred[0]
                        extra[(etype, text(r["tokens"], s, e).lower())] += 1
                    elif it.kind == "bỏ sót":
                        etype, s, e = it.gold
                        miss[(etype, text(r["tokens"], s, e).lower())] += 1
                    elif it.kind == "sai biên" and it.direction == "ngắn hơn":
                        _, s, e = it.gold
                        q = it.pred[0]
                        if q[1] > s:
                            first_cut[r["tokens"][s].lower()] += 1
                        if q[2] < e:
                            last_cut[r["tokens"][e - 1].lower()] += 1
        k = len(files)
        fmt = lambda c: ", ".join(f"{('/'.join(key) if isinstance(key, tuple) else key)} ({v / k:.1f})" for key, v in c.most_common(top))
        out += ["", f"### {label} ({k} lần chạy)", "",
                f"- **Đoán thừa nhiều nhất** (loại/chuỗi, số lần): {fmt(extra)}",
                f"- **Bỏ sót nhiều nhất**: {fmt(miss)}",
                f"- **Sai ranh giới 'ngắn hơn': từ đầu bị cắt**: {fmt(first_cut)}",
                f"- **Sai ranh giới 'ngắn hơn': từ cuối bị cắt**: {fmt(last_cut)}"]
    return ["", "## 3. Chuỗi hay sai của từng mô hình (500 câu test)"] + out


def main() -> None:
    lines = ["# Bằng chứng số cho phân tích lỗi", ""] + train_tables() + model_tables()
    content = "\n".join(lines) + "\n"
    path = ROOT / "reports" / "tables" / "error_evidence.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    sys.stdout.buffer.write(content.encode("utf-8"))
    print(f"\nĐã lưu {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
