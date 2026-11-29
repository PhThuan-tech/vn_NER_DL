"""Tạo hai bộ mẫu để KIỂM TRA THỦ CÔNG cho phần phân tích lỗi (xem docs/GOI_Y_PHAN_TICH_LOI.md, mục 4).

Chạy từ THƯ MỤC GỐC repo:

    python scripts/audit_samples.py

Ghi hai file Markdown vào `reports/tables/` (bạn đọc và điền cột "Nhóm" bằng tay; lấy mẫu cố định theo seed 0 nên chạy lại ra đúng bộ cũ):

  1. audit_llm_extra.md : 40 thực thể THỪA của Gemini k=5 trên 500 câu test. Với mỗi mẫu, chọn một nhóm:
       (a) sai thật: cụm đó không phải thực thể theo nghĩa thông thường hoặc loại sai rõ ràng;
       (b) hợp lý nhưng trái quy ước chọn lọc của bộ dữ liệu (ví dụ "bác sĩ" là nghề nhưng nhãn gốc không gán);
       (c) nhãn gốc có vẻ thiếu: rõ ràng là thực thể, và các câu tương tự trong train được gán.
  2. audit_hospital.md  : 20 thực thể bắt đầu bằng "Bệnh viện" nhãn LOCATION và 20 nhãn ORGANIZATION trong tập train, để tìm quy tắc phân biệt
     (vai trò chủ thể hành động hay nơi chốn; có động từ hành động liền sau không).
Đây là kiểm tra thủ công của một người trên mẫu nhỏ: khi đưa vào báo cáo phải ghi đúng như vậy, không phải kết luận thống kê.
"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.common.data import bio_spans, load_split                # noqa: E402
from src.common.errors import classify_sentence, render_marked   # noqa: E402
from src.common.predictions import load_predictions              # noqa: E402
from src.common.score import PREDICTIONS_DIR, select_rows, subset_indices   # noqa: E402

OUT_DIR = ROOT / "reports" / "tables"
N_EXTRA, N_HOSPITAL = 40, 20


def extra_sample() -> str:
    rows = select_rows(load_predictions(PREDICTIONS_DIR / "llm-k5-word-seed42_test.jsonl"), subset_indices())
    pool = []
    for r in rows:
        items, _ = classify_sentence(r["gold"], r["pred"])
        for it in items:
            if it.kind == "thừa":
                etype, s, e = it.pred[0]
                pool.append((r, etype, " ".join(r["tokens"][s:e]).replace("_", " ")))
    chosen = random.Random(0).sample(pool, N_EXTRA)
    chosen.sort(key=lambda x: x[0]["idx"])
    lines = [f"# Kiểm tra thủ công: {N_EXTRA} thực thể THỪA của Gemini k=5 (trong {len(pool)} thực thể thừa, 500 câu test)", "",
             "Điền cột **Nhóm** bằng a, b hoặc c (định nghĩa ở đầu `scripts/audit_samples.py`). Ghi chú ngắn nếu phân vân.", "",
             "| STT | Câu (idx) | Cụm thừa | Loại Gemini | Nhãn gốc | Gemini | Nhóm | Ghi chú |", "|---|---|---|---|---|---|---|---|"]
    for n, (r, etype, text) in enumerate(chosen, 1):
        gold = render_marked(r["tokens"], r["gold"]).replace("|", "/")
        pred = render_marked(r["tokens"], r["pred"]).replace("|", "/")
        lines.append(f"| {n} | {r['idx']} | **{text}** | {etype} | {gold} | {pred} | | |")
    lines += ["", "Tổng kết (điền sau): số (a) = __, số (b) = __, số (c) = __ trên 40 mẫu."]
    return "\n".join(lines) + "\n"


def hospital_sample() -> str:
    pools = {"LOCATION": [], "ORGANIZATION": []}
    for i, (tokens, tags) in enumerate(load_split("train", "word")):
        for etype, s, e in bio_spans(tags):
            if tokens[s].lower() == "bệnh_viện" and etype in pools:
                pools[etype].append((i, tokens, tags, s, e))
    lines = ["# Kiểm tra thủ công: thực thể bắt đầu bằng 'Bệnh viện' trong tập train", "",
             f"Mỗi nhãn {N_HOSPITAL} mẫu (trong {len(pools['LOCATION'])} nhãn LOCATION và {len(pools['ORGANIZATION'])} nhãn ORGANIZATION). "
             "Câu hỏi: có quy tắc nào phân biệt hai nhãn không (vai trò chủ thể hành động hay nơi chốn; có động từ hành động liền sau; "
             "có đứng sau 'tại', 'đến', 'ở' không)? Điền cột **Quan sát**.", ""]
    for etype, pool in pools.items():
        lines += [f"## {etype}", "", "| STT | Câu train (idx) | Thực thể | Câu | Quan sát |", "|---|---|---|---|---|"]
        for n, (i, tokens, tags, s, e) in enumerate(sorted(random.Random(0).sample(pool, N_HOSPITAL)), 1):
            ent = " ".join(tokens[s:e]).replace("_", " ")
            lines.append(f"| {n} | {i} | **{ent}** | {render_marked(tokens, tags).replace('|', '/')} | |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in (("audit_llm_extra.md", extra_sample()), ("audit_hospital.md", hospital_sample())):
        (OUT_DIR / name).write_text(content, encoding="utf-8")
        print(f"Đã lưu reports/tables/{name}")


if __name__ == "__main__":
    main()
