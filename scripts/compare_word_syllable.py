"""So sánh BiLSTM-CRF mức từ với mức âm tiết trên CÙNG đơn vị (việc 41, đầu ra 4).

Chạy từ THƯ MỤC GỐC repo (cần file dự đoán val/test của bilstm-crf-word và bilstm-crf-syllable, và `results/figures_data/wandb_runs.json`
nếu muốn bảng chi phí; chạy `python scripts/make_figures.py fetch` trước):

    python scripts/compare_word_syllable.py

Ghi `reports/tables/word_vs_syllable.md` gồm:
  1. F1 trên val, test 3000 câu, 500 câu test: ĐỔI dự đoán mức từ sang âm tiết (`word_to_syllable_tags`) rồi chấm với nhãn âm tiết gốc.
     Không so điểm của hai mức token trực tiếp vì tập token khác nhau (một thực thể mức từ có thể ứng với nhiều token âm tiết).
  2. Điểm từng seed trên test, và F1 theo loại.
  3. Khoảng tin cậy 95% của chênh lệch micro-F1 (từ trừ âm tiết) bằng bootstrap ghép cặp theo câu (1000 lần lấy mẫu lại,
     các seed dùng chung lần lấy mẫu rồi lấy trung bình chênh lệch qua seed).
  4. Chi phí: số tham số, số epoch, epoch tốt nhất, giây mỗi epoch.
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                                    # noqa: E402

from src.common.data import bio_spans                                 # noqa: E402
from src.common.predictions import load_predictions                   # noqa: E402
from src.common.score import (PREDICTIONS_DIR, build_table, score_file, select_rows, subset_indices,   # noqa: E402
                              to_syllable_rows)

SEEDS = [42, 43, 44]
WORD, SYL = "bilstm-crf-word", "bilstm-crf-syllable"
BOOTSTRAP_ROUNDS = 1000
WANDB_FILE = ROOT / "results" / "figures_data" / "wandb_runs.json"


def sentence_counts(rows: list[dict]) -> np.ndarray:
    """(số câu, 3): tp, fp, fn mức thực thể của từng câu."""
    out = np.zeros((len(rows), 3))
    for i, r in enumerate(rows):
        gold, pred = set(bio_spans(r["gold"])), set(bio_spans(r["pred"]))
        out[i] = (len(gold & pred), len(pred - gold), len(gold - pred))
    return out


def micro_f1(counts: np.ndarray) -> np.ndarray:
    """counts (..., 3) đã cộng theo câu -> micro-F1."""
    tp, fp, fn = counts[..., 0], counts[..., 1], counts[..., 2]
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def paired_bootstrap() -> tuple[float, float, float]:
    """(chênh lệch trung bình, cận dưới 95%, cận trên 95%) của micro-F1 (từ - âm tiết) trên test 3000 câu, mức âm tiết."""
    from src.common.data import load_split
    word_counts, syl_counts = [], []
    for seed in SEEDS:
        w_rows = to_syllable_rows(select_rows(load_predictions(PREDICTIONS_DIR / f"{WORD}-seed{seed}_test.jsonl"), None), "test")
        s_rows = select_rows(load_predictions(PREDICTIONS_DIR / f"{SYL}-seed{seed}_test.jsonl"), None)
        word_counts.append(sentence_counts(w_rows))
        syl_counts.append(sentence_counts(s_rows))
    n = len(word_counts[0])
    rng = np.random.default_rng(0)
    diffs = np.zeros(BOOTSTRAP_ROUNDS)
    for b in range(BOOTSTRAP_ROUNDS):
        idx = rng.integers(0, n, n)
        diffs[b] = np.mean([micro_f1(w[idx].sum(axis=0)) - micro_f1(s[idx].sum(axis=0)) for w, s in zip(word_counts, syl_counts)])
    observed = np.mean([micro_f1(w.sum(axis=0)) - micro_f1(s.sum(axis=0)) for w, s in zip(word_counts, syl_counts)])
    return float(observed), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def per_seed_table() -> list[str]:
    lines = ["| Seed | từ (đổi sang âm tiết) | âm tiết | chênh lệch |", "|---|---|---|---|"]
    gaps = []
    for seed in SEEDS:
        w = score_file(PREDICTIONS_DIR / f"{WORD}-seed{seed}_test.jsonl", split="test", unit="syllable")["micro"]["f1"]
        s = score_file(PREDICTIONS_DIR / f"{SYL}-seed{seed}_test.jsonl", split="test", unit="syllable")["micro"]["f1"]
        gaps.append(w - s)
        lines.append(f"| {seed} | {w:.4f} | {s:.4f} | {w - s:+.4f} |")
    lines.append(f"| trung bình | | | {statistics.mean(gaps):+.4f} |")
    return lines


def cost_table() -> list[str]:
    if not WANDB_FILE.exists():
        return ["(chưa có `results/figures_data/wandb_runs.json`; chạy `python scripts/make_figures.py fetch`)"]
    runs = [r for r in json.loads(WANDB_FILE.read_text(encoding="utf-8")) if "final" in r["tags"]]
    lines = ["| Mô hình | Số tham số | Epoch chạy (trung bình) | Epoch tốt nhất (trung bình) | Giây mỗi epoch (trung bình) |", "|---|---|---|---|---|"]
    for name in (WORD, SYL):
        group = [r for r in runs if r["name"].rsplit("-seed", 1)[0] == name]
        if not group:
            continue
        s = [r["summary"] for r in group]
        mean = lambda key: statistics.mean(x[key] for x in s)
        lines.append(f"| {name} ({len(group)} seed) | {s[0]['n_params']:,} | {mean('epochs_run'):.1f} | {mean('best_epoch'):.1f} | "
                     f"{mean('mean_epoch_time_s'):.1f} |")
    return lines


def main() -> None:
    parts = ["# BiLSTM-CRF: mức từ so với mức âm tiết, trên cùng đơn vị (âm tiết)", "",
             "Dự đoán mức từ được đổi sang âm tiết rồi chấm với nhãn âm tiết gốc. Trung bình ± độ lệch chuẩn mẫu qua 3 seed.", ""]
    for title, split, subset in (("Val (2000 câu)", "val", None), ("Test (3000 câu)", "test", None),
                                 ("500 câu test cố định", "test", subset_indices())):
        parts += [f"## {title}", "", build_table([WORD, SYL], seeds=SEEDS, split=split, subset=subset, unit="syllable"), ""]
    parts += ["## Điểm từng seed trên test (micro-F1, 3000 câu)", "", *per_seed_table(), ""]
    parts += ["## F1 theo loại trên test (3000 câu, đơn vị âm tiết)", "",
              build_table([WORD, SYL], seeds=SEEDS, split="test", unit="syllable", per_type=True).split("\n\n", 1)[1], ""]
    d, lo, hi = paired_bootstrap()
    parts += ["## Chênh lệch có chắc không? (bootstrap ghép cặp theo câu)", "",
              f"Chênh lệch micro-F1 (từ trừ âm tiết) trên test: **{d:+.4f}**, khoảng tin cậy 95%: [{lo:+.4f}, {hi:+.4f}] "
              f"({BOOTSTRAP_ROUNDS} lần lấy mẫu lại 3000 câu; mỗi lần lấy trung bình qua 3 seed). "
              + ("Khoảng **không chứa 0**: chênh lệch có ý nghĩa theo nghĩa lấy mẫu lại câu test, nhưng rất nhỏ."
                 if lo > 0 or hi < 0 else "Khoảng **chứa 0**: chưa phân biệt được hai mức."),
              "", "Lưu ý: bootstrap chỉ phản ánh độ biến thiên do chọn câu test, **không** gồm độ biến thiên do seed khởi tạo; "
              "với 3 seed, điểm từng seed ở bảng trên mới cho thấy độ biến thiên đó.", ""]
    parts += ["## Chi phí", "", *cost_table(), ""]
    out = ROOT / "reports" / "tables" / "word_vs_syllable.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(parts)
    out.write_text(content, encoding="utf-8")
    sys.stdout.buffer.write(content.encode("utf-8"))
    print(f"\nĐã lưu {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
