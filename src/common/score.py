"""Công cụ chấm điểm DÙNG CHUNG từ file dự đoán: chấm trên 500 câu test cố định và so sánh mức từ với mức âm tiết.

Vì sao cần: mọi mô hình (BiLSTM-CRF, PhoBERT/XLM-R, LLM) lưu dự đoán cùng một định dạng (xem `predictions.py`). LLM chỉ
chạy 500 câu test cố định, còn các mô hình fine-tune dự đoán cả 3000 câu; để so sánh công bằng ta phải chấm TẤT CẢ trên cùng
500 câu đó. Ngoài ra BiLSTM-CRF và PhoBERT chạy mức từ, còn mô hình khác có thể chạy mức âm tiết; muốn so sánh phải đưa về
CÙNG một đơn vị. Cả hai việc đều làm từ file dự đoán, không cần chạy lại mô hình.

Hai việc (hai lệnh con), chạy từ thư mục gốc repo:

  1) Chấm MỘT file dự đoán, có thể chỉ trên 500 câu cố định và/hoặc đổi sang mức âm tiết:

      python -m src.common.score score results/predictions/bilstm-crf-word-seed42_test.jsonl --subset500
      python -m src.common.score score results/predictions/bilstm-crf-word-seed42_test.jsonl --unit syllable

  2) Bảng nhiều mô hình x nhiều seed (trung bình ± độ lệch chuẩn), mọi mô hình chấm trên cùng tập và cùng đơn vị:

      python -m src.common.score table bilstm-crf-word bilstm-crf-syllable llm-k5-word llm-k0-word \\
             --seeds 42 43 44 --split test --subset500 --unit word
      python -m src.common.score table bilstm-crf-word bilstm-crf-syllable --unit syllable --per-type

Quy ước:
- Tên run theo quy ước nhóm: file `results/predictions/<tên>-seed<số>_<val|test>.jsonl`. Mức token của run được suy từ tên
  (có "-syllable" thì là mức âm tiết, còn lại là mức từ).
- `--unit syllable`: dự đoán mức TỪ được đổi sang âm tiết bằng `word_to_syllable_tags` rồi chấm với nhãn âm tiết GỐC
  (không phải nhãn từ đã bung), nên con số bao gồm cả sai lệch do đổi đơn vị (trần điểm khoảng 0,999). Dự đoán mức âm tiết
  không đổi ngược sang mức từ được (một âm tiết có thể nằm giữa từ), nên `--unit word` với run âm tiết sẽ báo lỗi rõ ràng.
- macro-F1 luôn tính trên đủ 10 loại để các mô hình so được với nhau.
- Độ lệch chuẩn là độ lệch chuẩn MẪU (chia n-1); chỉ có một seed thì ghi "-".
"""
import argparse
import json
import statistics
from pathlib import Path

from src.common.alignment import word_to_syllable_tags
from src.common.data import ROOT_DIR, TEST_SUBSET_PATH, load_labels, load_split
from src.common.metrics import compute_f1, format_report
from src.common.predictions import load_predictions

PREDICTIONS_DIR = ROOT_DIR / "results" / "predictions"


def entity_types() -> list[str]:
    label_list, _, _ = load_labels()
    return sorted({lab[2:] for lab in label_list if lab != "O"})


def subset_indices(path: Path = TEST_SUBSET_PATH) -> list[int]:
    """Chỉ số (trong cả tập test 3000 câu) của 500 câu test cố định."""
    with open(path, encoding="utf-8") as f:
        return list(json.load(f)["indices"])


def infer_level(run_name: str) -> str:
    """Mức token của một run suy từ tên: có "syllable" -> "syllable", còn lại "word"."""
    return "syllable" if "syllable" in run_name else "word"


def select_rows(rows: list[dict], indices: list[int] | None) -> list[dict]:
    """Giữ các câu có `idx` thuộc `indices` (theo thứ tự của `indices`). None = giữ tất cả, theo thứ tự `idx`."""
    by_idx = {r["idx"]: r for r in rows}
    if indices is None:
        return [by_idx[i] for i in sorted(by_idx)]
    missing = [i for i in indices if i not in by_idx]
    if missing:
        raise ValueError(f"File dự đoán thiếu {len(missing)} câu của tập con (ví dụ idx={missing[:5]}). "
                         f"Chỉ chấm được khi dự đoán đủ mọi câu cần so sánh.")
    return [by_idx[i] for i in indices]


def to_syllable_rows(rows: list[dict], split: str) -> list[dict]:
    """Đổi dòng dự đoán mức TỪ sang mức ÂM TIẾT: tokens/pred theo âm tiết, gold lấy từ nhãn âm tiết GỐC."""
    syllable = load_split(split, "syllable")
    out = []
    for r in rows:
        syl_tokens, syl_gold = syllable[r["idx"]]
        out.append({"idx": r["idx"], "tokens": syl_tokens, "gold": syl_gold,
                    "pred": word_to_syllable_tags(r["tokens"], r["pred"], syl_tokens)})
    return out


def score_rows(rows: list[dict]) -> dict:
    """Chấm F1 mức thực thể (micro, macro đủ 10 loại, theo loại) từ các dòng dự đoán."""
    return compute_f1([r["gold"] for r in rows], [r["pred"] for r in rows], entity_types=entity_types())


def score_file(path: str | Path, *, split: str = "test", subset: list[int] | None = None, unit: str | None = None) -> dict:
    """Chấm một file dự đoán. `unit`: None = giữ mức token của run; "word"/"syllable" = đổi sang đơn vị đó."""
    path = Path(path)
    rows = select_rows(load_predictions(path), subset)
    level = infer_level(path.name)
    if unit is not None and unit != level:
        if level == "syllable":
            raise ValueError(f"{path.name} là mức âm tiết; không đổi ngược sang mức từ được (một âm tiết có thể nằm giữa từ). "
                             f"Dùng --unit syllable để so sánh.")
        rows = to_syllable_rows(rows, split)
    return score_rows(rows)


def mean_std(values: list[float]) -> tuple[float, float | None]:
    """Trung bình và độ lệch chuẩn mẫu (None khi chỉ có một giá trị)."""
    return statistics.mean(values), (statistics.stdev(values) if len(values) >= 2 else None)


def _fmt(mean: float, std: float | None) -> str:
    return f"{mean:.4f} ± {std:.4f}" if std is not None else f"{mean:.4f} (1 seed)"


def build_table(runs: list[str], *, seeds: list[int], split: str = "test", subset: list[int] | None = None,
                unit: str | None = None, per_type: bool = False, predictions_dir: Path = PREDICTIONS_DIR) -> str:
    """Bảng Markdown: mỗi hàng một mô hình, trung bình ± độ lệch chuẩn qua các seed có file dự đoán.

    Mô hình thiếu một số seed vẫn được chấm trên các seed có (cột "Số seed" ghi rõ); không có seed nào thì báo thiếu.
    """
    rows_md, per_type_rows, notes = [], {}, []
    for run in runs:
        results, found = [], []
        for seed in seeds:
            path = predictions_dir / f"{run}-seed{seed}_{split}.jsonl"
            if path.exists():
                results.append(score_file(path, split="dev" if split == "val" else split, subset=subset, unit=unit))
                found.append(seed)
        if not results:
            notes.append(f"- {run}: không có file dự đoán nào cho seed {seeds} ({split})")
            continue
        micro, macro = (mean_std([r[k]["f1"] for r in results]) for k in ("micro", "macro"))
        rows_md.append(f"| {run} | {len(found)} | {_fmt(*micro)} | {_fmt(*macro)} |")
        per_type_rows[run] = {t: mean_std([r["per_type"][t]["f1"] for r in results])[0] for t in results[0]["per_type"]}
        if len(found) < len(seeds):
            notes.append(f"- {run}: chỉ có seed {found} (thiếu {sorted(set(seeds) - set(found))})")

    scope = "500 câu test cố định" if subset is not None else f"toàn bộ tập {split}"
    unit_txt = f", đơn vị: {unit}" if unit else ""
    lines = [f"F1 mức thực thể ({scope}{unit_txt}); trung bình ± độ lệch chuẩn mẫu qua các seed.", "",
             "| Mô hình | Số seed | micro-F1 | macro-F1 |", "|---|---|---|---|", *rows_md]
    if per_type and per_type_rows:
        types = entity_types()
        lines += ["", "F1 theo loại (trung bình qua các seed):", "",
                  "| Mô hình | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
        lines += [f"| {run} | " + " | ".join(f"{vals[t]:.3f}" for t in types) + " |" for run, vals in per_type_rows.items()]
    if notes:
        lines += ["", "Ghi chú:", *notes]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Chấm dự đoán trên 500 câu cố định và so sánh mức từ với mức âm tiết")
    sub = p.add_subparsers(dest="cmd", required=True)

    one = sub.add_parser("score", help="chấm một file dự đoán")
    one.add_argument("pred", help="đường dẫn file .jsonl")
    one.add_argument("--split", default="test", choices=["val", "test"])
    one.add_argument("--subset500", action="store_true", help="chỉ chấm 500 câu test cố định (cần --split test)")
    one.add_argument("--unit", choices=["word", "syllable"], default=None, help="đổi về đơn vị này trước khi chấm")

    tab = sub.add_parser("table", help="bảng nhiều mô hình x nhiều seed")
    tab.add_argument("runs", nargs="+", help="tên run không kèm -seed, ví dụ bilstm-crf-word llm-k5-word")
    tab.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    tab.add_argument("--split", default="test", choices=["val", "test"])
    tab.add_argument("--subset500", action="store_true")
    tab.add_argument("--unit", choices=["word", "syllable"], default=None)
    tab.add_argument("--per-type", action="store_true", help="thêm bảng F1 theo loại")
    tab.add_argument("--out", default=None, help="ghi bảng vào file Markdown này (ví dụ reports/tables/test500.md)")
    args = p.parse_args()

    if getattr(args, "subset500", False) and args.split != "test":
        raise SystemExit("--subset500 chỉ dùng với --split test (500 câu cố định nằm trong tập test).")
    subset = subset_indices() if args.subset500 else None
    # Tên tập trong file dự đoán: val -> "val", test -> "test"; dữ liệu gốc gọi val là "dev".
    data_split = "dev" if args.split == "val" else "test"

    try:
        if args.cmd == "score":
            print(format_report(score_file(args.pred, split=data_split, subset=subset, unit=args.unit)))
            return
        text = build_table(args.runs, seeds=args.seeds, split=args.split, subset=subset, unit=args.unit,
                           per_type=args.per_type)
    except ValueError as e:      # lỗi dùng sai (thiếu câu, đổi ngược âm tiết -> từ...): in gọn, không in traceback
        raise SystemExit(f"Lỗi: {e}")
    else:
        print(text)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text + "\n", encoding="utf-8")
            print(f"\nĐã ghi: {args.out}")


if __name__ == "__main__":
    main()
