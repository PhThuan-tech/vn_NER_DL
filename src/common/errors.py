"""Phân tích lỗi DÙNG CHUNG từ file dự đoán: đúng / sai biên / nhầm loại / bỏ sót / thừa, cặp nhầm lẫn, ví dụ minh hoạ.

Vì sao cần: F1 chỉ cho một con số; báo cáo cần biết mô hình SAI KIỂU GÌ (bỏ sót hay đưa thừa? sai ranh giới hay nhầm
loại?). Ví dụ pilot LLM cho thấy LLM bắt đủ thực thể nhưng đưa thừa nhiều, còn BiLSTM-CRF thì ngược lại. Công cụ này
làm việc đó cho mọi mô hình từ file dự đoán (cùng định dạng chung), nên so sánh được cả ba hướng bằng một định nghĩa.

ĐỊNH NGHĨA (mỗi thực thể GỐC được xếp đúng một loại; mỗi thực thể DỰ ĐOÁN không liên quan tới thực thể gốc nào là "thừa"):

  đúng       dự đoán trùng cả ranh giới lẫn loại với thực thể gốc
  nhầm loại  có dự đoán TRÙNG ranh giới nhưng KHÁC loại (ví dụ gốc LOCATION, đoán ORGANIZATION)
  sai biên   có dự đoán CHỒNG LẤN thực thể gốc nhưng khác ranh giới; ghi thêm hướng sai:
               "ngắn hơn" (dự đoán nằm gọn trong thực thể gốc), "dài hơn" (dự đoán trùm cả thực thể gốc),
               "lệch" (chồng lấn một phần), "tách" (thực thể gốc bị chia thành nhiều dự đoán)
  bỏ sót     không có dự đoán nào chồng lấn thực thể gốc
  thừa       thực thể dự đoán không chồng lấn thực thể gốc nào

Hệ thức kiểm tra (có trong test): số "đúng" = TP của compute_f1; sai biên + nhầm loại + bỏ sót = FN; và
thừa + (số dự đoán sai có chồng lấn) = FP. Nghĩa là công cụ này khớp với điểm F1 chứ không đếm theo cách riêng.

Cách dùng (từ thư mục gốc repo):

    python -m src.common.errors bilstm-crf-word llm-k5-word --subset500 --examples 3
    python -m src.common.errors bilstm-crf-word bilstm-crf-syllable --seeds 42 43 44 --unit syllable
    python -m src.common.errors results/predictions/llm-k5-word-seed42_test.jsonl --out reports/tables/errors_llm.md

- Đối số là tên run không kèm `-seed` (lấy `results/predictions/<tên>-seed<số>_<split>.jsonl`, trung bình đếm lỗi qua các seed
  có file) hoặc đường dẫn một file .jsonl.
- `--subset500`, `--unit syllable`: như `src.common.score` (cùng 500 câu test cố định; đổi mức từ sang âm tiết).
- Ví dụ minh hoạ lấy từ mô hình ĐẦU TIÊN (seed đầu tiên), ưu tiên câu ngắn và đa dạng loại lỗi.
"""
import argparse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from src.common.data import bio_spans
from src.common.predictions import load_predictions
from src.common.score import (PREDICTIONS_DIR, infer_level, select_rows, subset_indices, to_syllable_rows)

KINDS = ("đúng", "sai biên", "nhầm loại", "bỏ sót", "thừa")
ERROR_KINDS = KINDS[1:]
BOUNDARY_DIRECTIONS = ("ngắn hơn", "dài hơn", "lệch", "tách")

Span = tuple[str, int, int]     # (loại, vị trí bắt đầu, vị trí kết thúc không gồm), như bio_spans


@dataclass
class ErrorItem:
    kind: str                                   # một trong KINDS
    gold: Span | None                           # thực thể gốc (None với "thừa")
    pred: list[Span] = field(default_factory=list)   # dự đoán liên quan (với "thừa": chính dự đoán thừa)
    direction: str = ""                         # chỉ với "sai biên": một trong BOUNDARY_DIRECTIONS
    same_type: bool | None = None               # chỉ với "sai biên": dự đoán có cùng loại với thực thể gốc không


def _overlaps(a: Span, b: Span) -> bool:
    return a[1] < b[2] and b[1] < a[2]


def classify_sentence(gold_tags: list[str], pred_tags: list[str]) -> tuple[list[ErrorItem], int]:
    """Xếp loại từng thực thể của một câu.

    Returns:
        (items, n_pred_wrong_overlap): các ErrorItem, và số thực thể dự đoán SAI nhưng có chồng lấn thực thể gốc
        (chúng không thành mục "thừa" vì đã gắn với lỗi "sai biên"/"nhầm loại" của thực thể gốc).
    """
    gold, pred = bio_spans(gold_tags), bio_spans(pred_tags)
    pred_set, gold_set = set(pred), set(gold)
    items: list[ErrorItem] = []
    for g in gold:
        if g in pred_set:
            items.append(ErrorItem("đúng", g, [g]))
            continue
        overlapping = [q for q in pred if _overlaps(g, q)]
        if not overlapping:
            items.append(ErrorItem("bỏ sót", g))
            continue
        same_boundary = [q for q in overlapping if q[1] == g[1] and q[2] == g[2]]
        if same_boundary:
            items.append(ErrorItem("nhầm loại", g, same_boundary))
            continue
        if len(overlapping) > 1:
            direction = "tách"
        else:
            q = overlapping[0]
            direction = "ngắn hơn" if q[1] >= g[1] and q[2] <= g[2] else ("dài hơn" if q[1] <= g[1] and q[2] >= g[2] else "lệch")
        items.append(ErrorItem("sai biên", g, overlapping, direction, all(q[0] == g[0] for q in overlapping)))

    wrong_overlap = 0
    for q in pred:
        if q in gold_set:
            continue
        if any(_overlaps(q, g) for g in gold):
            wrong_overlap += 1
        else:
            items.append(ErrorItem("thừa", None, [q]))
    return items, wrong_overlap


@dataclass
class Summary:
    """Thống kê lỗi của một tập câu (số đếm có thể là số thực khi đã lấy trung bình qua seed)."""
    n_sentences: int = 0
    n_gold: float = 0
    n_pred: float = 0
    kinds: Counter = field(default_factory=Counter)             # theo KINDS
    per_gold_type: dict = field(default_factory=dict)           # loại -> Counter(đúng, sai biên, nhầm loại, bỏ sót)
    extra_by_type: Counter = field(default_factory=Counter)     # loại của thực thể thừa
    confusions: Counter = field(default_factory=Counter)        # (loại gốc, loại đoán) của "nhầm loại"
    boundary: Counter = field(default_factory=Counter)          # hướng của "sai biên"
    boundary_cross_type: float = 0                              # sai biên mà dự đoán còn KHÁC loại
    n_pred_wrong_overlap: float = 0


def analyze(rows: list[dict]) -> Summary:
    """Thống kê lỗi cho các dòng dự đoán (dict có `gold`, `pred`)."""
    s = Summary(n_sentences=len(rows))
    for r in rows:
        items, wrong_overlap = classify_sentence(r["gold"], r["pred"])
        s.n_gold += len(bio_spans(r["gold"]))
        s.n_pred += len(bio_spans(r["pred"]))
        s.n_pred_wrong_overlap += wrong_overlap
        for it in items:
            s.kinds[it.kind] += 1
            if it.kind == "thừa":
                s.extra_by_type[it.pred[0][0]] += 1
                continue
            s.per_gold_type.setdefault(it.gold[0], Counter())[it.kind] += 1
            if it.kind == "nhầm loại":
                s.confusions[(it.gold[0], it.pred[0][0])] += 1
            elif it.kind == "sai biên":
                s.boundary[it.direction] += 1
                s.boundary_cross_type += 0 if it.same_type else 1
    return s


def average(summaries: list[Summary]) -> Summary:
    """Trung bình các thống kê qua nhiều seed (số đếm thành số thực)."""
    n = len(summaries)
    out = Summary(n_sentences=summaries[0].n_sentences)
    for key in ("n_gold", "n_pred", "boundary_cross_type", "n_pred_wrong_overlap"):
        setattr(out, key, sum(getattr(s, key) for s in summaries) / n)
    for key in ("kinds", "extra_by_type", "confusions", "boundary"):
        total = Counter()
        for s in summaries:
            total.update(getattr(s, key))
        setattr(out, key, Counter({k: v / n for k, v in total.items()}))
    types = {t for s in summaries for t in s.per_gold_type}
    for t in types:
        total = Counter()
        for s in summaries:
            total.update(s.per_gold_type.get(t, Counter()))
        out.per_gold_type[t] = Counter({k: v / n for k, v in total.items()})
    return out


# ======================================================================================
# Ví dụ minh hoạ
# ======================================================================================
def render_marked(tokens: list[str], tags: list[str]) -> str:
    """Câu với thực thể đánh dấu: `... [Bệnh viện Chợ Rẫy]<LOCATION> ...` (bỏ dấu "_" cho dễ đọc)."""
    spans = {s: (t, e) for t, s, e in bio_spans(tags)}
    out, i = [], 0
    while i < len(tokens):
        if i in spans:
            etype, end = spans[i]
            out.append("[" + " ".join(w.replace("_", " ") for w in tokens[i:end]) + f"]<{etype}>")
            i = end
        else:
            out.append(tokens[i].replace("_", " "))
            i += 1
    return " ".join(out)


def pick_examples(rows: list[dict], per_kind: int = 3, max_tokens: int = 40) -> list[dict]:
    """Chọn ví dụ minh hoạ mỗi loại lỗi: câu ngắn, ưu tiên đa dạng (khác loại thực thể hoặc cặp nhầm lẫn).

    Xác định: cùng đầu vào cho cùng đầu ra. Trả về list dict {kind, idx, key, tokens, gold, pred}.
    """
    candidates: dict[str, list[tuple]] = {k: [] for k in ERROR_KINDS}
    for r in rows:
        if len(r["tokens"]) > max_tokens:
            continue
        items, _ = classify_sentence(r["gold"], r["pred"])
        seen_kinds = set()
        for it in items:
            if it.kind in ERROR_KINDS and it.kind not in seen_kinds:
                seen_kinds.add(it.kind)
                if it.kind == "nhầm loại":
                    key = f"{it.gold[0]}->{it.pred[0][0]}"
                elif it.kind == "thừa":
                    key = it.pred[0][0]
                else:
                    key = it.gold[0] + (f"/{it.direction}" if it.kind == "sai biên" else "")
                candidates[it.kind].append((len(r["tokens"]), r["idx"], key, r))
    chosen = []
    for kind in ERROR_KINDS:
        pool = sorted(candidates[kind], key=lambda c: (c[0], c[1]))
        picked, used_keys = [], set()
        for c in pool:                           # lượt 1: mỗi khoá khác nhau một câu
            if len(picked) < per_kind and c[2] not in used_keys:
                picked.append(c)
                used_keys.add(c[2])
        for c in pool:                           # lượt 2: bù cho đủ số lượng nếu thiếu khoá khác nhau
            if len(picked) < per_kind and c not in picked:
                picked.append(c)
        chosen += [{"kind": kind, "idx": c[1], "key": c[2], "tokens": c[3]["tokens"], "gold": c[3]["gold"],
                    "pred": c[3]["pred"]} for c in picked]
    return chosen


# ======================================================================================
# Báo cáo Markdown
# ======================================================================================
def _n(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.1f}"


def format_markdown(named: dict[str, Summary], example_rows: dict | None = None, scope: str = "") -> str:
    """Báo cáo Markdown: cơ cấu lỗi, theo loại, cặp nhầm lẫn, hướng sai biên, ví dụ."""
    lines = [f"# Phân tích lỗi {scope}".rstrip(), "",
             "Định nghĩa: đúng (trùng ranh giới và loại); nhầm loại (trùng ranh giới, khác loại); sai biên (chồng lấn, "
             "khác ranh giới); bỏ sót (thực thể gốc không có dự đoán chồng lấn); thừa (dự đoán không chồng lấn thực thể gốc nào). "
             "Số đếm theo thực thể; nhiều seed thì lấy trung bình.", "",
             "## 1. Cơ cấu lỗi", "",
             "| Mô hình | Thực thể gốc | Đúng | Sai biên | Nhầm loại | Bỏ sót | Thừa |", "|---|---|---|---|---|---|---|"]
    for name, s in named.items():
        lines.append(f"| {name} | {_n(s.n_gold)} | " + " | ".join(_n(s.kinds[k]) for k in KINDS) + " |")
    lines += ["", "Tỉ lệ theo thực thể gốc (đúng, sai biên, nhầm loại, bỏ sót); thừa tính theo số thực thể dự đoán:", "",
              "| Mô hình | Đúng | Sai biên | Nhầm loại | Bỏ sót | Thừa / số dự đoán |", "|---|---|---|---|---|---|"]
    for name, s in named.items():
        gold = max(s.n_gold, 1)
        lines.append(f"| {name} | " + " | ".join(f"{s.kinds[k] / gold:.1%}" for k in KINDS[:4])
                     + f" | {s.kinds['thừa'] / max(s.n_pred, 1):.1%} |")

    lines += ["", "## 2. Theo loại thực thể gốc (đúng / sai biên / nhầm loại / bỏ sót) và số thực thể thừa", ""]
    for name, s in named.items():
        lines += [f"**{name}**", "", "| Loại | Đúng | Sai biên | Nhầm loại | Bỏ sót | Thừa |", "|---|---|---|---|---|---|"]
        for t in sorted(set(s.per_gold_type) | set(s.extra_by_type)):
            c = s.per_gold_type.get(t, Counter())
            lines.append(f"| {t} | " + " | ".join(_n(c[k]) for k in KINDS[:4]) + f" | {_n(s.extra_by_type[t])} |")
        lines.append("")

    lines += ["## 3. Cặp nhầm loại hàng đầu (loại gốc -> loại dự đoán, cùng ranh giới)", ""]
    for name, s in named.items():
        top = s.confusions.most_common(5)
        lines.append(f"- **{name}**: " + (", ".join(f"{g}→{p} ({_n(v)})" for (g, p), v in top) if top else "không có"))
    lines += ["", "## 4. Hướng sai ranh giới", "", "| Mô hình | " + " | ".join(BOUNDARY_DIRECTIONS) + " | còn khác loại |",
              "|---|" + "---|" * (len(BOUNDARY_DIRECTIONS) + 1)]
    for name, s in named.items():
        lines.append(f"| {name} | " + " | ".join(_n(s.boundary[d]) for d in BOUNDARY_DIRECTIONS) + f" | {_n(s.boundary_cross_type)} |")

    if example_rows:
        lines += ["", f"## 5. Ví dụ minh hoạ ({example_rows['name']})", ""]
        for kind in ERROR_KINDS:
            group = [e for e in example_rows["examples"] if e["kind"] == kind]
            if not group:
                continue
            lines += [f"**{kind}**", ""]
            for e in group:
                lines += [f"- idx {e['idx']} ({e['key']})",
                          f"  - Gốc: {render_marked(e['tokens'], e['gold'])}",
                          f"  - Đoán: {render_marked(e['tokens'], e['pred'])}"]
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ======================================================================================
# Dòng lệnh
# ======================================================================================
def _paths_for(arg: str, split: str, seeds: list[int]) -> list[Path]:
    if arg.endswith(".jsonl"):
        return [Path(arg)]
    paths = [PREDICTIONS_DIR / f"{arg}-seed{s}_{split}.jsonl" for s in seeds]
    found = [p for p in paths if p.exists()]
    if not found:
        raise ValueError(f"Không có file dự đoán nào cho {arg} (seed {seeds}, {split}) trong {PREDICTIONS_DIR}")
    return found


def _rows_for(path: Path, split: str, subset: list[int] | None, unit: str | None) -> list[dict]:
    rows = select_rows(load_predictions(path), subset)
    level = infer_level(path.name)
    if unit is not None and unit != level:
        if level == "syllable":
            raise ValueError(f"{path.name} là mức âm tiết; không đổi ngược sang mức từ được. Dùng --unit syllable.")
        rows = to_syllable_rows(rows, "dev" if split == "val" else split)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Phân tích lỗi từ file dự đoán (đúng / sai biên / nhầm loại / bỏ sót / thừa)")
    p.add_argument("runs", nargs="+", help="tên run không kèm -seed (ví dụ bilstm-crf-word) hoặc đường dẫn file .jsonl")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--subset500", action="store_true", help="chỉ 500 câu test cố định (cần --split test)")
    p.add_argument("--unit", choices=["word", "syllable"], default=None)
    p.add_argument("--examples", type=int, default=3, help="số ví dụ mỗi loại lỗi (0 = không in), lấy từ mô hình đầu tiên")
    p.add_argument("--out", default=None, help="ghi báo cáo vào file Markdown này (ví dụ reports/tables/errors.md)")
    args = p.parse_args()
    if args.subset500 and args.split != "test":
        raise SystemExit("--subset500 chỉ dùng với --split test.")
    subset = subset_indices() if args.subset500 else None

    try:
        named, example_rows = {}, None
        for run in args.runs:
            paths = _paths_for(run, args.split, args.seeds)
            all_rows = [_rows_for(path, args.split, subset, args.unit) for path in paths]
            named[run if not run.endswith(".jsonl") else Path(run).stem] = average([analyze(rows) for rows in all_rows])
            if example_rows is None and args.examples > 0:
                example_rows = {"name": f"{Path(paths[0]).stem}", "examples": pick_examples(all_rows[0], args.examples)}
    except ValueError as e:
        raise SystemExit(f"Lỗi: {e}")
    scope = f"({'500 câu test cố định' if subset else 'toàn bộ tập ' + args.split}" + (f", đơn vị {args.unit}" if args.unit else "") + ")"
    text = format_markdown(named, example_rows, scope)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Đã ghi: {args.out}")


if __name__ == "__main__":
    main()
