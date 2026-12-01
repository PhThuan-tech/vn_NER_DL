"""Tô màu thực thể thành HTML và xếp loại từng thực thể so với nhãn gốc.

Xếp loại dùng đúng hàm `classify_sentence` của phần phân tích lỗi trong báo cáo (mức thực thể, khắt khe):
  - đúng: trùng cả ranh giới lẫn loại;
  - nhầm loại: trùng ranh giới, khác loại;
  - sai biên: chồng lấn thực thể gốc nhưng khác ranh giới (kể cả khi chữ gần giống);
  - thừa: không chồng lên thực thể gốc nào;
  - bỏ sót: thực thể gốc không có dự đoán nào chồng lên.
"""
import html

from src.common.data import bio_spans
from src.common.errors import classify_sentence

Span = tuple[str, int, int]          # (loại, token đầu, token cuối không gồm)

TYPE_COLORS = {
    "PATIENT_ID": "#cfe3fb", "NAME": "#f9d3e6", "AGE": "#fde6b8", "GENDER": "#e6dcfb", "JOB": "#c9f0e1",
    "LOCATION": "#d6ecc6", "ORGANIZATION": "#fbd9c4", "DATE": "#d2eef3", "SYMPTOM_AND_DISEASE": "#f6c9c9",
    "TRANSPORTATION": "#e3e1d9",
}
STATUS_COLORS = {"đúng": "#bfe9cf", "nhầm loại": "#ddd2fb", "sai biên": "#cfe0fb", "thừa": "#f7c4c4"}
MISSED_COLOR = "#e8890c"
STATUS_LABEL = {"đúng": "đúng", "nhầm loại": "nhầm loại", "sai biên": "sai ranh giới", "thừa": "thừa (FP)",
                "bỏ sót": "bỏ sót (FN)"}

_BOX = ("background:#ffffff;color:#1b1b1b;border:1px solid #e2e1dc;border-radius:8px;padding:10px 12px;"
        "line-height:2.3;font-size:15px")


def _overlaps(a: Span, b: Span) -> bool:
    return a[1] < b[2] and b[1] < a[2]


def classify(gold_tags: list[str], pred_tags: list[str]) -> tuple[list[tuple[Span, str]], list[Span]]:
    """Trả (mỗi thực thể dự đoán kèm trạng thái, danh sách thực thể gốc bị bỏ sót)."""
    items, _ = classify_sentence(gold_tags, pred_tags)
    status: dict[Span, str] = {}
    missed: list[Span] = []
    priority = {"đúng": 0, "nhầm loại": 1, "sai biên": 2, "thừa": 3}
    for it in items:
        if it.kind == "bỏ sót":
            missed.append(it.gold)
            continue
        for q in it.pred:
            if q not in status or priority[it.kind] < priority[status[q]]:
                status[q] = it.kind
    gold = bio_spans(gold_tags)
    out = []
    for q in bio_spans(pred_tags):
        s = status.get(q) or ("sai biên" if any(_overlaps(q, g) for g in gold) else "thừa")
        out.append((q, s))
    return out, missed


def _char_range(span: Span, token_spans: list[tuple[int, int]]) -> tuple[int, int]:
    return token_spans[span[1]][0], token_spans[span[2] - 1][1]


def render(text: str, token_spans: list[tuple[int, int]], entities: list[tuple[Span, str | None]],
           missed: list[Span] | None = None, color_by: str = "type") -> str:
    """HTML của câu với thực thể được tô. `entities`: (span, trạng thái hoặc None); `missed`: thực thể gốc bị bỏ sót.

    color_by="type": màu theo loại thực thể; color_by="status": màu theo đúng/sai (cần trạng thái).
    """
    marks = []
    for span, st in entities:
        a, b = _char_range(span, token_spans)
        if color_by == "status" and st:
            bg, border = STATUS_COLORS[st], "1px solid #00000022"
            tag = f"{span[0]} · {STATUS_LABEL[st]}"
        else:
            bg, border = TYPE_COLORS.get(span[0], "#eeeeee"), "1px solid #00000022"
            tag = span[0]
        marks.append((a, b, bg, border, tag))
    for span in missed or []:
        a, b = _char_range(span, token_spans)
        marks.append((a, b, "#fff4e5", f"2px dashed {MISSED_COLOR}", f"{span[0]} · {STATUS_LABEL['bỏ sót']}"))
    marks.sort()
    out, pos = [], 0
    for a, b, bg, border, tag in marks:
        if a < pos:              # không xảy ra với BIO hợp lệ; phòng xa thì bỏ qua đoạn chồng lấn
            continue
        out.append(html.escape(text[pos:a]))
        out.append(f'<span style="background:{bg};border:{border};border-radius:5px;padding:2px 4px;margin:0 1px">'
                   f'{html.escape(text[a:b])}<sub style="font-size:10px;color:#444;margin-left:4px;'
                   f'font-family:monospace">{html.escape(tag)}</sub></span>')
        pos = b
    out.append(html.escape(text[pos:]))
    return f'<div style="{_BOX}">{"".join(out)}</div>'


def entity_table(text: str, token_spans: list[tuple[int, int]], entities: list[tuple[Span, str | None]],
                 missed: list[Span] | None = None) -> str:
    """Bảng liệt kê thực thể: chữ, loại, vị trí token [đầu, cuối), trạng thái (nếu có nhãn gốc)."""
    rows = []
    for span, st in entities:
        a, b = _char_range(span, token_spans)
        rows.append((span[1], text[a:b], span[0], f"{span[1]}–{span[2]}", STATUS_LABEL.get(st, "") if st else ""))
    for span in missed or []:
        a, b = _char_range(span, token_spans)
        rows.append((span[1], text[a:b], span[0], f"{span[1]}–{span[2]}", STATUS_LABEL["bỏ sót"]))
    if not rows:
        return '<div style="color:#666;font-size:13px">Không có thực thể nào.</div>'
    rows.sort()
    show_status = any(r[4] for r in rows)
    head = "<th>Thực thể</th><th>Loại</th><th>Token</th>" + ("<th>Trạng thái</th>" if show_status else "")
    body = "".join(
        f"<tr><td>{html.escape(r[1])}</td><td><code>{r[2]}</code></td><td>{r[3]}</td>"
        + (f"<td>{html.escape(r[4])}</td>" if show_status else "") + "</tr>" for r in rows)
    return (f'<table style="font-size:13px;border-collapse:collapse;width:100%"><thead><tr style="text-align:left">'
            f"{head}</tr></thead><tbody>{body}</tbody></table>")


def legend(color_by: str) -> str:
    if color_by == "status":
        items = [(STATUS_COLORS[k], "1px solid #00000022", STATUS_LABEL[k]) for k in ("đúng", "nhầm loại", "sai biên", "thừa")]
        items.append(("#fff4e5", f"2px dashed {MISSED_COLOR}", STATUS_LABEL["bỏ sót"]))
    else:
        items = [(c, "1px solid #00000022", t) for t, c in TYPE_COLORS.items()]
    chips = "".join(f'<span style="background:{bg};border:{bd};border-radius:5px;padding:2px 6px;margin:2px 4px 2px 0;'
                    f'display:inline-block;font-size:12px;color:#1b1b1b">{html.escape(lbl)}</span>'
                    for bg, bd, lbl in items)
    return f'<div style="line-height:2">{chips}</div>'
