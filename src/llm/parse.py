"""Đọc đầu ra của LLM và căn chuỗi thực thể về vị trí token, ra chuỗi nhãn BIO.

Vì sao cần: LLM trả lời bằng VĂN BẢN ("thực thể X thuộc loại Y"), không trả nhãn từng token. Để chấm bằng
`compute_f1` như mọi mô hình khác, ta phải (1) đọc được JSON dù LLM trả thiếu/hỏng, và (2) tìm từng chuỗi
thực thể đó trong câu để gán nhãn B-/I- đúng token. Đây là phần dễ sai nhất của hướng LLM, nên có test riêng
(`tests/test_llm_parse.py`), kể cả kiểm tra vòng tròn trên dữ liệu thật (nhãn gốc -> chuỗi -> nhãn).

Hai bước, hai hàm, không gọi mạng:

    result = parse_llm_output(raw_text)                 # raw_text: chuỗi LLM trả về
    tags, report = align_entities(tokens, result.entities)

Cách căn (so khớp theo KÝ TỰ, bỏ dấu cách và dấu "_"):
- Chuẩn hoá cả câu và chuỗi thực thể về một dãy ký tự liền (NFC, bỏ khoảng trắng và "_"), nên "Bệnh viện Bạch Mai"
  (LLM viết có dấu cách) khớp được token "Bệnh_viện" "Bạch_Mai" (mức từ) lẫn "Bệnh" "viện" "Bạch" "Mai" (mức âm tiết).
- Thực thể được xử lý lần lượt theo thứ tự LLM liệt kê; mỗi thực thể ưu tiên vị trí xuất hiện đầu tiên từ sau thực thể
  trước đó, để cùng một chuỗi xuất hiện hai lần trong câu được gán lần lượt (LLM được dặn liệt kê MỖI lần xuất hiện).
- Ưu tiên vị trí có RANH GIỚI TRÙNG ranh giới token (tránh nhầm "17" trong "2017"); chỉ khi không có mới chấp nhận vị
  trí lệch ranh giới và mở rộng ra token chứa nó (đếm vào `n_snapped`).
- Thực thể không tìm thấy, hoặc chồng lên thực thể đã gán, bị bỏ và ghi vào báo cáo (không đoán bừa).
"""
import json
import re
import unicodedata
from dataclasses import dataclass, field

from src.common.data import load_labels


def _entity_types() -> list[str]:
    label_list, _, _ = load_labels()
    return sorted({lab[2:] for lab in label_list if lab != "O"})


ENTITY_TYPES: list[str] = _entity_types()


# ======================================================================================
# 1. Đọc JSON từ LLM
# ======================================================================================
@dataclass
class ParseResult:
    """Kết quả đọc đầu ra LLM: danh sách thực thể hợp lệ và những gì bị bỏ (kèm lý do)."""
    entities: list[dict] = field(default_factory=list)     # mỗi phần tử {"text": str, "type": str} theo thứ tự LLM liệt kê
    dropped: list[dict] = field(default_factory=list)      # {"item": ..., "reason": ...}
    json_ok: bool = True                                   # False nếu không đọc được JSON nào


def _extract_json(raw: str):
    """Lấy đối tượng JSON từ chuỗi LLM trả về; thử từ chặt đến lỏng. Trả về None nếu không được."""
    text = raw.strip()
    # 1) Bỏ rào code kiểu ```json ... ``` (LLM hay bọc như vậy).
    fence = re.match(r"^```[a-zA-Z]*\s*(.*?)\s*```$", text, flags=re.S)
    if fence:
        text = fence.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 2) Lấy đoạn từ dấu { (hoặc [) đầu tiên đến dấu } (hoặc ]) cuối cùng: LLM có thể viết thêm lời dẫn.
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        i, j = text.find(open_ch), text.rfind(close_ch)
        if 0 <= i < j:
            try:
                return json.loads(text[i:j + 1])
            except json.JSONDecodeError:
                continue
    return None


def normalize_type(raw_type: str) -> str:
    """Đưa tên loại về dạng chuẩn: "symptom and disease" -> "SYMPTOM_AND_DISEASE"."""
    return re.sub(r"[\s\-]+", "_", str(raw_type).strip()).upper()


def parse_llm_output(raw: str) -> ParseResult:
    """Đọc đầu ra LLM thành danh sách thực thể.

    Chấp nhận: {"entities": [...]}, hoặc một danh sách [...] trực tiếp; mỗi phần tử {"text": ..., "type": ...}.
    Phần tử thiếu trường, sai kiểu, rỗng, hoặc có loại ngoài 10 loại -> bỏ và ghi lý do, không làm hỏng cả câu.
    Không đọc được JSON -> `json_ok=False`, không có thực thể (coi như LLM không tìm thấy gì, nhưng được đếm riêng).
    """
    result = ParseResult()
    data = _extract_json(raw or "")
    if data is None:
        result.json_ok = False
        return result
    items = data.get("entities") if isinstance(data, dict) else data
    if not isinstance(items, list):
        result.json_ok = False
        return result
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str) or "type" not in item:
            result.dropped.append({"item": item, "reason": "thiếu trường text/type hoặc sai kiểu"})
            continue
        etype = normalize_type(item["type"])
        if etype not in ENTITY_TYPES:
            result.dropped.append({"item": item, "reason": f"loại lạ: {etype}"})
            continue
        if not _norm(item["text"]):
            result.dropped.append({"item": item, "reason": "chuỗi rỗng"})
            continue
        result.entities.append({"text": item["text"], "type": etype})
    return result


# ======================================================================================
# 2. Căn chuỗi thực thể về token
# ======================================================================================
def _norm(s: str) -> str:
    """Chuẩn hoá để so khớp: NFC, bỏ mọi khoảng trắng và dấu "_" (ranh giới âm tiết/từ)."""
    return re.sub(r"[\s_]+", "", unicodedata.normalize("NFC", s))


@dataclass
class AlignReport:
    n_pred: int = 0                 # số thực thể LLM đưa ra (sau khi đọc JSON)
    n_matched: int = 0              # số thực thể gán được nhãn
    n_snapped: int = 0              # trong số đó, số thực thể lệch ranh giới token nên phải mở rộng
    unmatched: list[dict] = field(default_factory=list)   # {"text","type","reason"}


def align_entities(tokens: list[str], entities: list[dict]) -> tuple[list[str], AlignReport]:
    """Gán nhãn BIO cho `tokens` từ danh sách thực thể {"text","type"} (xem mô tả đầu file).

    Returns:
        (tags, report): `tags` cùng độ dài với `tokens`; `report` đếm số thực thể khớp, phải mở rộng, không khớp.
    """
    tags = ["O"] * len(tokens)
    report = AlignReport(n_pred=len(entities))

    # Dãy ký tự liền của câu và bản đồ ký tự -> chỉ số token; tok_start/tok_end là đoạn ký tự của từng token.
    chars: list[str] = []
    tok_of_char: list[int] = []
    tok_start: list[int] = []
    tok_end: list[int] = []
    for i, tok in enumerate(tokens):
        piece = _norm(tok)
        tok_start.append(len(chars))
        chars.extend(piece)
        tok_of_char.extend([i] * len(piece))
        tok_end.append(len(chars))
    haystack = "".join(chars)
    haystack_folded = haystack.casefold()
    token_starts = set(s for s, e in zip(tok_start, tok_end) if e > s)
    token_ends = set(e for s, e in zip(tok_start, tok_end) if e > s)

    cursor = 0     # vị trí ký tự ngay sau thực thể vừa gán
    for ent in entities:
        needle = _norm(ent["text"])
        found = _find_occurrences(haystack, needle) or _find_occurrences(haystack_folded, needle.casefold())
        candidates = []
        for pos in found:
            end = pos + len(needle)
            first_tok, last_tok = tok_of_char[pos], tok_of_char[end - 1]
            if any(tags[t] != "O" for t in range(first_tok, last_tok + 1)):
                continue      # chồng lên thực thể đã gán
            aligned = pos in token_starts and end in token_ends
            # Khoá xếp hạng: (đúng ranh giới trước, rồi vị trí từ sau con trỏ trước, rồi vị trí sớm nhất).
            candidates.append(((not aligned, pos < cursor, pos), pos, end, first_tok, last_tok, aligned))
        if not candidates:
            reason = "không tìm thấy trong câu" if not found else "chồng lên thực thể đã gán"
            report.unmatched.append({"text": ent["text"], "type": ent["type"], "reason": reason})
            continue
        _, pos, end, first_tok, last_tok, aligned = min(candidates)
        tags[first_tok] = f"B-{ent['type']}"
        for t in range(first_tok + 1, last_tok + 1):
            tags[t] = f"I-{ent['type']}"
        report.n_matched += 1
        report.n_snapped += 0 if aligned else 1
        cursor = end
    return tags, report


def _find_occurrences(haystack: str, needle: str) -> list[int]:
    """Mọi vị trí bắt đầu (kể cả chồng nhau) của `needle` trong `haystack`."""
    positions, start = [], haystack.find(needle) if needle else -1
    while start != -1:
        positions.append(start)
        start = haystack.find(needle, start + 1)
    return positions
