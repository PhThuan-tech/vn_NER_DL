"""Tách token cho câu người dùng gõ vào, và căn token về vị trí ký tự trong câu gốc.

Câu trong tập test không có văn bản gốc: văn bản hiển thị là các âm tiết nối bằng dấu cách (mức từ chỉ khác ở chỗ
nối âm tiết bằng "_", nên hai mức cho ra CÙNG một chuỗi; đã kiểm tra trên cả 3.000 câu test).

Câu người dùng gõ: giữ nguyên chuỗi gốc để hiển thị, tách thành token theo hai mức:
  - âm tiết: tách theo khoảng trắng và dấu câu;
  - từ: tách từ bằng pyvi (nếu có), hoặc dùng "_" người dùng đã gõ sẵn.
Lưu ý: bộ dữ liệu được tách từ bằng công cụ khác (RDRSegmenter), nên cách tách của pyvi có thể khác ở vài chỗ.
"""
import re

# Âm tiết hoặc số có dấu nối bên trong (12/3, 9.000, 26/7), hoặc một ký tự dấu câu.
_SYLLABLE_RE = re.compile(r"[^\W_]+(?:[./:,][^\W_]+)*|[^\w\s]|_", re.UNICODE)
_WORD_RE = re.compile(r"[^\W_]+(?:[_./:,][^\W_]+)*|[^\w\s]", re.UNICODE)


def tokenize_syllables(text: str) -> list[str]:
    return [t for t in _SYLLABLE_RE.findall(text) if t != "_"]


def tokenize_words(text: str) -> tuple[list[str], str]:
    """Trả (token mức từ, cách tách đã dùng). Nếu người dùng đã gõ "_" thì tôn trọng cách tách đó."""
    if "_" in text:
        return _WORD_RE.findall(text), "theo dấu _ trong câu nhập"
    try:
        from pyvi import ViTokenizer
    except ImportError:
        return tokenize_syllables(text), "không tách từ (thiếu pyvi): mỗi âm tiết là một từ"
    segmented = ViTokenizer.tokenize(" ".join(tokenize_syllables(text)))
    return segmented.split(), "pyvi"


def token_char_spans(text: str, tokens: list[str]) -> list[tuple[int, int]] | None:
    """Vị trí ký tự [đầu, cuối) của từng token trong `text`, tìm lần lượt từ trái sang phải.

    Token mức từ "Bệnh_viện" khớp với "Bệnh viện" trong văn bản (dấu "_" ứng với khoảng trắng bất kỳ).
    Trả None nếu không căn được (khi đó nơi gọi dùng văn bản dựng lại từ token).
    """
    spans, pos = [], 0
    for tok in tokens:
        pieces = [p for p in tok.split("_") if p] or [tok]
        start = text.find(pieces[0], pos)
        if start < 0:
            return None
        end = start + len(pieces[0])
        for p in pieces[1:]:
            nxt = text.find(p, end)
            if nxt < 0 or text[end:nxt].strip("_ \t\n") != "":
                return None
            end = nxt + len(p)
        spans.append((start, end))
        pos = end
    return spans


def tokens_to_text(tokens: list[str]) -> tuple[str, list[tuple[int, int]]]:
    """Văn bản hiển thị cho câu trong tập dữ liệu: token nối bằng dấu cách, "_" đổi thành dấu cách."""
    parts, spans, pos = [], [], 0
    for tok in tokens:
        shown = tok.replace("_", " ")
        spans.append((pos, pos + len(shown)))
        parts.append(shown)
        pos += len(shown) + 1
    return " ".join(parts), spans
