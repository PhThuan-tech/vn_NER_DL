"""Nạp embedding từ huấn luyện trước (PhoW2V) vào bảng embedding từ của mô hình.

PhoW2V: Word2Vec tiếng Việt do VinAI huấn luyện trên ~20GB văn bản, có bản mức từ (từ ghép nối bằng `_`, khớp với
`--level word`) và mức âm tiết (khớp `--level syllable`), mỗi loại 100 chiều (khớp `word_dim=100`).
Tải về (README: https://github.com/datquocnguyen/PhoW2V):
    https://public.vinai.io/word2vec_vi_words_100dims.zip       (mức từ)
    https://public.vinai.io/word2vec_vi_syllables_100dims.zip   (mức âm tiết)
Đặt file .zip vào `data/embeddings/` (thư mục data/ không commit). Không cần giải nén: ta đọc thẳng từ file zip.

Định dạng file: văn bản kiểu word2vec, dòng đầu tuỳ chọn "số_từ số_chiều", rồi mỗi dòng "từ x1 x2 ... x100".

Ghép với từ điển của ta thế nào? Từ điển của ta đã chuẩn hoá (chữ thường, chữ số thành "0"; xem vocab.normalize_word)
nên khi tra embedding ta cũng hạ chữ thường khoá của PhoW2V. Nếu PhoW2V có cả "Hà_Nội" và "hà_nội" thì ưu tiên
khoá vốn đã là chữ thường. Từ của ta không có trong PhoW2V (ví dụ "00": mọi số đã gộp thành một) giữ khởi tạo ngẫu nhiên.

Dấu thanh: README của PhoW2V yêu cầu chuẩn hoá dấu thanh trên dữ liệu cho giống dữ liệu huấn luyện embedding
(cùng một từ có thể viết "hòa" hoặc "hoà"). Ta áp `normalize_tone` cho CẢ HAI phía (khoá của PhoW2V và từ của ta)
nên chúng khớp nhau mà không phải sửa dữ liệu gốc; chọn kiểu nào làm chuẩn cũng không ảnh hưởng, miễn hai bên giống nhau.
"""
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import torch

from src.bilstm_crf.vocab import PAD_ID, UNK_ID, Vocab, to_nfc

# Kiểu đặt dấu thanh MỚI ("hòa", "thủy": dấu trên nguyên âm đầu) -> kiểu CŨ ("hoà", "thuỷ": dấu trên nguyên âm sau).
_TONE_MAP = {
    "òa": "oà", "óa": "oá", "ỏa": "oả", "õa": "oã", "ọa": "oạ",
    "òe": "oè", "óe": "oé", "ỏe": "oẻ", "õe": "oẽ", "ọe": "oẹ",
    "ùy": "uỳ", "úy": "uý", "ủy": "uỷ", "ũy": "uỹ", "ụy": "uỵ",
}
_TONE_RE = re.compile("|".join(_TONE_MAP))


def normalize_tone(word: str) -> str:
    """Đưa dấu thanh về MỘT kiểu duy nhất (ví dụ 'hòa' -> 'hoà'). Chỉ dùng để so khớp khoá, cho từ đã viết thường."""
    return _TONE_RE.sub(lambda m: _TONE_MAP[m.group(0)], word)


def _open_text(path: Path):
    """Mở file embedding .txt hoặc .zip (đọc thẳng file đầu tiên trong zip, KHÔNG giải nén ra đĩa)."""
    if path.suffix == ".zip":
        zf = zipfile.ZipFile(path)
        names = [n for n in zf.namelist() if not n.endswith("/")]
        if not names:
            raise ValueError(f"{path} không có file nào bên trong")
        return io.TextIOWrapper(zf.open(names[0]), encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def build_embedding_matrix(
    path: str | Path, vocab: Vocab, dim: int = 100, word_freq: dict[str, int] | None = None, seed: int = 0
) -> tuple[torch.Tensor, dict]:
    """Tạo ma trận (len(vocab), dim): hàng i là vector huấn luyện trước của từ thứ i trong từ điển (nếu có).

    Từ không có trong file: khởi tạo ngẫu nhiên đều trong [-s, s], s = sqrt(3/dim) (cùng cỡ với vector thật).
    <PAD> = vector 0. Trả về (ma trận, thống kê độ phủ: số từ / tỉ lệ loại từ, và tỉ lệ token nếu có word_freq).
    """
    path = Path(path)
    # khoá đã chuẩn hoá dấu thanh -> các hàng của từ điển dùng khoá đó (thường chỉ một)
    need: dict[str, list[int]] = {}
    for i, w in enumerate(vocab.itos):
        if i not in (PAD_ID, UNK_ID):
            need.setdefault(normalize_tone(w), []).append(i)

    found: dict[str, np.ndarray] = {}
    exact: set[str] = set()                                       # khoá mà vector lấy từ dòng vốn đã viết thường
    with _open_text(path) as f:
        for n, line in enumerate(f):
            parts = line.rstrip().split(" ")
            if n == 0 and len(parts) == 2 and parts[0].isdigit():                    # dòng tiêu đề "số_từ số_chiều"
                if int(parts[1]) != dim:
                    raise ValueError(f"File có {parts[1]} chiều nhưng yêu cầu {dim}")
                continue
            if len(parts) != dim + 1:
                continue                                                              # dòng hỏng / khoá chứa dấu cách
            raw = parts[0]
            key = normalize_tone(to_nfc(raw).lower())
            if key not in need:
                continue
            is_exact = raw == raw.lower()
            if key in found and (key in exact or not is_exact):
                continue                                                              # đã có bản tốt hơn hoặc ngang
            found[key] = np.asarray(parts[1:], dtype=np.float32)
            if is_exact:
                exact.add(key)

    rng = np.random.RandomState(seed)
    scale = float(np.sqrt(3.0 / dim))
    mat = rng.uniform(-scale, scale, size=(len(vocab), dim)).astype(np.float32)
    mat[PAD_ID] = 0.0
    found_words = []
    for key, vec in found.items():
        for i in need[key]:
            mat[i] = vec
            found_words.append(vocab.itos[i])

    n_real = max(len(vocab) - 2, 1)                                # không tính <PAD>, <UNK>
    stats = {"vocab_words": len(vocab) - 2, "found": len(found_words), "type_coverage": len(found_words) / n_real}
    if word_freq:
        total = sum(c for w, c in word_freq.items())
        stats["token_coverage"] = sum(word_freq.get(w, 0) for w in found_words) / max(total, 1)
    return torch.from_numpy(mat), stats
