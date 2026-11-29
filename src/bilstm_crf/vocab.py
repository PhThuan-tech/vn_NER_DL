"""Từ điển từ và ký tự: biến chữ thành số để đưa vào mô hình.

Mô hình không đọc được chữ, chỉ đọc số. Mỗi từ (hoặc ký tự) được gán một số nguyên (id) duy nhất,
và mô hình học một vector riêng (embedding) cho mỗi id. Hai quy ước đặc biệt:

    <PAD> (id 0): ô đệm. Các câu trong một batch có độ dài khác nhau nên câu ngắn bị chèn thêm <PAD>
                  cho bằng câu dài nhất; mô hình bỏ qua các ô này nhờ mask.
    <UNK> (id 1): "từ lạ". Từ nào không có trong từ điển (chỉ lập từ tập train) sẽ thành <UNK> khi
                  gặp ở dev/test.

Từ điển CHỈ được lập từ tập train. Nếu lập cả từ dev/test thì mô hình đã "nhìn thấy" trước dữ liệu
đánh giá và điểm F1 sẽ cao một cách không công bằng.

Hai điều chỉnh để từ điển bớt thưa (EDA: 37% từ vựng chỉ xuất hiện 1 lần):
    - đưa về chữ thường: "Hà_Nội" và "hà_nội" dùng chung một embedding;
    - đổi mọi chữ số thành "0": "91" và "17" đều thành "00". Việc phân biệt tuổi/mã bệnh nhân/ngày
      là của nhánh ký tự (character), vốn vẫn thấy chữ số thật và chữ hoa/thường nguyên bản.
"""
import re
import unicodedata
from collections import Counter

from src.common.data import Sentence

PAD, UNK = "<PAD>", "<UNK>"
PAD_ID, UNK_ID = 0, 1


def to_nfc(s: str) -> str:
    """Đưa về dạng Unicode NFC (dấu thanh gắn liền vào chữ cái).

    Vì sao cần: ~0,2-0,6% token trong PhoNER_COVID19 bị lưu ở dạng NFD (dấu tách rời), ví dụ "tuổi" thành
    "tuo" + dấu mũ + dấu hỏi rời. Nhìn thì giống hệt nhưng là chuỗi khác: tạo từ điển riêng, không khớp PhoW2V,
    và nhánh ký tự thấy các dấu rời như những ký tự lạ. Chuẩn hoá NFC gộp chúng lại.
    """
    return unicodedata.normalize("NFC", s)


def normalize_word(word: str) -> str:
    """NFC + chữ thường + mọi chữ số thành "0" (dùng cho embedding mức từ, không dùng cho mức ký tự)."""
    return re.sub(r"\d", "0", to_nfc(word).lower())


class Vocab:
    """Ánh xạ hai chiều giữa chuỗi và id."""

    def __init__(self, itos: list[str]):
        self.itos = itos                                   # id -> chuỗi
        self.stoi = {s: i for i, s in enumerate(itos)}     # chuỗi -> id

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, s: str) -> int:
        """Chuỗi -> id; chuỗi không có trong từ điển trả về id của <UNK>."""
        return self.stoi.get(s, UNK_ID)


def build_word_vocab(sentences: list[Sentence], min_freq: int = 1) -> tuple[Vocab, Counter]:
    """Lập từ điển từ (đã chuẩn hoá) từ tập train.

    Returns:
        (vocab, freq): `freq` đếm số lần mỗi từ chuẩn hoá xuất hiện trong train. Dataset dùng nó để
        thỉnh thoảng thay từ hiếm bằng <UNK> khi huấn luyện (xem dataset.py).
    """
    freq = Counter(normalize_word(w) for tokens, _ in sentences for w in tokens)
    words = sorted(w for w, c in freq.items() if c >= min_freq)   # sort để id luôn giống nhau mỗi lần chạy
    return Vocab([PAD, UNK] + words), freq


def build_char_vocab(sentences: list[Sentence], min_freq: int = 1) -> Vocab:
    """Lập từ điển ký tự từ tập train. Giữ nguyên chữ hoa/thường và chữ số (có ích để nhận ra tên riêng, mã)."""
    freq = Counter(c for tokens, _ in sentences for w in tokens for c in to_nfc(w))
    chars = sorted(c for c, n in freq.items() if n >= min_freq)
    return Vocab([PAD, UNK] + chars)
