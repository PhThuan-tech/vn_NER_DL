"""Đổi nhãn BIO giữa mức TỪ (word) và mức ÂM TIẾT (syllable) của PhoNER_COVID19.

Vì sao cần: Mục 3(c) của proposal huấn luyện mỗi mô hình trên cả hai phiên bản dữ liệu, rồi
chấm trên CÙNG một đơn vị (âm tiết) để so sánh công bằng. Mô hình mức từ dự đoán nhãn cho từ
(ví dụ "bệnh_viện" -> B-LOCATION), ta phải "bung" ra thành nhãn cho từng âm tiết:

    bệnh_viện  B-LOCATION   ->   bệnh  B-LOCATION
                                 viện  I-LOCATION

Quy tắc (đã kiểm tra trên dữ liệu thật, xem tests/test_alignment.py):
- Nhãn B-X chỉ giữ cho âm tiết ĐẦU của từ, các âm tiết sau của từ đó thành I-X.
- Nhãn I-X giữ nguyên I-X, nhãn O giữ nguyên O.
- Hai phiên bản của dữ liệu KHÔNG khớp từng token ở một số ít câu (ví dụ bản âm tiết giữ
  "(T.T.B." dính liền còn bản từ tách "(" và "T.T.B."). Vì vậy việc căn hàng được làm theo KÝ TỰ
  (bỏ dấu "_"), không theo vị trí token. Khi một token âm tiết phủ nhiều từ, lấy nhãn của từ
  đầu tiên KHÔNG phải O trong số đó để không làm mất thực thể.

Kết quả: nhãn đổi từ mức từ sang mức âm tiết đạt micro-F1 ~0,999 so với nhãn âm tiết gốc ở cả
train/dev/test. Đó cũng là trần điểm khi so sánh hai mức: chênh lệch nhỏ hơn mức này không có ý nghĩa.

Cách dùng:

    from src.common.alignment import word_to_syllable_tags

    # Dự đoán của mô hình mức từ -> nhãn mức âm tiết để chấm cùng nhãn gốc mức âm tiết
    syl_pred = word_to_syllable_tags(word_tokens, word_pred_tags, syllable_tokens)
"""


def _chars(token: str) -> str:
    """Phần ký tự của token, bỏ dấu "_" (dấu nối các âm tiết của một từ ghép)."""
    return token.replace("_", "")


def word_to_syllable_tags(
    word_tokens: list[str],
    word_tags: list[str],
    syllable_tokens: list[str] | None = None,
) -> list[str]:
    """Đổi nhãn BIO mức từ thành nhãn BIO mức âm tiết.

    Args:
        word_tokens: các token mức từ của một câu (ví dụ ["Bệnh_viện", "Chợ_Rẫy"]).
        word_tags: nhãn BIO tương ứng (cùng độ dài với word_tokens).
        syllable_tokens: token mức âm tiết của CÙNG câu (lấy từ file *_syllable.conll). Nếu bỏ
            trống, hàm tự tách theo dấu "_"; cách này đúng cho hầu hết câu nhưng không đúng ở
            vài câu hai phiên bản tách token khác nhau, nên khi đánh giá hãy truyền vào token gốc.

    Returns:
        Danh sách nhãn, cùng độ dài với syllable_tokens.

    Raises:
        ValueError: nếu hai câu không có cùng chuỗi ký tự (tức không phải cùng một câu).
    """
    if len(word_tokens) != len(word_tags):
        raise ValueError(f"word_tokens ({len(word_tokens)}) và word_tags ({len(word_tags)}) khác độ dài")
    if syllable_tokens is None:
        syllable_tokens = [s for w in word_tokens for s in w.split("_")]

    if "".join(map(_chars, word_tokens)) != "".join(map(_chars, syllable_tokens)):
        raise ValueError("Hai câu (mức từ và mức âm tiết) không có cùng chuỗi ký tự")

    # owner[k] = chỉ số của TỪ chứa ký tự thứ k (đếm trên chuỗi ký tự đã bỏ "_");
    # word_start[i] = vị trí ký tự đầu tiên của từ thứ i trong chuỗi đó.
    owner: list[int] = []
    word_start: list[int] = []
    for i, w in enumerate(word_tokens):
        word_start.append(len(owner))
        owner.extend([i] * len(_chars(w)))

    syllable_tags: list[str] = []
    pos = 0  # vị trí ký tự đầu của âm tiết hiện tại
    for token in syllable_tokens:
        n = len(_chars(token))
        if n == 0:                      # token chỉ gồm "_" (hiếm): không thuộc từ nào
            syllable_tags.append("O")
            continue

        # Các từ mà âm tiết này phủ lên (thường chỉ là 1 từ).
        covered = sorted(set(owner[pos:pos + n]))
        # Ưu tiên từ đầu tiên không phải O để không làm mất thực thể khi một token phủ nhiều từ.
        chosen = next((c for c in covered if word_tags[c] != "O"), covered[0])
        tag = word_tags[chosen]

        # B-X chỉ giữ cho âm tiết chứa ký tự đầu của từ; các âm tiết sau của từ đó thành I-X.
        if tag.startswith("B-") and not (pos <= word_start[chosen] < pos + n):
            tag = "I-" + tag[2:]

        syllable_tags.append(tag)
        pos += n
    return syllable_tags
