"""Mã hoá câu word-level và căn nhãn BIO vào subword của tokenizer."""
from typing import Protocol, TypedDict

from src.common.data import tags_to_ids


class TokenizerProtocol(Protocol):
    """Các phương thức tokenizer cần dùng, để kiểm thử không phải tải model."""

    def tokenize(self, text: str) -> list[str]: ...

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]: ...

    def build_inputs_with_special_tokens(
        self, token_ids_0: list[int], token_ids_1: list[int] | None = None
    ) -> list[int]: ...

    def get_special_tokens_mask(
        self,
        token_ids_0: list[int],
        token_ids_1: list[int] | None = None,
        already_has_special_tokens: bool = False,
    ) -> list[int]: ...


class AlignedEncoding(TypedDict):
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    word_ids: list[int]
    word_start_positions: list[int]


def tokenize_and_align_labels(
    words: list[str],
    tags: list[str],
    tokenizer: TokenizerProtocol,
    label2id: dict[str, int],
) -> AlignedEncoding:
    """Mã hoá từng từ và gán nhãn BIO vào subword đầu tiên của từ đó.

    Token đặc biệt và các subword tiếp theo nhận nhãn -100 để không tính loss.
    `word_ids` giữ chỉ số từ gốc ở mỗi subword; -1 biểu thị token đặc biệt.
    """
    if len(words) != len(tags):
        raise ValueError(f"Số từ và nhãn không khớp: {len(words)} từ, {len(tags)} nhãn")

    word_label_ids = tags_to_ids(tags, label2id)
    subword_ids: list[int] = []
    subword_labels: list[int] = []
    subword_word_ids: list[int] = []

    for word_index, (word, label_id) in enumerate(zip(words, word_label_ids)):
        pieces = tokenizer.tokenize(word)
        if not pieces:
            unk_token = getattr(tokenizer, "unk_token", None)
            if unk_token:
                pieces = [unk_token]
            else:
                raise ValueError(f"Tokenizer không tạo subword cho từ thứ {word_index}: {word!r}")

        piece_ids = tokenizer.convert_tokens_to_ids(pieces)
        if len(piece_ids) != len(pieces):
            raise ValueError(
                f"Tokenizer trả về {len(piece_ids)} id cho {len(pieces)} subword "
                f"ở từ thứ {word_index}: {word!r}"
            )

        subword_ids.extend(piece_ids)
        subword_labels.extend([label_id] + [-100] * (len(piece_ids) - 1))
        subword_word_ids.extend([word_index] * len(piece_ids))

    input_ids = tokenizer.build_inputs_with_special_tokens(subword_ids)
    # XLM-R đánh dấu cả <unk> 3 là special trong một số API mask.
    # Vì chỉ mã hoá một chuỗi, mask theo cấu trúc build_inputs là xác định:
    # CLS đầu, subword thật ở giữa, SEP cuối.
    if len(input_ids) != len(subword_ids) + 2:
        raise ValueError(
            "Tokenizer không tạo đúng dạng CLS + subword + SEP cho câu đơn"
        )
    special_tokens_mask = [1] + [0] * len(subword_ids) + [1]
    if len(input_ids) != len(special_tokens_mask):
        raise ValueError("Độ dài input_ids và special_tokens_mask không khớp")
    if any(mask not in (0, 1) for mask in special_tokens_mask):
        raise ValueError("special_tokens_mask chỉ được chứa 0 hoặc 1")
    if sum(mask == 0 for mask in special_tokens_mask) != len(subword_ids):
        raise ValueError("special_tokens_mask không khớp với số subword đầu vào")

    labels: list[int] = []
    word_ids: list[int] = []
    subword_index = 0
    word_start_positions: list[int] = []
    seen_words: set[int] = set()

    for position, is_special in enumerate(special_tokens_mask):
        if is_special:
            labels.append(-100)
            word_ids.append(-1)
            continue

        labels.append(subword_labels[subword_index])
        word_index = subword_word_ids[subword_index]
        word_ids.append(word_index)
        if word_index not in seen_words:
            word_start_positions.append(position)
            seen_words.add(word_index)
        subword_index += 1

    if subword_index != len(subword_ids) or len(seen_words) != len(words):
        raise ValueError("Không thể căn chỉnh đầy đủ subword với các từ đầu vào")

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "word_ids": word_ids,
        "word_start_positions": word_start_positions,
    }
