import pytest

from src.common.data import load_labels
from src.pretrained.tokenization import tokenize_and_align_labels


class FakeTokenizer:
    def __init__(self):
        self.pieces = {
            "Bệnh_viện": ["Bệnh", "_viện"],
            "tại": ["tại"],
            "Chợ_Rẫy": ["Chợ", "_Rẫy"],
        }
        self.vocab = {
            piece: index
            for index, piece in enumerate(
                ["Bệnh", "_viện", "tại", "Chợ", "_Rẫy"], start=10
            )
        }

    def tokenize(self, text):
        return self.pieces.get(text, [])

    def convert_tokens_to_ids(self, tokens):
        return [self.vocab[piece] for piece in tokens]

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        return [101, *token_ids_0, 102]

    def get_special_tokens_mask(
        self, token_ids_0, token_ids_1=None, already_has_special_tokens=False
    ):
        return [1, *([0] * len(token_ids_0)), 1]


def test_aligns_one_label_at_first_subword_and_tracks_word_positions():
    _, label2id, _ = load_labels()
    result = tokenize_and_align_labels(
        ["Bệnh_viện", "tại", "Chợ_Rẫy"],
        ["B-LOCATION", "O", "I-LOCATION"],
        FakeTokenizer(),
        label2id,
    )

    assert result["input_ids"] == [101, 10, 11, 12, 13, 14, 102]
    assert result["labels"] == [
        -100,
        label2id["B-LOCATION"],
        -100,
        label2id["O"],
        label2id["I-LOCATION"],
        -100,
        -100,
    ]
    assert result["word_ids"] == [-1, 0, 0, 1, 2, 2, -1]
    assert result["word_start_positions"] == [1, 3, 4]
    assert result["attention_mask"] == [1] * len(result["input_ids"])


def test_every_word_has_exactly_one_supervised_subword():
    _, label2id, _ = load_labels()
    words = ["Bệnh_viện", "tại", "Chợ_Rẫy"]
    tags = ["B-LOCATION", "O", "I-LOCATION"]
    result = tokenize_and_align_labels(words, tags, FakeTokenizer(), label2id)

    supervised_positions = [
        i for i, label in enumerate(result["labels"]) if label != -100
    ]
    assert len(supervised_positions) == len(words)
    assert supervised_positions == result["word_start_positions"]
    assert [result["labels"][i] for i in supervised_positions] == [
        label2id[tag] for tag in tags
    ]


def test_raises_for_word_and_tag_length_mismatch():
    _, label2id, _ = load_labels()
    with pytest.raises(ValueError, match="không khớp"):
        tokenize_and_align_labels(["tại"], [], FakeTokenizer(), label2id)


def test_raises_when_tokenizer_returns_no_subwords():
    _, label2id, _ = load_labels()
    with pytest.raises(ValueError, match="không tạo subword"):
        tokenize_and_align_labels([""], ["O"], FakeTokenizer(), label2id)


def test_raises_for_unknown_label():
    _, label2id, _ = load_labels()
    with pytest.raises(KeyError, match="KHONG_TON_TAI"):
        tokenize_and_align_labels(
            ["tại"], ["B-KHONG_TON_TAI"], FakeTokenizer(), label2id
        )


def test_falls_back_to_unknown_subword_when_tokenizer_supports_unk():
    _, label2id, _ = load_labels()

    class TokenizerWithUnk(FakeTokenizer):
        unk_token = "<unk>"

        def convert_tokens_to_ids(self, tokens):
            return [99 if token == "<unk>" else super().convert_tokens_to_ids([token])[0] for token in tokens]

    result = tokenize_and_align_labels(
        ["\u200b"],
        ["O"],
        TokenizerWithUnk(),
        label2id,
    )

    assert result["input_ids"] == [101, 99, 102]
    assert result["labels"] == [-100, label2id["O"], -100]
