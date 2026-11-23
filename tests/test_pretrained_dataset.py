import pytest
import torch

from src.common.data import load_labels
from src.pretrained.dataset import (
    LengthGroupedBatchSampler,
    PhoBERTCollator,
    PhoBERTDataset,
)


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


SENTENCES = [
    (
        ["Bệnh_viện", "tại", "Chợ_Rẫy"],
        ["B-LOCATION", "O", "I-LOCATION"],
    ),
    (["tại"], ["O"]),
]


def test_dataset_caches_subword_and_word_level_labels():
    _, label2id, _ = load_labels()
    dataset = PhoBERTDataset(SENTENCES, FakeTokenizer(), label2id)

    assert len(dataset) == 2
    assert dataset[0]["word_labels"] == [
        label2id["B-LOCATION"],
        label2id["O"],
        label2id["I-LOCATION"],
    ]
    assert dataset[0]["word_start_positions"] == [1, 3, 4]
    assert dataset[1]["input_ids"] == [101, 12, 102]


def test_collator_pads_subwords_and_words_and_keeps_word_positions():
    _, label2id, _ = load_labels()
    dataset = PhoBERTDataset(SENTENCES, FakeTokenizer(), label2id)
    batch = PhoBERTCollator(pad_token_id=1)([dataset[0], dataset[1]])

    assert batch["input_ids"].shape == (2, 7)
    assert batch["input_ids"][1].tolist() == [101, 12, 102, 1, 1, 1, 1]
    assert batch["attention_mask"].tolist() == [
        [1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 0, 0, 0, 0],
    ]
    assert batch["labels"][1].tolist() == [-100, label2id["O"], -100, -100, -100, -100, -100]
    assert batch["word_ids"].tolist() == [
        [-1, 0, 0, 1, 2, 2, -1],
        [-1, 0, -1, -1, -1, -1, -1],
    ]
    assert batch["word_start_mask"].tolist() == [
        [False, True, False, True, True, False, False],
        [False, True, False, False, False, False, False],
    ]
    assert batch["word_labels"].tolist() == [
        [label2id["B-LOCATION"], label2id["O"], label2id["I-LOCATION"]],
        [label2id["O"], -100, -100],
    ]
    assert batch["word_attention_mask"].tolist() == [
        [True, True, True],
        [True, False, False],
    ]
    assert batch["word_start_positions"] == [[1, 3, 4], [1]]
    assert batch["input_ids"].dtype == torch.long


def test_collator_rejects_empty_batch():
    with pytest.raises(ValueError, match="batch rỗng"):
        PhoBERTCollator(pad_token_id=1)([])


def test_collator_rejects_inconsistent_subword_lengths():
    _, label2id, _ = load_labels()
    dataset = PhoBERTDataset(SENTENCES[:1], FakeTokenizer(), label2id)
    malformed = dict(dataset[0])
    malformed["labels"] = malformed["labels"][:-1]

    with pytest.raises(ValueError, match="mảng subword không khớp"):
        PhoBERTCollator(pad_token_id=1)([malformed])


def test_length_grouped_batch_sampler_keeps_all_examples_and_groups_lengths():
    lengths = list(range(1, 21))
    sampler = LengthGroupedBatchSampler(
        lengths,
        batch_size=2,
        bucket_size_multiplier=100,
        shuffle=False,
    )
    batches = list(sampler)

    assert len(sampler) == 10
    assert sorted(index for batch in batches for index in batch) == list(range(20))
    assert all(
        abs(lengths[batch[0]] - lengths[batch[-1]]) <= 1
        for batch in batches
    )


def test_length_grouped_batch_sampler_shuffles_reproducibly_by_epoch():
    sampler_a = LengthGroupedBatchSampler([1, 4, 2, 8, 3, 7], 2, seed=13)
    sampler_b = LengthGroupedBatchSampler([1, 4, 2, 8, 3, 7], 2, seed=13)

    epoch_zero_a = list(sampler_a)
    epoch_zero_b = list(sampler_b)
    sampler_a.set_epoch(1)
    epoch_one = list(sampler_a)

    assert epoch_zero_a == epoch_zero_b
    assert epoch_one != epoch_zero_a
    assert sorted(index for batch in epoch_one for index in batch) == list(range(6))


def test_length_grouped_batch_sampler_validates_arguments():
    with pytest.raises(ValueError, match="batch_size"):
        LengthGroupedBatchSampler([1], 0)
    with pytest.raises(ValueError, match="độ dài"):
        LengthGroupedBatchSampler([0], 1)
