import pytest
import torch

from src.common.data import load_labels
from src.pretrained.predictions import decode_word_predictions


def test_decodes_only_first_subword_positions_into_word_labels():
    label_list, _, id2label = load_labels()
    location_id = label_list.index("B-LOCATION")
    age_id = label_list.index("B-AGE")
    logits = torch.zeros((2, 6, len(label_list)))
    logits[0, 1, location_id] = 5
    logits[0, 3, age_id] = 5
    logits[1, 2, location_id] = 5

    predictions = decode_word_predictions(logits, [[1, 3], [2]], id2label)

    assert predictions == [
        ["B-LOCATION", "B-AGE"],
        ["B-LOCATION"],
    ]


def test_rejects_logits_with_wrong_rank_or_batch_size():
    _, _, id2label = load_labels()
    with pytest.raises(ValueError, match="3 chiều"):
        decode_word_predictions(torch.zeros((2, 6)), [[], []], id2label)
    with pytest.raises(ValueError, match="không khớp"):
        decode_word_predictions(torch.zeros((2, 6, 21)), [[]], id2label)


def test_rejects_invalid_or_repeated_word_positions():
    _, _, id2label = load_labels()
    logits = torch.zeros((1, 3, len(id2label)))
    with pytest.raises(ValueError, match="nằm ngoài"):
        decode_word_predictions(logits, [[3]], id2label)
    with pytest.raises(ValueError, match="bị lặp"):
        decode_word_predictions(logits, [[1, 1]], id2label)
