"""Test giai đoạn 1 của BiLSTM-CRF: từ điển và Dataset.  Chạy: python -m pytest -q"""
import random

import pytest
import torch

from src.bilstm_crf.dataset import NERDataset, collate_fn
from src.bilstm_crf.vocab import PAD_ID, UNK_ID, build_char_vocab, build_word_vocab, normalize_word
from src.common.data import DATA_DIR, load_labels, load_split

SENTS = [
    (["Bệnh_nhân", "91", "ở", "Hà_Nội"], ["O", "B-PATIENT_ID", "O", "B-LOCATION"]),
    (["Bệnh_nhân", "17", "khỏi"], ["O", "B-PATIENT_ID", "O"]),
]
_, LABEL2ID, _ = load_labels()


def test_normalize_word_lowercases_and_zeroes_digits():
    assert normalize_word("Hà_Nội") == "hà_nội"
    assert normalize_word("91") == "00"
    assert normalize_word("T.T.B.") == "t.t.b."


def test_word_vocab_special_ids_and_digit_sharing():
    vocab, freq = build_word_vocab(SENTS)
    assert vocab.itos[PAD_ID] == "<PAD>" and vocab.itos[UNK_ID] == "<UNK>"
    assert vocab.encode("00") != UNK_ID              # "91" và "17" cùng thành "00"
    assert freq["00"] == 2 and freq["bệnh_nhân"] == 2
    assert vocab.encode("chưa_từng_thấy") == UNK_ID  # từ lạ -> UNK


def test_vocab_ids_are_deterministic():
    assert build_word_vocab(SENTS)[0].itos == build_word_vocab(list(reversed(SENTS)))[0].itos


def test_char_vocab_keeps_case_and_digits():
    cv = build_char_vocab(SENTS)
    # SENTS chỉ có "B" hoa (trong "Bệnh_nhân"), không có "b" thường -> hai ký tự được phân biệt
    assert cv.encode("B") != UNK_ID and cv.encode("b") == UNK_ID
    assert cv.encode("9") != UNK_ID


def test_collate_shapes_mask_and_padding():
    wv, freq = build_word_vocab(SENTS)
    cv = build_char_vocab(SENTS)
    ds = NERDataset(SENTS, wv, cv, LABEL2ID)
    batch = collate_fn([ds[0], ds[1]])
    assert batch["words"].shape == (2, 4)                    # câu dài nhất có 4 từ
    assert batch["chars"].shape[:2] == (2, 4)
    assert batch["mask"].tolist() == [[True] * 4, [True, True, True, False]]
    assert batch["lengths"].tolist() == [4, 3]
    assert batch["words"][1, 3].item() == PAD_ID             # ô đệm
    assert batch["char_lens"][1, 3].item() == 0
    assert batch["char_lens"][0, 0].item() == len("Bệnh_nhân")
    assert batch["tags"][0, 1].item() == LABEL2ID["B-PATIENT_ID"]


def test_unk_replacement_only_in_train_and_only_for_singletons():
    wv, freq = build_word_vocab(SENTS)
    cv = build_char_vocab(SENTS)
    random.seed(0)
    # "hà_nội" chỉ xuất hiện 1 lần trong SENTS -> với unk_prob=1 luôn bị thay khi train
    ds_train = NERDataset(SENTS, wv, cv, LABEL2ID, train=True, word_freq=freq, unk_prob=1.0)
    words, _, _ = ds_train[0]
    assert words[3] == UNK_ID                                # "hà_nội" (singleton)
    assert words[0] != UNK_ID                                # "bệnh_nhân" (xuất hiện 2 lần) không bị thay
    # Khi không train thì không bao giờ thay
    ds_eval = NERDataset(SENTS, wv, cv, LABEL2ID, train=False, word_freq=freq, unk_prob=1.0)
    assert ds_eval[0][0][3] != UNK_ID


needs_data = pytest.mark.skipif(not (DATA_DIR / "word" / "train_word.conll").exists(),
                                reason="Chưa tải dữ liệu: python scripts/download_data.py")


@needs_data
def test_real_data_vocab_and_batch():
    train = load_split("train", "word")
    wv, freq = build_word_vocab(train)
    cv = build_char_vocab(train)
    ds = NERDataset(train, wv, cv, LABEL2ID, train=True, word_freq=freq)
    batch = collate_fn([ds[i] for i in range(8)])
    assert batch["words"].dtype == torch.long
    assert int(batch["mask"].sum()) == sum(len(train[i][0]) for i in range(8))   # số ô thật = tổng số từ
    assert len(cv) < 400                                                         # EDA: ~176 ký tự khác nhau
