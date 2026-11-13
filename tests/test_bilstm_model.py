"""Test giai đoạn 3: mô hình BiLSTM-CRF.  Chạy: python -m pytest -q"""
import random

import torch

from src.bilstm_crf.dataset import NERDataset, collate_fn
from src.bilstm_crf.model import BiLSTMCRF
from src.bilstm_crf.vocab import build_char_vocab, build_word_vocab
from src.common.data import load_labels
from src.common.metrics import compute_f1

SENTS = [
    (["Bệnh_nhân", "91", "ở", "Hà_Nội"], ["O", "B-PATIENT_ID", "O", "B-LOCATION"]),
    (["Bệnh_nhân", "17", "khỏi"], ["O", "B-PATIENT_ID", "O"]),
    (["Bộ", "Y_tế", "họp", "tại", "Hà_Nội"], ["B-ORGANIZATION", "I-ORGANIZATION", "O", "O", "B-LOCATION"]),
]
LABELS, LABEL2ID, ID2LABEL = load_labels()


def _make(seed=0):
    torch.manual_seed(seed)
    random.seed(seed)
    wv, _ = build_word_vocab(SENTS)
    cv = build_char_vocab(SENTS)
    ds = NERDataset(SENTS, wv, cv, LABEL2ID)
    batch = collate_fn([ds[i] for i in range(len(SENTS))])
    model = BiLSTMCRF(len(wv), len(cv), len(LABELS), word_dim=16, char_dim=8, char_hidden=8, lstm_hidden=16, dropout=0.0)
    return model, batch


def test_emission_shape_and_prediction_lengths():
    model, batch = _make()
    model.eval()
    assert model.emissions(batch).shape == (3, 5, len(LABELS))             # (B, T, K)
    preds = model.predict(batch)
    assert [len(p) for p in preds] == [4, 3, 5]                           # độ dài = số từ thật, không tính ô đệm
    assert all(0 <= t < len(LABELS) for p in preds for t in p)


def test_prediction_independent_of_batch_padding():
    """Dự đoán một câu không được phụ thuộc vào việc nó nằm cùng batch với câu dài hơn."""
    model, batch = _make()
    model.eval()
    together = model.predict(batch)

    wv, _ = build_word_vocab(SENTS)
    cv = build_char_vocab(SENTS)
    ds = NERDataset(SENTS, wv, cv, LABEL2ID)
    alone = [model.predict(collate_fn([ds[i]]))[0] for i in range(len(SENTS))]
    assert together == alone


def test_can_overfit_tiny_dataset():
    """Kiểm tra toàn bộ đường ống học được: lặp lại trên 3 câu thì loss phải giảm mạnh và F1 đạt gần 1."""
    model, batch = _make(seed=1)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    model.train()
    first = model.loss(batch).item()
    for _ in range(150):
        opt.zero_grad()
        loss = model.loss(batch)
        loss.backward()
        opt.step()
    assert loss.item() < 0.1 * first

    model.eval()
    gold = [[ID2LABEL[i] for i in row[:n]] for row, n in zip(batch["tags"].tolist(), batch["lengths"].tolist())]
    pred = [[ID2LABEL[i] for i in p] for p in model.predict(batch)]
    assert compute_f1(gold, pred)["micro"]["f1"] > 0.99
