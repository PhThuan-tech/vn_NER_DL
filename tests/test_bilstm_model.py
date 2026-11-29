"""Test giai đoạn 3: mô hình BiLSTM-CRF.  Chạy: python -m pytest -q"""
import random

import pytest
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


def test_predict_tags_keeps_original_sentence_order():
    """Eval loader xếp câu theo độ dài; kết quả cuối phải vẫn đúng thứ tự câu gốc (khớp dự đoán từng câu riêng lẻ)."""
    from src.bilstm_crf.train import make_eval_loader, predict_tags
    model, _ = _make()
    wv, _ = build_word_vocab(SENTS)
    cv = build_char_vocab(SENTS)
    ds = NERDataset(SENTS, wv, cv, LABEL2ID)
    device = torch.device("cpu")
    got = predict_tags(model, make_eval_loader(ds, batch_size=2), ID2LABEL, device)
    model.eval()
    alone = [[ID2LABEL[i] for i in model.predict(collate_fn([ds[k]]))[0]] for k in range(len(SENTS))]
    assert got == alone


def _make_variant(**flags):
    torch.manual_seed(1)
    wv, _ = build_word_vocab(SENTS)
    cv = build_char_vocab(SENTS)
    ds = NERDataset(SENTS, wv, cv, LABEL2ID)
    batch = collate_fn([ds[i] for i in range(len(SENTS))])
    model = BiLSTMCRF(len(wv), len(cv), len(LABELS), word_dim=16, char_dim=8, char_hidden=8, lstm_hidden=16,
                      dropout=0.0, **flags)
    return model, batch


def test_ablation_variants_have_expected_parts_and_shapes():
    full, batch = _make_variant()
    no_char, _ = _make_variant(use_char=False)
    no_crf, _ = _make_variant(use_crf=False)
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(no_char) < n(full) and n(no_crf) < n(full)            # thiếu thành phần thì ít tham số hơn
    assert not hasattr(no_char, "char_lstm") and not hasattr(no_crf, "crf")
    for m in (no_char, no_crf):
        m.eval()
        assert [len(p) for p in m.predict(batch)] == [4, 3, 5]
        assert m.loss(batch).item() > 0


def test_ablation_variants_can_overfit():
    """Hai biến thể ablation vẫn học thuộc được 3 câu (đường ống đúng), không phải chỉ chạy không lỗi."""
    for flags in ({"use_char": False}, {"use_crf": False}):
        model, batch = _make_variant(**flags)
        opt = torch.optim.Adam(model.parameters(), lr=0.02)
        model.train()
        first = model.loss(batch).item()
        for _ in range(150):
            opt.zero_grad()
            loss = model.loss(batch)
            loss.backward()
            opt.step()
        assert loss.item() < 0.1 * first, flags
        model.eval()
        gold = [[ID2LABEL[i] for i in row[:k]] for row, k in zip(batch["tags"].tolist(), batch["lengths"].tolist())]
        pred = [[ID2LABEL[i] for i in p] for p in model.predict(batch)]
        assert compute_f1(gold, pred)["micro"]["f1"] > 0.99, flags


def test_eval_loss_is_mean_over_sentences_regardless_of_batching():
    """Val loss tính theo batch (câu xếp theo độ dài) phải bằng trung bình loss của từng câu riêng lẻ."""
    from src.bilstm_crf.train import eval_loss, make_eval_loader
    model, _ = _make()
    wv, _ = build_word_vocab(SENTS)
    cv = build_char_vocab(SENTS)
    ds = NERDataset(SENTS, wv, cv, LABEL2ID)
    model.eval()
    per_sentence = [model.loss(collate_fn([ds[k]])).item() for k in range(len(SENTS))]
    expected = sum(per_sentence) / len(per_sentence)
    for bs in (1, 2, 3):
        assert eval_loss(model, make_eval_loader(ds, batch_size=bs), torch.device("cpu")) == pytest.approx(expected, rel=1e-5)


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
