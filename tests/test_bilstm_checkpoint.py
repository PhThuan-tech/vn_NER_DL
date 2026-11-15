"""Test lưu/nạp checkpoint: mô hình nạp lại phải cho đúng dự đoán của mô hình gốc.  Chạy: python -m pytest -q"""
import pytest
import torch

from src.bilstm_crf.checkpoint import load_checkpoint, save_checkpoint
from src.bilstm_crf.dataset import NERDataset, collate_fn
from src.bilstm_crf.model import BiLSTMCRF
from src.bilstm_crf.vocab import build_char_vocab, build_word_vocab
from src.common.data import load_labels

SENTS = [
    (["Bệnh_nhân", "91", "ở", "Hà_Nội"], ["O", "B-PATIENT_ID", "O", "B-LOCATION"]),
    (["Bộ", "Y_tế", "họp", "tại", "Hà_Nội"], ["B-ORGANIZATION", "I-ORGANIZATION", "O", "O", "B-LOCATION"]),
]
LABELS, LABEL2ID, _ = load_labels()


@pytest.mark.parametrize("flags", [{}, {"no_char": True}, {"no_crf": True}])
def test_checkpoint_roundtrip_gives_identical_predictions(tmp_path, flags):
    torch.manual_seed(0)
    wv, _ = build_word_vocab(SENTS)
    cv = build_char_vocab(SENTS)
    args = {"word_dim": 16, "char_dim": 8, "char_hidden": 8, "lstm_hidden": 16, "dropout": 0.0, "level": "word", **flags}
    model = BiLSTMCRF(len(wv), len(cv), len(LABELS), 16, 8, 8, 16, 0.0,
                      use_char=not flags.get("no_char", False), use_crf=not flags.get("no_crf", False))
    # Cho trọng số khác khởi tạo ngẫu nhiên một chút để chắc chắn là "trọng số đã lưu" chứ không phải khởi tạo mới
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    ds = NERDataset(SENTS, wv, cv, LABEL2ID)
    batch = collate_fn([ds[0], ds[1]])
    for _ in range(20):
        opt.zero_grad()
        model.loss(batch).backward()
        opt.step()
    model.eval()
    expected = model.predict(batch)

    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, args, epoch=7, val_micro_f1=0.9, word_vocab=wv, char_vocab=cv)
    loaded, wv2, cv2, ckpt = load_checkpoint(path, torch.device("cpu"))

    assert wv2.itos == wv.itos and cv2.itos == cv.itos
    assert ckpt["epoch"] == 7
    assert not loaded.training                                   # nạp xong đã ở chế độ eval
    assert loaded.predict(batch) == expected


def test_old_checkpoint_without_ablation_keys_still_loads(tmp_path):
    """Checkpoint cũ (trước khi có cờ ablation) không có no_char/no_crf trong args: coi là mô hình đầy đủ."""
    wv, _ = build_word_vocab(SENTS)
    cv = build_char_vocab(SENTS)
    model = BiLSTMCRF(len(wv), len(cv), len(LABELS), 16, 8, 8, 16, 0.0)
    args = {"word_dim": 16, "char_dim": 8, "char_hidden": 8, "lstm_hidden": 16, "dropout": 0.0, "level": "word"}
    save_checkpoint(tmp_path / "old.pt", model, args, 1, 0.5, wv, cv)
    loaded, *_ = load_checkpoint(tmp_path / "old.pt", torch.device("cpu"))
    assert loaded.use_char and loaded.use_crf
