"""Test nạp embedding huấn luyện trước (file giả nhỏ, không cần tải PhoW2V).  Chạy: python -m pytest -q"""
import zipfile

import numpy as np
import pytest
import torch

from src.bilstm_crf.embeddings import build_embedding_matrix, normalize_tone
from src.bilstm_crf.model import BiLSTMCRF
from src.bilstm_crf.vocab import PAD_ID, UNK_ID, Vocab

DIM = 4
VOCAB = Vocab(["<PAD>", "<UNK>", "hà_nội", "hòa_bình", "00", "chưa_có"])


def _line(word, vals):
    return word + " " + " ".join(str(v) for v in vals)


LINES = [
    "5 4",                                         # dòng tiêu đề "số_từ số_chiều"
    _line("Hà_Nội", [1, 1, 1, 1]),                 # chỉ có dạng viết hoa: vẫn phải khớp với "hà_nội"
    _line("hà_nội", [2, 2, 2, 2]),                 # dạng chữ thường: được ưu tiên hơn dạng viết hoa
    _line("hoà_bình", [3, 3, 3, 3]),               # khác kiểu dấu thanh với từ điển ("hòa_bình"): vẫn phải khớp
    _line("từ_khác", [9, 9, 9, 9]),                # không có trong từ điển
    "dòng hỏng thiếu số",                          # dòng sai định dạng: bị bỏ qua
]


def test_normalize_tone_unifies_both_spellings():
    assert normalize_tone("hòa_bình") == normalize_tone("hoà_bình")
    assert normalize_tone("thủy") == normalize_tone("thuỷ")
    assert normalize_tone("hà_nội") == "hà_nội"           # từ không liên quan: giữ nguyên


@pytest.mark.parametrize("as_zip", [False, True])
def test_build_matrix_matches_words_and_reports_coverage(tmp_path, as_zip):
    txt = tmp_path / "emb.txt"
    txt.write_text("\n".join(LINES), encoding="utf-8")
    path = txt
    if as_zip:
        path = tmp_path / "emb.zip"
        with zipfile.ZipFile(path, "w") as zf:
            zf.write(txt, "emb.txt")

    freq = {"hà_nội": 6, "hòa_bình": 2, "00": 10, "chưa_có": 2}
    mat, stats = build_embedding_matrix(path, VOCAB, dim=DIM, word_freq=freq)

    assert mat.shape == (len(VOCAB), DIM)
    assert mat[PAD_ID].abs().sum() == 0                                           # PAD = 0
    assert torch.allclose(mat[2], torch.full((DIM,), 2.0))                        # chữ thường thắng chữ hoa
    assert torch.allclose(mat[3], torch.full((DIM,), 3.0))                        # khớp dù khác kiểu dấu thanh
    assert not torch.allclose(mat[4], torch.zeros(DIM))                           # từ thiếu: khởi tạo ngẫu nhiên
    assert stats["found"] == 2 and stats["vocab_words"] == 4
    assert stats["type_coverage"] == pytest.approx(0.5)
    assert stats["token_coverage"] == pytest.approx((6 + 2) / 20)


def test_wrong_dimension_is_rejected(tmp_path):
    path = tmp_path / "emb.txt"
    path.write_text("\n".join(LINES), encoding="utf-8")
    with pytest.raises(ValueError):
        build_embedding_matrix(path, VOCAB, dim=7)


def test_model_loads_pretrained_weights_and_keeps_pad_zero():
    model = BiLSTMCRF(len(VOCAB), 10, 3, word_dim=DIM, char_dim=4, char_hidden=4, lstm_hidden=4)
    w = torch.ones(len(VOCAB), DIM)
    model.load_pretrained_word_embeddings(w)
    assert model.word_emb.weight[2].tolist() == [1.0] * DIM
    assert model.word_emb.weight[PAD_ID].abs().sum() == 0
    with pytest.raises(ValueError):
        model.load_pretrained_word_embeddings(torch.ones(3, 3))
