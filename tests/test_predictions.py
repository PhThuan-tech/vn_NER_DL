"""Test cho src/common/predictions.py.  Chạy: python -m pytest -q"""
import pytest

from src.common.metrics import compute_f1
from src.common.predictions import load_predictions, save_predictions

SENTS = [
    (["Bộ", "Y_tế", "họp"], ["B-ORGANIZATION", "I-ORGANIZATION", "O"]),
    (["Hà_Nội"], ["B-LOCATION"]),
]
PRED = [["B-ORGANIZATION", "I-ORGANIZATION", "O"], ["O"]]


def test_roundtrip_keeps_vietnamese_and_order(tmp_path):
    path = tmp_path / "sub" / "run_val.jsonl"            # thư mục cha chưa tồn tại -> phải được tạo
    save_predictions(path, SENTS, PRED)
    rows = load_predictions(path)
    assert [r["idx"] for r in rows] == [0, 1]
    assert rows[0]["tokens"] == ["Bộ", "Y_tế", "họp"]
    assert rows[1]["gold"] == ["B-LOCATION"] and rows[1]["pred"] == ["O"]
    assert "Y_tế" in path.read_text(encoding="utf-8")    # không bị escape thành \uXXXX


def test_custom_indices_for_subset(tmp_path):
    path = tmp_path / "run_test.jsonl"
    save_predictions(path, SENTS, PRED, indices=[7, 2999])
    assert [r["idx"] for r in load_predictions(path)] == [7, 2999]


def test_saved_file_can_be_scored(tmp_path):
    path = tmp_path / "run_val.jsonl"
    save_predictions(path, SENTS, PRED)
    rows = load_predictions(path)
    r = compute_f1([x["gold"] for x in rows], [x["pred"] for x in rows])
    assert r["per_type"]["ORGANIZATION"]["f1"] == 1.0 and r["per_type"]["LOCATION"]["f1"] == 0.0


def test_rejects_mismatched_lengths(tmp_path):
    with pytest.raises(ValueError):
        save_predictions(tmp_path / "a.jsonl", SENTS, PRED[:1])            # thiếu câu
    with pytest.raises(ValueError):
        save_predictions(tmp_path / "b.jsonl", SENTS, [PRED[0], ["O", "O"]])  # sai độ dài một câu
    with pytest.raises(ValueError):
        save_predictions(tmp_path / "c.jsonl", SENTS, PRED, indices=[0])      # indices không khớp
