"""Test cho src/common/score.py (chấm trên 500 câu cố định, đổi mức word sang syllable, bảng nhiều seed).

Chạy: python -m pytest -q
"""
import pytest

from src.common.data import DATA_DIR, bio_spans, load_split
from src.common.metrics import compute_f1
from src.common.predictions import save_predictions
from src.common.score import (build_table, entity_types, infer_level, mean_std, score_file, score_rows, select_rows,
                              subset_indices, to_syllable_rows)

needs_data = pytest.mark.skipif(not (DATA_DIR / "word" / "train_word.conll").exists(),
                                reason="chưa tải dữ liệu (python scripts/download_data.py)")


def _rows(n=6):
    return [{"idx": i, "tokens": ["a", "b"], "gold": ["B-AGE", "O"], "pred": ["B-AGE", "O"]} for i in range(n)]


# ---------------------------------------------------------------- chọn tập con
def test_select_rows_filters_and_orders_by_requested_indices():
    rows = _rows(6)
    assert [r["idx"] for r in select_rows(rows, [4, 1])] == [4, 1]
    assert [r["idx"] for r in select_rows(list(reversed(rows)), None)] == [0, 1, 2, 3, 4, 5]


def test_select_rows_refuses_when_prediction_file_misses_sentences():
    with pytest.raises(ValueError, match="thiếu 2 câu"):
        select_rows(_rows(3), [0, 1, 5, 9])


def test_infer_level_from_run_name():
    assert infer_level("bilstm-crf-syllable-seed42_test.jsonl") == "syllable"
    assert infer_level("phobert-word-seed42_test.jsonl") == "word"
    assert infer_level("llm-k5-word-seed42_test.jsonl") == "word"


def test_mean_std_uses_sample_std_and_none_for_single_value():
    m, s = mean_std([0.90, 0.92, 0.94])
    assert abs(m - 0.92) < 1e-12 and abs(s - 0.02) < 1e-12        # độ lệch chuẩn mẫu (n-1)
    assert mean_std([0.9]) == (0.9, None)


def test_macro_uses_all_ten_types_even_when_some_are_absent():
    result = score_rows(_rows(2))
    assert set(result["per_type"]) == set(entity_types()) and len(entity_types()) == 10
    assert result["micro"]["f1"] == 1.0 and abs(result["macro"]["f1"] - 0.1) < 1e-12   # chỉ 1/10 loại có điểm


# ---------------------------------------------------------------- đổi mức word -> syllable (dữ liệu thật)
@needs_data
def test_subset_file_has_500_distinct_test_indices():
    idx = subset_indices()
    assert len(idx) == 500 == len(set(idx)) and max(idx) < len(load_split("test", "word"))


@needs_data
@pytest.mark.parametrize("split", ["dev", "test"])
def test_perfect_word_predictions_reach_the_conversion_ceiling_at_syllable_level(split):
    """Dự đoán mức từ HOÀN HẢO đổi sang âm tiết phải gần như tuyệt đối (trần khoảng 0,999 do hai bản dữ liệu khác nhau chút)."""
    words = load_split(split, "word")
    rows = [{"idx": i, "tokens": t, "gold": g, "pred": g} for i, (t, g) in enumerate(words)]
    result = score_rows(to_syllable_rows(rows, split))
    assert result["micro"]["f1"] >= 0.998


@needs_data
def test_converted_rows_use_original_syllable_gold_and_tokens():
    words = load_split("test", "word")
    syl = load_split("test", "syllable")
    i = 7
    rows = [{"idx": i, "tokens": words[i][0], "gold": words[i][1], "pred": words[i][1]}]
    out = to_syllable_rows(rows, "test")[0]
    assert out["tokens"] == syl[i][0] and out["gold"] == syl[i][1] and len(out["pred"]) == len(syl[i][0])


# ---------------------------------------------------------------- chấm file và bảng
@needs_data
def test_score_file_on_subset_matches_manual_compute_and_unit_rules(tmp_path):
    test = load_split("test", "word")
    idx = subset_indices()
    # Mô hình giả: dự đoán đúng hoàn toàn, nhưng lưu CẢ 3000 câu như mô hình fine-tune thật.
    path = tmp_path / "fake-word-seed42_test.jsonl"
    save_predictions(path, test, [g for _, g in test])
    full = score_file(path, split="test")
    sub = score_file(path, split="test", subset=idx)
    assert full["micro"]["f1"] == sub["micro"]["f1"] == 1.0
    assert sub["micro"]["support"] == compute_f1([test[i][1] for i in idx], [test[i][1] for i in idx])["micro"]["support"]
    assert score_file(path, split="test", subset=idx, unit="syllable")["micro"]["f1"] >= 0.998
    # Mô hình mức âm tiết không đổi ngược sang mức từ được.
    syl = load_split("test", "syllable")
    syl_path = tmp_path / "fake-syllable-seed42_test.jsonl"
    save_predictions(syl_path, syl, [g for _, g in syl])
    with pytest.raises(ValueError, match="mức âm tiết"):
        score_file(syl_path, split="test", unit="word")


@needs_data
def test_table_aggregates_seeds_and_reports_missing_ones(tmp_path):
    test = load_split("test", "word")
    gold = [g for _, g in test]
    # seed 42: đúng hoàn toàn; seed 43: xoá hết nhãn ở 1 câu có thực thể -> F1 giảm nhẹ; seed 44: không có file.
    broken = [list(g) for g in gold]
    victim = next(i for i, g in enumerate(gold) if bio_spans(g))
    broken[victim] = ["O"] * len(broken[victim])
    save_predictions(tmp_path / "fake-word-seed42_test.jsonl", test, gold)
    save_predictions(tmp_path / "fake-word-seed43_test.jsonl", test, broken)
    text = build_table(["fake-word", "absent-word"], seeds=[42, 43, 44], split="test", predictions_dir=tmp_path)
    assert "| fake-word | 2 |" in text and "±" in text
    assert "chỉ có seed [42, 43] (thiếu [44])" in text and "absent-word: không có file dự đoán" in text
