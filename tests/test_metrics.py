"""Test cho src/common/metrics.py.  Chạy: python -m pytest -q"""
import random

import pytest

from src.common.metrics import compute_f1, flatten_metrics, format_report


def test_perfect_prediction():
    y = [["O", "B-AGE", "O"], ["B-NAME", "I-NAME", "O"]]
    r = compute_f1(y, y)
    assert r["micro"]["f1"] == 1.0 and r["macro"]["f1"] == 1.0
    assert r["per_type"]["NAME"]["support"] == 1


def test_missing_and_extra_entities():
    y_true = [["B-AGE", "O", "B-NAME"]]
    y_pred = [["B-AGE", "O", "O"]]          # bỏ sót NAME (FN), AGE đúng
    r = compute_f1(y_true, y_pred)
    assert r["micro"]["tp"] == 1 and r["micro"]["fn"] == 1 and r["micro"]["fp"] == 0
    assert r["micro"]["precision"] == 1.0 and r["micro"]["recall"] == 0.5
    assert r["per_type"]["NAME"]["f1"] == 0.0


def test_wrong_boundary_counts_as_error():
    # Đoán thiếu một token: ranh giới sai => vừa FP vừa FN, không được tính đúng.
    y_true = [["B-LOCATION", "I-LOCATION"]]
    y_pred = [["B-LOCATION", "O"]]
    r = compute_f1(y_true, y_pred)
    assert (r["micro"]["tp"], r["micro"]["fp"], r["micro"]["fn"]) == (0, 1, 1)


def test_wrong_type_counts_as_error():
    r = compute_f1([["B-AGE"]], [["B-DATE"]])
    assert r["micro"]["tp"] == 0
    assert r["per_type"]["AGE"]["fn"] == 1 and r["per_type"]["DATE"]["fp"] == 1


def test_no_entities_at_all_gives_zero_not_error():
    r = compute_f1([["O", "O"]], [["O", "O"]])
    assert r["micro"]["f1"] == 0.0 and r["macro"]["f1"] == 0.0


def test_entity_types_argument_includes_missed_types_in_macro():
    y_true = [["B-AGE", "B-NAME"]]
    y_pred = [["B-AGE", "O"]]
    r = compute_f1(y_true, y_pred, entity_types=["AGE", "NAME", "JOB"])   # JOB: không có gì cả
    assert set(r["per_type"]) == {"AGE", "NAME", "JOB"}
    assert r["macro"]["f1"] == pytest.approx(1 / 3)      # (1 + 0 + 0) / 3


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_f1([["O"]], [["O"], ["O"]])
    with pytest.raises(ValueError):
        compute_f1([["O", "O"]], [["O"]])


def test_flatten_and_format_report():
    r = compute_f1([["B-AGE", "O"]], [["B-AGE", "O"]])
    flat = flatten_metrics(r, prefix="val")
    assert flat["val/f1_micro"] == 1.0 and flat["val/f1/AGE"] == 1.0
    text = format_report(r)
    assert "AGE" in text and "micro avg" in text and "macro avg" in text


def _random_tags(rng, types, n):
    # Cố ý sinh cả chuỗi sai chuẩn BIO (I- đứng lẻ) để kiểm tra cách xử lý giống seqeval.
    pool = ["O"] * 4 + [f"{p}-{t}" for t in types for p in "BI"]
    return [rng.choice(pool) for _ in range(n)]


def test_matches_seqeval():
    seqeval = pytest.importorskip("seqeval.metrics")
    rng = random.Random(0)
    types = ["AGE", "DATE", "NAME"]
    y_true, y_pred = [], []
    for _ in range(300):
        n = rng.randint(1, 15)
        y_true.append(_random_tags(rng, types, n))
        y_pred.append(_random_tags(rng, types, n))

    ours = compute_f1(y_true, y_pred)
    assert ours["micro"]["precision"] == pytest.approx(seqeval.precision_score(y_true, y_pred))
    assert ours["micro"]["recall"] == pytest.approx(seqeval.recall_score(y_true, y_pred))
    assert ours["micro"]["f1"] == pytest.approx(seqeval.f1_score(y_true, y_pred))

    report = seqeval.classification_report(y_true, y_pred, output_dict=True)
    for t in types:
        assert ours["per_type"][t]["f1"] == pytest.approx(report[t]["f1-score"])
        assert ours["per_type"][t]["support"] == report[t]["support"]
