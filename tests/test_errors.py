"""Test cho src/common/errors.py (phân tích lỗi: đúng / sai biên / nhầm loại / bỏ sót / thừa).

Chạy: python -m pytest -q
"""
import pytest

from src.common.data import DATA_DIR, load_split
from src.common.errors import (KINDS, analyze, average, classify_sentence, format_markdown, pick_examples,
                               render_marked)
from src.common.metrics import compute_f1
from src.common.predictions import load_predictions, save_predictions

needs_data = pytest.mark.skipif(not (DATA_DIR / "word" / "train_word.conll").exists(),
                                reason="chưa tải dữ liệu (python scripts/download_data.py)")


def kinds(gold, pred):
    items, wrong = classify_sentence(gold, pred)
    return [(it.kind, it.direction) for it in items], wrong


# ---------------------------------------------------------------- từng loại lỗi
def test_correct_entity():
    out, wrong = kinds(["B-LOCATION", "I-LOCATION", "O"], ["B-LOCATION", "I-LOCATION", "O"])
    assert out == [("đúng", "")] and wrong == 0


def test_type_confusion_when_boundary_is_same_but_type_differs():
    items, _ = classify_sentence(["B-LOCATION", "I-LOCATION"], ["B-ORGANIZATION", "I-ORGANIZATION"])
    assert [(i.kind, i.gold[0], i.pred[0][0]) for i in items] == [("nhầm loại", "LOCATION", "ORGANIZATION")]


def test_missed_and_extra_entities():
    out, wrong = kinds(["B-AGE", "O", "O"], ["O", "O", "B-NAME"])
    assert sorted(k for k, _ in out) == ["bỏ sót", "thừa"] and wrong == 0


@pytest.mark.parametrize("gold,pred,direction", [
    (["B-LOCATION", "I-LOCATION", "I-LOCATION"], ["O", "B-LOCATION", "I-LOCATION"], "ngắn hơn"),   # dự đoán nằm trong gốc
    (["O", "B-LOCATION", "O"], ["B-LOCATION", "I-LOCATION", "I-LOCATION"], "dài hơn"),             # dự đoán trùm gốc
    (["B-LOCATION", "I-LOCATION", "O"], ["O", "B-LOCATION", "I-LOCATION"], "lệch"),                # chồng lấn một phần
    (["B-LOCATION", "I-LOCATION", "I-LOCATION"], ["B-LOCATION", "B-LOCATION", "I-LOCATION"], "tách"),  # chia thành hai
])
def test_boundary_errors_and_their_direction(gold, pred, direction):
    items, wrong = classify_sentence(gold, pred)
    boundary = [i for i in items if i.kind == "sai biên"]
    assert len(boundary) == 1 and boundary[0].direction == direction and boundary[0].same_type
    assert wrong >= 1                                           # dự đoán sai chồng lấn: không tính là "thừa"
    assert not [i for i in items if i.kind == "thừa"]


def test_boundary_error_with_different_type_is_flagged():
    items, _ = classify_sentence(["B-LOCATION", "I-LOCATION"], ["B-ORGANIZATION", "O"])
    assert items[0].kind == "sai biên" and items[0].same_type is False


def test_merged_gold_entities_are_each_a_boundary_error_but_one_wrong_prediction():
    gold = ["B-AGE", "B-AGE"]                                  # hai thực thể gốc liền nhau
    pred = ["B-AGE", "I-AGE"]                                  # bị gộp thành một dự đoán
    items, wrong = classify_sentence(gold, pred)
    assert [i.kind for i in items] == ["sai biên", "sai biên"] and wrong == 1


# ---------------------------------------------------------------- khớp với compute_f1 (hệ thức kiểm tra)
def _check_identities(rows):
    s = analyze(rows)
    f1 = compute_f1([r["gold"] for r in rows], [r["pred"] for r in rows])["micro"]
    assert s.kinds["đúng"] == f1["tp"]
    assert s.kinds["sai biên"] + s.kinds["nhầm loại"] + s.kinds["bỏ sót"] == f1["fn"]
    assert s.kinds["thừa"] + s.n_pred_wrong_overlap == f1["fp"]
    assert s.kinds["đúng"] + s.kinds["sai biên"] + s.kinds["nhầm loại"] + s.kinds["bỏ sót"] == s.n_gold
    return s


def test_counts_match_compute_f1_on_handmade_rows():
    rows = [
        {"idx": 0, "tokens": list("abcd"), "gold": ["B-AGE", "O", "B-NAME", "I-NAME"], "pred": ["B-AGE", "O", "B-NAME", "O"]},
        {"idx": 1, "tokens": list("abcd"), "gold": ["O", "O", "O", "O"], "pred": ["B-JOB", "O", "B-DATE", "I-DATE"]},
        {"idx": 2, "tokens": list("abcd"), "gold": ["B-LOCATION", "O", "B-GENDER", "O"], "pred": ["B-ORGANIZATION", "O", "O", "O"]},
    ]
    s = _check_identities(rows)
    assert s.kinds == {"đúng": 1, "sai biên": 1, "nhầm loại": 1, "bỏ sót": 1, "thừa": 2}   # đúng: chỉ AGE câu 0
    assert s.confusions == {("LOCATION", "ORGANIZATION"): 1} and s.boundary == {"ngắn hơn": 1}
    assert s.extra_by_type == {"JOB": 1, "DATE": 1}


@needs_data
@pytest.mark.parametrize("split", ["dev", "test"])
def test_counts_match_compute_f1_on_real_data_with_noisy_predictions(split, tmp_path):
    """Dự đoán 'nhiễu' xác định (xoá, đổi loại, dịch ranh giới) trên dữ liệu thật: các hệ thức vẫn phải đúng."""
    data = load_split(split, "word")
    rows = []
    for i, (tokens, gold) in enumerate(data[:600]):
        pred = list(gold)
        if i % 5 == 0:
            pred = ["O"] * len(gold)                                           # bỏ sót hết
        elif i % 5 == 1:
            pred = [t.replace("LOCATION", "ORGANIZATION") if t != "O" else t for t in gold]   # nhầm loại
        elif i % 5 == 2:
            pred = ["O"] + gold[:-1]                                           # dịch một vị trí: sai biên/thừa
        elif i % 5 == 3 and len(gold) > 2:
            pred[1] = "B-JOB"                                                  # thêm thực thể thừa/chồng lấn
        rows.append({"idx": i, "tokens": tokens, "gold": gold, "pred": pred})
    _check_identities(rows)


# ---------------------------------------------------------------- báo cáo, ví dụ, trung bình
def test_render_marked_marks_entities_and_removes_word_joiner():
    text = render_marked(["Bệnh_viện", "Chợ_Rẫy", "đông", "."], ["B-LOCATION", "I-LOCATION", "O", "O"])
    assert text == "[Bệnh viện Chợ Rẫy]<LOCATION> đông ."


def test_pick_examples_is_deterministic_short_and_diverse():
    rows = []
    for i in range(30):
        etype = ["LOCATION", "AGE", "NAME"][i % 3]
        rows.append({"idx": i, "tokens": list("abcdef")[:3 + i % 3], "gold": [f"B-{etype}"] + ["O"] * (2 + i % 3),
                     "pred": ["O"] * (3 + i % 3)})      # toàn bộ là "bỏ sót"
    a, b = pick_examples(rows, per_kind=3), pick_examples(rows, per_kind=3)
    assert a == b and len(a) == 3 and all(e["kind"] == "bỏ sót" for e in a)
    assert {e["key"] for e in a} == {"LOCATION", "AGE", "NAME"}          # đa dạng loại trước, không lặp loại


def test_average_over_seeds_and_markdown_report_has_all_sections():
    good = [{"idx": 0, "tokens": ["a", "b"], "gold": ["B-AGE", "O"], "pred": ["B-AGE", "O"]}]
    bad = [{"idx": 0, "tokens": ["a", "b"], "gold": ["B-AGE", "O"], "pred": ["O", "O"]}]
    avg = average([analyze(good), analyze(bad)])
    assert avg.kinds["đúng"] == 0.5 and avg.kinds["bỏ sót"] == 0.5 and avg.n_gold == 1
    text = format_markdown({"mô hình A": avg}, {"name": "A", "examples": pick_examples(bad)}, "(thử)")
    for heading in ("## 1. Cơ cấu lỗi", "## 2. Theo loại", "## 3. Cặp nhầm loại", "## 4. Hướng sai ranh giới", "## 5. Ví dụ minh hoạ"):
        assert heading in text
    assert all(k in text for k in ("Đúng", "Sai biên", "Nhầm loại", "Bỏ sót", "Thừa"))


@needs_data
def test_cli_style_pipeline_roundtrip_through_prediction_files(tmp_path):
    test = load_split("test", "word")[:50]
    path = tmp_path / "fake-word-seed42_test.jsonl"
    save_predictions(path, test, [g for _, g in test])                  # dự đoán hoàn hảo
    rows = load_predictions(path)
    s = _check_identities(rows)
    assert s.kinds["đúng"] == s.n_gold and all(s.kinds[k] == 0 for k in KINDS[1:])
