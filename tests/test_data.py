"""Test cho src/common/data.py.  Chạy: python -m pytest -q"""
import json

import pytest

from src.common.data import (
    DATA_DIR,
    SPLITS,
    bio_spans,
    build_label_list,
    ids_to_tags,
    load_dataset,
    load_labels,
    load_split,
    load_test_subset,
    read_conll,
    save_labels,
    tags_to_ids,
)


# ---------------------------------------------------------------- bio_spans
def test_bio_spans_basic():
    tags = ["O", "B-AGE", "B-NAME", "I-NAME", "O"]
    assert bio_spans(tags) == [("AGE", 1, 2), ("NAME", 2, 4)]


def test_bio_spans_entity_at_end_of_sentence():
    # Thực thể ở cuối câu vẫn phải được đóng lại.
    assert bio_spans(["O", "B-LOCATION", "I-LOCATION"]) == [("LOCATION", 1, 3)]


def test_bio_spans_no_entity_and_empty():
    assert bio_spans(["O", "O"]) == []
    assert bio_spans([]) == []


def test_bio_spans_two_adjacent_entities_same_type():
    # B- mới luôn bắt đầu thực thể mới, kể cả cùng loại.
    assert bio_spans(["B-PATIENT_ID", "B-PATIENT_ID"]) == [("PATIENT_ID", 0, 1), ("PATIENT_ID", 1, 2)]


def test_bio_spans_lenient_with_invalid_bio():
    # I- đứng đầu (thiếu B-) được coi là bắt đầu thực thể.
    assert bio_spans(["I-DATE", "I-DATE", "O"]) == [("DATE", 0, 2)]
    # I- khác loại với thực thể đang mở -> đóng thực thể cũ, mở thực thể mới.
    assert bio_spans(["B-DATE", "I-AGE"]) == [("DATE", 0, 1), ("AGE", 1, 2)]


# ---------------------------------------------------------------- read_conll
def test_read_conll(tmp_path):
    f = tmp_path / "mini.conll"
    # Có 2 dòng trống liên tiếp và KHÔNG có dòng trống ở cuối file.
    f.write_text("Bộ B-ORGANIZATION\nY_tế I-ORGANIZATION\nhọp O\n\n\nHà_Nội B-LOCATION\n", encoding="utf-8")
    sents = read_conll(f)
    assert sents == [
        (["Bộ", "Y_tế", "họp"], ["B-ORGANIZATION", "I-ORGANIZATION", "O"]),
        (["Hà_Nội"], ["B-LOCATION"]),
    ]


# ---------------------------------------------------------------- labels
def test_build_label_list_is_sorted_and_stable():
    assert build_label_list(["NAME", "AGE"]) == ["O", "B-AGE", "I-AGE", "B-NAME", "I-NAME"]


def test_save_and_load_labels_roundtrip(tmp_path):
    path = tmp_path / "labels.json"
    save_labels(["DATE", "AGE"], path)
    label_list, label2id, id2label = load_labels(path)
    assert label_list == ["O", "B-AGE", "I-AGE", "B-DATE", "I-DATE"]
    assert label2id["O"] == 0 and id2label[3] == "B-DATE"
    assert json.loads(path.read_text(encoding="utf-8"))["entity_types"] == ["AGE", "DATE"]


def test_tags_ids_roundtrip_and_unknown_tag():
    _, label2id, id2label = load_labels()
    tags = ["O", "B-AGE", "I-DATE"]
    assert ids_to_tags(tags_to_ids(tags, label2id), id2label) == tags
    with pytest.raises(KeyError):
        tags_to_ids(["B-KHONG_TON_TAI"], label2id)


def test_committed_labels_file_is_consistent():
    label_list, label2id, _ = load_labels()
    assert label_list[0] == "O"
    assert len(label_list) == 21            # 1 + 2 x 10 loại thực thể của PhoNER_COVID19
    assert len(set(label_list)) == len(label_list)
    assert label2id["O"] == 0


# ---------------------------------------------------------------- dữ liệu thật (bỏ qua nếu chưa tải)
needs_data = pytest.mark.skipif(not (DATA_DIR / "word" / "train_word.conll").exists(),
                                reason="Chưa tải dữ liệu: python scripts/download_data.py")


@needs_data
def test_real_data_sizes_and_labels_cover_all_tags():
    expected = {"train": 5027, "dev": 2000, "test": 3000}
    label_list, _, _ = load_labels()
    for level in ("word", "syllable"):
        data = load_dataset(level)
        for split in SPLITS:
            assert len(data[split]) == expected[split]
            for tokens, tags in data[split]:
                assert len(tokens) == len(tags)
                assert set(tags) <= set(label_list)   # mọi nhãn trong dữ liệu đều có trong labels.json


def test_test_subset_file_is_valid():
    import json
    from src.common.data import TEST_SUBSET_PATH
    payload = json.loads(TEST_SUBSET_PATH.read_text(encoding="utf-8"))
    idx = payload["indices"]
    assert payload["n"] == len(idx) == 500
    assert len(set(idx)) == 500                         # không trùng
    assert idx == sorted(idx)
    assert 0 <= min(idx) and max(idx) < payload["n_test_total"] == 3000


@needs_data
def test_test_subset_is_same_sentences_for_word_and_syllable():
    word, syl = load_split("test", "word"), load_split("test", "syllable")
    sub_w, sub_s = load_test_subset(word), load_test_subset(syl)
    assert len(sub_w) == len(sub_s) == 500
    # Hai mức token cùng câu: số thực thể (B-) giống nhau trên từng câu của tập con.
    for (_, wt), (_, st) in zip(sub_w, sub_s):
        assert sum(t.startswith("B-") for t in wt) == sum(t.startswith("B-") for t in st)
