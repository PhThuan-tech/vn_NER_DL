"""Test cho src/common/alignment.py.  Chạy: python -m pytest -q"""
import pytest

from src.common.alignment import word_to_syllable_tags
from src.common.data import DATA_DIR, SPLITS, load_dataset
from src.common.metrics import compute_f1


def test_basic_expansion_of_multi_syllable_words():
    tokens = ["Bệnh_nhân", "91", "tại", "Bệnh_viện", "Chợ_Rẫy"]
    tags = ["O", "B-PATIENT_ID", "O", "B-LOCATION", "I-LOCATION"]
    assert word_to_syllable_tags(tokens, tags) == [
        "O", "O",                      # Bệnh nhân
        "B-PATIENT_ID",                # 91
        "O",                           # tại
        "B-LOCATION", "I-LOCATION",    # Bệnh viện  (B- chỉ ở âm tiết đầu)
        "I-LOCATION", "I-LOCATION",    # Chợ Rẫy    (I- giữ I- cho mọi âm tiết)
    ]


def test_single_syllable_words_keep_tags():
    assert word_to_syllable_tags(["nữ", "27"], ["B-GENDER", "B-AGE"]) == ["B-GENDER", "B-AGE"]


def test_uses_given_syllable_tokens_when_tokenization_differs():
    # Bản từ tách "(" và "T.T.B." còn bản âm tiết giữ dính liền "(T.T.B." (ca có thật trong dev).
    word_tokens = ["964", "(", "T.T.B.", ",", "nữ"]
    word_tags = ["B-PATIENT_ID", "O", "B-NAME", "O", "B-GENDER"]
    syllable_tokens = ["964", "(T.T.B.", ",", "nữ"]
    assert word_to_syllable_tags(word_tokens, word_tags, syllable_tokens) == [
        "B-PATIENT_ID", "B-NAME", "O", "B-GENDER",   # thực thể NAME không bị mất
    ]


def test_length_matches_syllable_tokens():
    tokens, tags = ["Bộ", "Y_tế"], ["B-ORGANIZATION", "I-ORGANIZATION"]
    assert len(word_to_syllable_tags(tokens, tags)) == 3


def test_raises_when_sentences_differ():
    with pytest.raises(ValueError):
        word_to_syllable_tags(["Hà_Nội"], ["B-LOCATION"], ["Sài", "Gòn"])
    with pytest.raises(ValueError):
        word_to_syllable_tags(["a", "b"], ["O"])           # tokens và tags khác độ dài


needs_data = pytest.mark.skipif(not (DATA_DIR / "syllable" / "train_syllable.conll").exists(),
                                reason="Chưa tải dữ liệu: python scripts/download_data.py")


@needs_data
def test_real_data_word_to_syllable_matches_gold_closely():
    word, syl = load_dataset("word"), load_dataset("syllable")
    for split in SPLITS:
        y_true, y_pred = [], []
        for (wt, wg), (st, sg) in zip(word[split], syl[split]):
            pred = word_to_syllable_tags(wt, wg, st)       # không được raise ở bất kỳ câu nào
            assert len(pred) == len(sg)
            y_true.append(sg)
            y_pred.append(pred)
        # Trần điểm khi so sánh hai mức token: ~0,999 (chỉ vài chục câu hai bản gán nhãn lệch nhau).
        assert compute_f1(y_true, y_pred)["micro"]["f1"] >= 0.998
