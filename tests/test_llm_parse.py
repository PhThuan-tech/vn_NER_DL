"""Test cho src/llm/parse.py và src/llm/prompt.py (không gọi mạng).  Chạy: python -m pytest -q"""
import json

import pytest

from src.common.data import DATA_DIR, SPLITS, bio_spans, load_dataset
from src.common.metrics import compute_f1
from src.llm.parse import ENTITY_TYPES, align_entities, parse_llm_output
from src.llm.prompt import (RESPONSE_SCHEMA, TYPE_GUIDE, build_system_prompt, build_user_prompt, gold_entities,
                            select_fewshot, sentence_text)


# ---------------------------------------------------------------- đọc JSON
def test_parse_plain_json():
    raw = '{"entities": [{"text": "Hà Nội", "type": "LOCATION"}, {"text": "sốt", "type": "SYMPTOM_AND_DISEASE"}]}'
    r = parse_llm_output(raw)
    assert r.json_ok and [e["type"] for e in r.entities] == ["LOCATION", "SYMPTOM_AND_DISEASE"]


def test_parse_code_fence_and_preamble():
    raw = 'Đây là kết quả:\n```json\n{"entities": [{"text": "nữ", "type": "GENDER"}]}\n```\nHết.'
    r = parse_llm_output(raw)
    assert r.json_ok and r.entities == [{"text": "nữ", "type": "GENDER"}]


def test_parse_bare_list_and_type_normalization():
    r = parse_llm_output('[{"text": "viêm phổi", "type": "symptom and disease"}, {"text": "A", "type": "name"}]')
    assert [e["type"] for e in r.entities] == ["SYMPTOM_AND_DISEASE", "NAME"]


def test_parse_drops_bad_items_but_keeps_good_ones():
    raw = json.dumps({"entities": [
        {"text": "Hà Nội", "type": "LOCATION"},
        {"text": "xyz", "type": "COLOR"},          # loại lạ
        {"text": "", "type": "NAME"},              # chuỗi rỗng
        {"type": "NAME"},                          # thiếu text
        "rác",                                     # sai kiểu
    ]})
    r = parse_llm_output(raw)
    assert r.json_ok and len(r.entities) == 1 and len(r.dropped) == 4


@pytest.mark.parametrize("raw", ["", "xin lỗi, tôi không biết", '{"entities": "không phải danh sách"}', '{"entities": [}'])
def test_parse_unreadable_output_is_flagged_not_crashing(raw):
    r = parse_llm_output(raw)
    assert not r.json_ok and r.entities == []


# ---------------------------------------------------------------- căn về token
def test_align_word_level_multi_syllable_tokens():
    tokens = ["Bệnh_nhân", "91", "nằm", "tại", "Bệnh_viện", "Chợ_Rẫy", "."]
    ents = [{"text": "91", "type": "PATIENT_ID"}, {"text": "Bệnh viện Chợ Rẫy", "type": "LOCATION"}]
    tags, rep = align_entities(tokens, ents)
    assert tags == ["O", "B-PATIENT_ID", "O", "O", "B-LOCATION", "I-LOCATION", "O"]
    assert rep.n_matched == 2 and rep.n_snapped == 0 and not rep.unmatched


def test_align_syllable_level_gives_same_entity():
    tokens = ["Bệnh", "viện", "Chợ", "Rẫy"]
    tags, _ = align_entities(tokens, [{"text": "Bệnh viện Chợ Rẫy", "type": "LOCATION"}])
    assert tags == ["B-LOCATION", "I-LOCATION", "I-LOCATION", "I-LOCATION"]


def test_align_repeated_mentions_are_assigned_in_order():
    tokens = ["Đà_Nẵng", "và", "Hà_Nội", "rồi", "lại", "Đà_Nẵng"]
    ents = [{"text": "Đà Nẵng", "type": "LOCATION"}, {"text": "Hà Nội", "type": "LOCATION"},
            {"text": "Đà Nẵng", "type": "LOCATION"}]
    tags, rep = align_entities(tokens, ents)
    assert tags == ["B-LOCATION", "O", "B-LOCATION", "O", "O", "B-LOCATION"] and rep.n_matched == 3


def test_align_prefers_token_aligned_match_over_substring():
    # "17" nằm trong "2017" (lệch ranh giới) và là token "17" (đúng ranh giới): phải chọn token "17".
    tokens = ["năm", "2017", "bệnh_nhân", "17"]
    tags, rep = align_entities(tokens, [{"text": "17", "type": "PATIENT_ID"}])
    assert tags == ["O", "O", "O", "B-PATIENT_ID"] and rep.n_snapped == 0


def test_align_snaps_to_whole_token_when_boundary_is_inside_a_word():
    tokens = ["Bệnh_viện_Đà_Nẵng"]
    tags, rep = align_entities(tokens, [{"text": "Đà Nẵng", "type": "LOCATION"}])
    assert tags == ["B-LOCATION"] and rep.n_snapped == 1


def test_align_reports_unmatched_and_overlap_instead_of_guessing():
    tokens = ["Hà_Nội", "nóng"]
    ents = [{"text": "Hà Nội", "type": "LOCATION"}, {"text": "Hà Nội", "type": "ORGANIZATION"},   # lần hai: đã hết chỗ
            {"text": "Huế", "type": "LOCATION"}]
    tags, rep = align_entities(tokens, ents)
    assert tags == ["B-LOCATION", "O"] and rep.n_matched == 1 and len(rep.unmatched) == 2


def test_align_is_robust_to_unicode_normalization_and_case():
    nfd = "Việt Nam"      # "Việt Nam" ở dạng tách dấu (NFD)
    tags, _ = align_entities(["Việt_Nam"], [{"text": nfd, "type": "LOCATION"}])
    assert tags == ["B-LOCATION"]
    tags, _ = align_entities(["VIỆT_NAM"], [{"text": "Việt Nam", "type": "LOCATION"}])
    assert tags == ["B-LOCATION"]       # khác hoa/thường vẫn khớp


def test_align_empty_entity_list_gives_all_O():
    tags, rep = align_entities(["a", "b"], [])
    assert tags == ["O", "O"] and rep.n_pred == 0


# ---------------------------------------------------------------- prompt
def test_system_prompt_defines_all_ten_types_and_json_format():
    prompt = build_system_prompt()
    assert len(ENTITY_TYPES) == 10 and set(TYPE_GUIDE) == set(ENTITY_TYPES)
    for t in ENTITY_TYPES:
        assert t in prompt
    assert '"entities"' in prompt
    assert RESPONSE_SCHEMA["properties"]["entities"]["items"]["properties"]["type"]["enum"] == ENTITY_TYPES


def test_sentence_text_removes_word_joiner():
    assert sentence_text(["Bệnh_viện", "Bạch_Mai", "."]) == "Bệnh viện Bạch Mai ."


def test_user_prompt_zero_shot_has_no_examples_and_few_shot_has():
    toks = ["Bà", "27", "tuổi"]
    zero = build_user_prompt(toks, None)
    assert "Ví dụ" not in zero and zero.endswith("Kết quả:")
    ex = [(["Nam", "30", "tuổi"], ["B-GENDER", "B-AGE", "O"])]
    few = build_user_prompt(toks, ex)
    assert "Ví dụ" in few and '"text": "Nam"' in few and few.endswith("Câu: Bà 27 tuổi\nKết quả:")


def test_gold_entities_roundtrip_text():
    toks, tags = ["Bệnh_nhân", "91", "ở", "Hà_Nội"], ["O", "B-PATIENT_ID", "O", "B-LOCATION"]
    assert gold_entities(toks, tags) == [{"text": "91", "type": "PATIENT_ID"}, {"text": "Hà Nội", "type": "LOCATION"}]


# ---------------------------------------------------------------- dữ liệu thật
needs_data = pytest.mark.skipif(not (DATA_DIR / "word" / "train_word.conll").exists(),
                                reason="chưa tải dữ liệu (python scripts/download_data.py)")


@needs_data
def test_select_fewshot_is_deterministic_covers_types_and_comes_from_train():
    train = load_dataset("word")["train"]
    a, b = select_fewshot(train, 5, seed=42), select_fewshot(train, 5, seed=42)
    assert a == b and len(set(a)) == 5 and all(0 <= i < len(train) for i in a)
    assert select_fewshot(train, 0, seed=42) == []
    assert select_fewshot(train, 5, seed=43) != a            # seed khác -> danh sách khác
    covered = {t for i in a for t, _, _ in bio_spans(train[i][1])}
    assert len(covered) >= 6                                  # 5 câu phủ ít nhất 6/10 loại


@needs_data
@pytest.mark.parametrize("level", ["word", "syllable"])
def test_roundtrip_gold_entities_to_tags_on_real_data(level):
    """Nhãn gốc -> chuỗi thực thể -> căn lại phải gần như trả đúng nhãn gốc: kiểm chứng bộ căn trên dữ liệu thật.

    Không đòi 100% vì có chuỗi lặp/chồng đặc biệt; nhưng thấp hơn 0,99 là bộ căn có vấn đề.
    """
    data = load_dataset(level)
    y_true, y_pred, unmatched = [], [], 0
    for split in SPLITS:
        for tokens, tags in data[split]:
            ents = gold_entities(tokens, tags)
            pred, rep = align_entities(tokens, ents)
            y_true.append(tags)
            y_pred.append(pred)
            unmatched += len(rep.unmatched)
    micro = compute_f1(y_true, y_pred)["micro"]["f1"]
    print(f"{level}: round-trip micro-F1 = {micro:.4f}, không khớp = {unmatched}")
    assert micro >= 0.99
