"""Kiểm tra phần xử lý văn bản và tô màu của demo (không nạp mô hình)."""
from src.demo.render import classify, entity_table, render
from src.demo.text import token_char_spans, tokenize_syllables, tokens_to_text


def test_tokens_to_text_word_and_syllable_give_same_text():
    w_text, w_spans = tokens_to_text(["Bệnh_viện", "Bạch_Mai", ","])
    s_text, _ = tokens_to_text(["Bệnh", "viện", "Bạch", "Mai", ","])
    assert w_text == s_text == "Bệnh viện Bạch Mai ,"
    assert w_text[w_spans[0][0]:w_spans[0][1]] == "Bệnh viện"


def test_token_char_spans_keep_original_text_and_punctuation():
    text = "Ngày 12/3, bệnh nhân đến Hà Nội."
    syl = tokenize_syllables(text)
    assert syl == ["Ngày", "12/3", ",", "bệnh", "nhân", "đến", "Hà", "Nội", "."]
    spans = token_char_spans(text, syl)
    assert [text[a:b] for a, b in spans] == syl
    words = ["Ngày", "12/3", ",", "bệnh_nhân", "đến", "Hà_Nội", "."]
    w_spans = token_char_spans(text, words)
    assert [text[a:b] for a, b in w_spans][3] == "bệnh nhân"


def test_token_char_spans_returns_none_when_tokens_do_not_match():
    assert token_char_spans("Hà Nội", ["Huế"]) is None


def test_classify_matches_entity_level_definitions():
    gold = ["B-LOCATION", "I-LOCATION", "O", "B-ORGANIZATION", "O", "B-JOB", "O"]
    pred = ["B-LOCATION", "O", "O", "B-LOCATION", "O", "O", "B-AGE"]
    ents, missed = classify(gold, pred)
    status = {span: st for span, st in ents}
    assert status[("LOCATION", 0, 1)] == "sai biên"          # cùng loại, chữ gần đúng nhưng thiếu một token
    assert status[("LOCATION", 3, 4)] == "nhầm loại"         # trùng ranh giới, khác loại
    assert status[("AGE", 6, 7)] == "thừa"
    assert missed == [("JOB", 5, 6)]


def test_classify_correct_and_empty():
    tags = ["B-NAME", "I-NAME", "O"]
    assert classify(tags, tags) == ([(("NAME", 0, 2), "đúng")], [])
    assert classify(["O", "O"], ["O", "O"]) == ([], [])


def test_render_preserves_text_and_escapes_html():
    text, spans = tokens_to_text(["<b>", "Hà_Nội"])
    out = render(text, spans, [(("LOCATION", 1, 2), None)])
    assert "&lt;b&gt;" in out and "Hà Nội" in out
    assert "<b>" not in out                                   # chữ người dùng không được thành thẻ HTML
    assert out.count("LOCATION") == 1
    assert "Không có thực thể" in entity_table(text, spans, [])
