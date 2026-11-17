"""Test cho src/llm/client.py và src/llm/run.py bằng bản giả của API (không gọi mạng, không tốn lượt).

Chạy: python -m pytest -q
"""
import datetime as dt
import json

import pytest

from src.common.data import DATA_DIR, load_split
from src.llm.client import (CallResult, FatalAPIError, QuotaExhausted, RateLimiter, call_with_retry, classify_error,
                            log_request, requests_today)
from src.llm.prompt import gold_entities, sentence_text
from src.llm.run import build_run_name, run_experiment


# ---------------------------------------------------------------- phân loại lỗi và thử lại
class ApiError(Exception):
    """Bản giả của google.genai.errors.APIError: có mã và nội dung."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def test_classify_error_kinds():
    assert classify_error(429, "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel-FreeTier")[0] == "daily"
    kind, wait = classify_error(429, "GenerateRequestsPerMinutePerProjectPerModel. Please retry in 12.5s.")
    assert kind == "minute" and wait == 12.5
    assert classify_error(429, "RESOURCE_EXHAUSTED")[0] == "minute"           # không nói rõ -> coi là hạn mức phút
    assert classify_error(503, "The model is overloaded")[0] == "transient"
    assert classify_error(400, "API key not valid")[0] == "fatal"
    assert classify_error(404, "model not found")[0] == "fatal"


def _limiter():
    return RateLimiter(rpm=1000, sleep=lambda s: None)          # không chờ thật trong test


def test_retry_after_minute_limit_waits_hinted_time_then_succeeds():
    calls, sleeps = [], []

    def call():
        calls.append(1)
        if len(calls) == 1:
            raise ApiError(429, "GenerateRequestsPerMinute... retry in 7s")
        return CallResult("ok", 1, 1, 0.1)

    out = call_with_retry(call, _limiter(), sleep=sleeps.append, log=lambda m: None)
    assert out.text == "ok" and len(calls) == 2 and sleeps == [8.0]            # 7 giây + 1 giây đệm


def test_daily_limit_stops_immediately_without_retrying():
    calls = []

    def call():
        calls.append(1)
        raise ApiError(429, "GenerateRequestsPerDayPerProjectPerModel-FreeTier exceeded")

    with pytest.raises(QuotaExhausted):
        call_with_retry(call, _limiter(), sleep=lambda s: None, log=lambda m: None)
    assert len(calls) == 1


def test_fatal_error_is_not_retried():
    calls = []

    def call():
        calls.append(1)
        raise ApiError(400, "API key not valid")

    with pytest.raises(FatalAPIError):
        call_with_retry(call, _limiter(), sleep=lambda s: None, log=lambda m: None)
    assert len(calls) == 1


def test_transient_error_retries_with_backoff_then_gives_up():
    calls, sleeps = [], []

    def call():
        calls.append(1)
        raise ApiError(503, "overloaded")

    with pytest.raises(FatalAPIError):
        call_with_retry(call, _limiter(), max_retries=3, sleep=sleeps.append, log=lambda m: None)
    assert len(calls) == 4 and sleeps == [3.0, 5.0, 9.0]                       # 2*2^i + 1 giây


def test_rate_limiter_spaces_calls_by_interval():
    now = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    lim = RateLimiter(rpm=15, clock=lambda: now[0], sleep=sleep)   # 4 giây một lượt
    lim.wait()
    now[0] += 1.0                                                  # 1 giây trôi qua, chưa đủ 4
    lim.wait()
    assert slept == [3.0]


def test_requests_today_counts_only_current_quota_day(tmp_path):
    path = tmp_path / "log.jsonl"
    now = dt.datetime(2026, 11, 17, 12, 0, 0)
    for delta_days in (0, 0, 0, 3):
        log_request({"ts": (now - dt.timedelta(days=delta_days)).isoformat(), "status": "ok"}, path)
    assert requests_today(path, now=now) == 3
    assert requests_today(tmp_path / "none.jsonl") == 0


# ---------------------------------------------------------------- chạy thí nghiệm với bản giả
needs_data = pytest.mark.skipif(not (DATA_DIR / "word" / "train_word.conll").exists(),
                                reason="chưa tải dữ liệu (python scripts/download_data.py)")


class FakeClient:
    """Trả về đáp án ĐÚNG (từ nhãn gốc) cho mọi câu; có thể ném QuotaExhausted sau một số lượt."""
    model = "fake-model"

    def __init__(self, split, level="word", fail_after=None):
        data = load_split(split, level)
        self.answers = {sentence_text(t): json.dumps({"entities": gold_entities(t, g)}, ensure_ascii=False) for t, g in data}
        self.fail_after, self.calls = fail_after, 0

    def generate(self, user_prompt, system, json_schema=None):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise QuotaExhausted("hết hạn mức ngày (giả)")
        self.calls += 1
        sentence = user_prompt.rsplit("Câu: ", 1)[1].rsplit("\nKết quả:", 1)[0]
        return CallResult(self.answers[sentence], 100, 20, 0.5)


def _run(tmp_path, client, **kw):
    params = dict(split="dev", k=5, n=6, results_dir=tmp_path, request_log=tmp_path / "log.jsonl", log=lambda m: None)
    params.update(kw)
    return run_experiment(client=client, **params)


@needs_data
def test_run_names_follow_team_convention():
    assert build_run_name(5, "word", 42, "test", None) == "llm-k5-word-seed42"
    assert build_run_name(0, "word", 42, "dev", 40) == "llm-k0-word-dev40-seed42"
    assert build_run_name(5, "word", 42, "dev", 40, tag="v2") == "llm-k5-word-dev40-v2-seed42"
    assert build_run_name(5, "word", 42, "dev", 40, tag="v2", sample_seed=1) == "llm-k5-word-dev40s1-v2-seed42"


@needs_data
def test_pilot_perfect_answers_give_near_perfect_f1_and_save_standard_files(tmp_path):
    out = _run(tmp_path, FakeClient("dev"))
    assert out["complete"] and out["result"]["micro"]["f1"] >= 0.99
    assert out["stats"]["json_fail"] == 0 and out["stats"]["mean_tokens_in"] == 100
    rows = [json.loads(line) for line in open(tmp_path / "predictions" / "llm-k5-word-dev6-seed42_val.jsonl", encoding="utf-8")]
    assert len(rows) == 6 and {"idx", "tokens", "gold", "pred"} <= set(rows[0])
    assert (tmp_path / "metrics" / "llm-k5-word-dev6-seed42_val.json").exists()
    assert len(json.loads((tmp_path / "llm" / "llm-k5-word-dev6-seed42_fewshot.json").read_text(encoding="utf-8"))) == 5


@needs_data
def test_resume_does_not_call_finished_sentences_again(tmp_path):
    first = FakeClient("dev", fail_after=3)
    out1 = _run(tmp_path, first)
    assert not out1["complete"] and out1["remaining"] == 3 and first.calls == 3
    assert not (tmp_path / "predictions").exists()                     # chưa đủ câu thì chưa chấm điểm
    second = FakeClient("dev")
    out2 = _run(tmp_path, second)
    assert out2["complete"] and second.calls == 3                      # chỉ gọi 3 câu còn lại


@needs_data
def test_daily_budget_stops_before_calling(tmp_path):
    log = tmp_path / "log.jsonl"
    for _ in range(5):
        log_request({"ts": dt.datetime.now().isoformat(), "status": "ok"}, log)
    client = FakeClient("dev")
    out = _run(tmp_path, client, daily_budget=5)
    assert not out["complete"] and client.calls == 0 and "ngân sách" in out["stopped"]


@needs_data
def test_changed_config_refuses_to_mix_with_old_cache(tmp_path):
    _run(tmp_path, FakeClient("dev", fail_after=2))
    other = FakeClient("dev")
    other.model = "another-model"
    with pytest.raises(SystemExit, match="Cache cũ"):
        _run(tmp_path, other)
    assert _run(tmp_path, other, restart=True)["complete"]            # --restart cho phép bắt đầu lại


@needs_data
def test_test_split_uses_the_fixed_500_and_is_scored_only_once(tmp_path):
    out = _run(tmp_path, FakeClient("test"), split="test", k=0, n=None)
    assert out["complete"] and out["stats"]["n_sentences"] == 500 and out["result"]["micro"]["f1"] >= 0.99
    rows = [json.loads(line) for line in open(tmp_path / "predictions" / "llm-k0-word-seed42_test.jsonl", encoding="utf-8")]
    assert len(rows) == 500 and max(r["idx"] for r in rows) > 500       # idx là chỉ số trong CẢ tập test 3000 câu
    with pytest.raises(SystemExit, match="Đã có kết quả test"):
        _run(tmp_path, FakeClient("test"), split="test", k=0, n=None)
