"""Gọi Gemini API an toàn với hạn mức: giới hạn tốc độ, thử lại có kiểm soát, dừng sạch khi hết hạn mức ngày.

Vì sao cần: gói API đang dùng có hạn mức thấp (khoảng 15 lượt/phút, 500 lượt/ngày). Gọi bừa sẽ (1) dính lỗi 429 liên tục,
(2) đốt hết hạn mức ngày vào các lượt thử lại, (3) làm mất kết quả nếu chương trình sập giữa chừng. Nên:
- `RateLimiter`: giữ khoảng cách tối thiểu giữa hai lượt gọi theo số lượt/phút.
- `classify_error`: phân biệt lỗi hạn mức PHÚT (đợi rồi thử lại), hạn mức NGÀY (dừng, chạy tiếp hôm sau),
  lỗi tạm thời của máy chủ (thử lại có lùi dần) và lỗi cố định như sai khoá/sai tên mô hình (dừng ngay, không đốt lượt).
- `call_with_retry`: áp dụng các quy tắc trên cho một lệnh gọi. Nhận hàm gọi và hàm ngủ làm tham số để test được offline.
- Mọi lượt gọi (kể cả lỗi) ghi vào `logs/gemini_requests.jsonl` để đếm số lượt theo ngày hạn mức.
"""
import datetime as dt
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.common.data import ROOT_DIR

REQUEST_LOG = ROOT_DIR / "logs" / "gemini_requests.jsonl"


class QuotaExhausted(Exception):
    """Hết hạn mức NGÀY (hoặc ngân sách lượt đã đặt): dừng sạch, chạy tiếp ở lần sau."""


class FatalAPIError(Exception):
    """Lỗi không thử lại được (sai khoá, sai tên mô hình, yêu cầu sai...): dừng ngay để không đốt lượt."""


@dataclass
class CallResult:
    text: str | None
    prompt_tokens: int | None
    output_tokens: int | None
    latency_s: float


# ======================================================================================
# Phân loại lỗi
# ======================================================================================
def classify_error(code: int | None, message: str) -> tuple[str, float | None]:
    """Phân loại lỗi API thành (loại, số giây nên chờ).

    Loại: "daily" (hết hạn mức ngày), "minute" (hết hạn mức phút), "transient" (máy chủ quá tải/lỗi tạm), "fatal".
    """
    text = message or ""
    if code == 429 or "RESOURCE_EXHAUSTED" in text:
        # Tên hạn mức nằm trong thông báo lỗi, ví dụ "GenerateRequestsPerDayPerProjectPerModel-FreeTier".
        if "PerDay" in text or "per day" in text.lower():
            return "daily", None
        return "minute", _retry_seconds(text) or 30.0
    if code in (500, 502, 503, 504) or "UNAVAILABLE" in text or "DEADLINE_EXCEEDED" in text:
        return "transient", _retry_seconds(text)
    return "fatal", None


def _retry_seconds(text: str) -> float | None:
    """Lấy số giây chờ gợi ý trong thông báo lỗi ("retry in 12.3s" hoặc "retryDelay": "12s")."""
    m = re.search(r"retry in ([\d.]+)\s*s", text, flags=re.I) or re.search(r'retryDelay"?\s*[:=]\s*"?([\d.]+)s', text)
    return float(m.group(1)) if m else None


# ======================================================================================
# Giới hạn tốc độ và thử lại
# ======================================================================================
class RateLimiter:
    """Đảm bảo hai lượt gọi liên tiếp cách nhau ít nhất 60/rpm giây."""

    def __init__(self, rpm: float, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.interval = 60.0 / rpm
        self._clock, self._sleep = clock, sleep
        self._last: float | None = None

    def wait(self) -> None:
        now = self._clock()
        if self._last is not None and now - self._last < self.interval:
            self._sleep(self.interval - (now - self._last))
        self._last = self._clock()


def call_with_retry(call: Callable[[], CallResult], limiter: RateLimiter, *, max_retries: int = 5,
                    sleep: Callable[[float], None] = time.sleep, log: Callable[[str], None] = print) -> CallResult:
    """Gọi `call()` có giới hạn tốc độ và thử lại.

    `call` ném ngoại lệ có thuộc tính `.code` và nội dung lỗi (như `google.genai.errors.APIError`) khi thất bại.

    Raises:
        QuotaExhausted: hết hạn mức ngày.
        FatalAPIError: lỗi không thử lại được, hoặc đã thử lại quá `max_retries` lần.
    """
    last_error = ""
    for attempt in range(max_retries + 1):
        limiter.wait()
        try:
            return call()
        except (QuotaExhausted, FatalAPIError):
            raise
        except Exception as e:      # noqa: BLE001  (lỗi của SDK có nhiều lớp; ta phân loại theo mã và nội dung)
            code = getattr(e, "code", None)
            last_error = str(e)
            kind, wait = classify_error(code, last_error)
            if kind == "daily":
                raise QuotaExhausted(last_error[:400]) from e
            if kind == "fatal" or attempt == max_retries:
                raise FatalAPIError(f"[{code}] {last_error[:400]}") from e
            delay = (wait if wait is not None else 2.0 * 2 ** attempt) + 1.0   # +1 giây để chắc đã qua cửa sổ
            log(f"  lỗi {code} ({kind}), thử lại lần {attempt + 1}/{max_retries} sau {delay:.0f} giây")
            sleep(delay)
    raise FatalAPIError(last_error[:400])   # không tới được; để bộ kiểm tra kiểu yên tâm


# ======================================================================================
# Đếm số lượt theo "ngày hạn mức"
# ======================================================================================
def _quota_tz():
    """Múi giờ dùng để xác định "ngày hạn mức" của API.

    Theo tài liệu giới hạn tốc độ của Gemini API, hạn mức số lượt mỗi ngày đặt lại lúc nửa đêm giờ Thái Bình Dương.
    Nếu máy không có cơ sở dữ liệu múi giờ thì dùng UTC-8 cố định (lệch một giờ vào mùa hè).
    """
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo("America/Los_Angeles")
    except Exception:       # noqa: BLE001
        return dt.timezone(dt.timedelta(hours=-8))


def quota_day(ts: dt.datetime) -> dt.date:
    """Ngày hạn mức của một thời điểm (ts không có múi giờ được coi là giờ địa phương của máy)."""
    return ts.astimezone(_quota_tz()).date()


def requests_today(path: Path = REQUEST_LOG, now: dt.datetime | None = None) -> int:
    """Số lượt đã gọi (kể cả lượt lỗi) trong ngày hạn mức hiện tại, theo nhật ký cục bộ."""
    if not path.exists():
        return 0
    today = quota_day(now or dt.datetime.now())
    count = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                if quota_day(dt.datetime.fromisoformat(json.loads(line)["ts"])) == today:
                    count += 1
            except (ValueError, KeyError, json.JSONDecodeError):
                continue
    return count


def log_request(record: dict, path: Path = REQUEST_LOG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ======================================================================================
# Client Gemini
# ======================================================================================
class GeminiClient:
    """Bọc google-genai: một hàm `generate(...)` có giới hạn tốc độ, thử lại, và ghi nhật ký mỗi lượt."""

    def __init__(self, api_key: str, model: str, rpm: float = 13.0, tag: str = ""):
        from google import genai
        self._genai_client = genai.Client(api_key=api_key)
        self.model, self.tag = model, tag
        self.limiter = RateLimiter(rpm)
        self.calls_made = 0         # số lượt đã gửi trong lần chạy này (kể cả lượt lỗi)

    def generate(self, user_prompt: str, system: str, json_schema: dict | None = None) -> CallResult:
        from google.genai import types
        cfg = {"temperature": 0.0, "system_instruction": system}
        if json_schema is not None:
            cfg["response_mime_type"] = "application/json"
            cfg["response_json_schema"] = json_schema

        def one_call() -> CallResult:
            self.calls_made += 1
            rec = {"ts": dt.datetime.now().isoformat(timespec="seconds"), "model": self.model, "tag": self.tag}
            t0 = time.time()
            try:
                resp = self._genai_client.models.generate_content(
                    model=self.model, contents=user_prompt, config=types.GenerateContentConfig(**cfg))
            except Exception as e:      # noqa: BLE001
                rec.update(status=f"error {getattr(e, 'code', '?')}", error=str(e)[:600],
                           latency_s=round(time.time() - t0, 2))
                log_request(rec)
                raise
            um = resp.usage_metadata
            result = CallResult(resp.text, um.prompt_token_count, um.candidates_token_count, round(time.time() - t0, 2))
            rec.update(status="ok", prompt_tokens=result.prompt_tokens, output_tokens=result.output_tokens,
                       total_tokens=um.total_token_count, latency_s=result.latency_s)
            log_request(rec)
            return result

        return call_with_retry(one_call, self.limiter)
