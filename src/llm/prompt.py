"""Dựng prompt cho NER bằng LLM (zero-shot k=0 và few-shot k=5) trên PhoNER_COVID19.

Ý tưởng: bài toán NER được chuyển thành "đọc câu, liệt kê các thực thể kèm loại" dưới dạng JSON. Đầu ra LLM sau đó
được đọc và căn về token ở `src/llm/parse.py`. File này CHỈ dựng chuỗi prompt, không gọi mạng, nên test được offline.

Quyết định thiết kế (có lý do, ghi vào báo cáo):
- Câu đưa cho LLM là văn bản tự nhiên: ghép token, đổi "_" thành dấu cách ("Bệnh_viện" -> "Bệnh viện"). LLM không bị
  nhiễu bởi ký hiệu "_" của dữ liệu đã tách từ. Căn về token làm ở bước đọc đầu ra (không phụ thuộc cách tách).
- Định nghĩa 10 loại dựa trên QUY ƯỚC GÁN NHÃN THẬT của bộ dữ liệu (xem TYPE_GUIDE), không phải nghĩa thông thường.
  Ví dụ AGE chỉ gồm con số ("30" trong "30 tuổi"), PATIENT_ID chỉ gồm số ("431" trong "bệnh nhân 431"). Nếu không dặn,
  LLM sẽ trả "30 tuổi" và bị tính sai ranh giới dù hiểu đúng nghĩa.
- Ví dụ few-shot chọn CỐ ĐỊNH theo seed từ tập TRAIN (không bao giờ từ val/test), ưu tiên phủ nhiều loại, và danh
  sách chỉ số được trả về để ghi lại (cần cho tính tái lập).
"""
import json
import random

from src.common.data import Sentence
from src.llm.parse import ENTITY_TYPES

# Phiên bản prompt: ghi vào W&B/meta để biết kết quả ứng với prompt nào. v1 = bản đầu; v2 = sửa theo lỗi pilot 40 câu val
# (v1: F1 0,827 với k=5), mọi quy tắc mới đều được kiểm chứng bằng thống kê trên tập TRAIN (xem chú thích từng loại).
PROMPT_VERSION = "v2"

# Mô tả từng loại theo cách bộ dữ liệu gán nhãn (đã kiểm tra trên tập train).
TYPE_GUIDE: dict[str, str] = {
    "PATIENT_ID": 'mã/số thứ tự bệnh nhân, CHỈ phần số hoặc mã (ví dụ "431" trong "bệnh nhân 431"; không gồm chữ "bệnh nhân")',
    "NAME": 'tên người, thường là tên viết tắt chữ cái (ví dụ "N.T.D", "T.", "Q.") hoặc tên đầy đủ; không gồm xưng hô như "anh", "bà", "bệnh nhân"',
    "AGE": 'tuổi, CHỈ phần số (ví dụ "30" trong "30 tuổi"; không gồm chữ "tuổi"). Khoảng tuổi như "từ 21 - 85 tuổi" '
           'là HAI thực thể AGE riêng: "21" và "85"',
    "GENDER": 'giới tính (ví dụ "nam", "nữ", "đàn ông", "phụ nữ")',
    "JOB": 'nghề nghiệp (ví dụ "phi công", "điều dưỡng", "du học sinh", "lái xe")',
    "LOCATION": 'địa danh: quốc gia, tỉnh, thành phố, quận huyện, xã phường, đường phố, địa chỉ, và cả tên BỆNH VIỆN, phòng khám, '
                'khoa, Trung tâm Y tế (ví dụ "Đà Nẵng", "Việt Nam", "TP. HCM", "Bệnh viện Bạch Mai", "Trung tâm Y tế huyện Bình Đại"). '
                'GIỮ cả từ chỉ cấp hành chính đứng trước tên: "tỉnh Bến Tre", "huyện Đông Anh", "TP Hà Nội", "phố Yên Ninh", "quận 1". '
                'Tên khoa kèm bệnh viện là MỘT thực thể: "Khoa Nội thận Bệnh viện Đà Nẵng"',
    "ORGANIZATION": 'cơ quan, tổ chức, công ty, hãng (ví dụ "Bộ Y tế", "Sở Y tế", "Viện Vệ sinh Dịch tễ Trung ương", "Vietnam Airlines", '
                    '"Trung tâm Kiểm soát bệnh tật Hà Nội", "Ban chỉ đạo quốc gia phòng chống dịch"). KHÔNG dùng cho bệnh viện '
                    'và khoa (đó là LOCATION)',
    "SYMPTOM_AND_DISEASE": 'triệu chứng và bệnh (ví dụ "sốt", "ho", "khó thở", "viêm phổi", "tăng huyết áp"). KHÔNG gán tên virus hay '
                           'tên đại dịch như "COVID-19", "SARS-CoV-2", "nCoV" khi đứng riêng (bộ dữ liệu không gán nhãn chúng)',
    "TRANSPORTATION": 'mã hiệu phương tiện, chủ yếu số hiệu chuyến bay (ví dụ "VN54", "VJ1379", "VN 0054")',
    "DATE": 'ngày tháng, thường dạng số (ví dụ "27/7", "25 - 7", "tháng 3"; không gồm chữ "ngày")',
}
assert set(TYPE_GUIDE) == set(ENTITY_TYPES), "TYPE_GUIDE phải có đủ 10 loại trong configs/labels.json"


def sentence_text(tokens: list[str]) -> str:
    """Token -> văn bản tự nhiên cho LLM: bỏ "_" (nối âm tiết trong một từ), ghép bằng dấu cách."""
    return " ".join(t.replace("_", " ") for t in tokens)


def gold_entities(tokens: list[str], tags: list[str]) -> list[dict]:
    """Nhãn BIO -> danh sách thực thể {"text","type"} theo thứ tự xuất hiện (dùng làm ví dụ mẫu và để kiểm tra)."""
    from src.common.data import bio_spans
    return [{"text": sentence_text(tokens[s:e]), "type": t} for t, s, e in bio_spans(tags)]


def select_fewshot(train: list[Sentence], k: int, seed: int, max_tokens: int = 40) -> list[int]:
    """Chọn k câu ví dụ từ tập train: cố định theo seed, ưu tiên phủ nhiều loại thực thể.

    Cách chọn (tham lam): xáo trộn các câu ứng viên (câu ngắn vừa phải, có thực thể) bằng seed, rồi lần lượt
    chọn câu thêm được nhiều loại CHƯA có nhất. Cùng seed cho cùng danh sách; k=0 trả về danh sách rỗng.

    Returns:
        Danh sách chỉ số câu trong `train` (ghi lại khi chạy để báo cáo và tái lập).
    """
    if k <= 0:
        return []
    from src.common.data import bio_spans
    rng = random.Random(seed)
    candidates = [i for i, (tokens, tags) in enumerate(train)
                  if 8 <= len(tokens) <= max_tokens and any(t != "O" for t in tags)]
    rng.shuffle(candidates)
    type_sets = {i: {t for t, _, _ in bio_spans(train[i][1])} for i in candidates}
    chosen: list[int] = []
    covered: set[str] = set()
    for _ in range(k):
        # max giữ ứng viên đầu tiên khi bằng điểm -> kết quả xác định theo thứ tự đã xáo trộn.
        best = max((i for i in candidates if i not in chosen), key=lambda i: len(type_sets[i] - covered))
        chosen.append(best)
        covered |= type_sets[best]
    return chosen


def build_system_prompt() -> str:
    """Phần chỉ dẫn cố định: nhiệm vụ, định nghĩa 10 loại, quy tắc, định dạng JSON."""
    type_lines = "\n".join(f"- {name}: {desc}" for name, desc in TYPE_GUIDE.items())
    return (
        "Bạn là hệ thống nhận dạng thực thể có tên (NER) cho tin tức tiếng Việt về dịch COVID-19.\n"
        "Nhiệm vụ: đọc một câu và liệt kê MỌI thực thể thuộc đúng 10 loại dưới đây, theo quy ước gán nhãn của bộ dữ liệu "
        "PhoNER_COVID19.\n\n"
        f"Các loại thực thể:\n{type_lines}\n\n"
        "Quy tắc:\n"
        "1. Chỉ dùng đúng tên 10 loại ở trên (viết hoa, có dấu gạch dưới). Không tạo loại mới.\n"
        "2. \"text\" phải là đoạn LIÊN TIẾP trong câu, sao chép NGUYÊN VĂN, không sửa, không dịch, không thêm từ.\n"
        "3. Liệt kê MỖI lần xuất hiện của thực thể, theo thứ tự xuất hiện trong câu. Cùng một chuỗi xuất hiện hai lần thì "
        "liệt kê hai lần.\n"
        "4. Không gộp hai thực thể khác nhau thành một. Không đưa từ chỉ chức danh hay xưng hô vào thực thể "
        "(\"bệnh nhân\", \"anh\", \"bà\", \"ngày\", \"tuổi\") trừ khi phần mô tả loại ở trên nói là có.\n"
        "5. Câu không có thực thể thì trả về danh sách rỗng.\n\n"
        "Chỉ trả về JSON đúng định dạng, không giải thích:\n"
        '{"entities": [{"text": "...", "type": "LOẠI"}, ...]}'
    )


def build_user_prompt(tokens: list[str], examples: list[Sentence] | None = None) -> str:
    """Phần thay đổi theo câu: (tuỳ chọn) các ví dụ mẫu rồi câu cần gán nhãn. `examples` rỗng/None = zero-shot (k=0)."""
    parts = []
    if examples:
        parts.append("Ví dụ:")
        for ex_tokens, ex_tags in examples:
            answer = json.dumps({"entities": gold_entities(ex_tokens, ex_tags)}, ensure_ascii=False)
            parts.append(f"Câu: {sentence_text(ex_tokens)}\nKết quả: {answer}")
        parts.append("Bây giờ hãy làm với câu sau.")
    parts.append(f"Câu: {sentence_text(tokens)}\nKết quả:")
    return "\n\n".join(parts)


# Lược đồ JSON cho chế độ "đầu ra có cấu trúc" của API (nếu dùng), khớp với định dạng trong prompt.
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "type": {"type": "string", "enum": ENTITY_TYPES}},
                "required": ["text", "type"],
            },
        }
    },
    "required": ["entities"],
}
