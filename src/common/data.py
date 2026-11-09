"""Đọc và xử lý dữ liệu PhoNER_COVID19 (định dạng CoNLL, nhãn BIO).

File này DÙNG CHUNG cho cả ba hướng làm (BiLSTM-CRF, PhoBERT/XLM-R, LLM few-shot)
nên chỉ chứa phần không phụ thuộc vào mô hình: đọc file, tách thực thể, quản lý danh sách nhãn.
Đừng thêm code riêng của một mô hình vào đây; hãy để trong thư mục của mô hình đó.

Cách dùng nhanh (chạy từ thư mục gốc của repo):

    from src.common.data import load_dataset, load_labels

    data = load_dataset("word")                 # {"train": [...], "dev": [...], "test": [...]}
    tokens, tags = data["train"][0]             # một câu = (danh sách token, danh sách nhãn)
    label_list, label2id, id2label = load_labels()

Ghi nhớ về dữ liệu:
- Mỗi file .conll có một dòng cho mỗi token ("token nhãn"), các câu cách nhau bằng một dòng trống.
- Có hai mức token: "word" (đã tách từ, các âm tiết của một từ nối bằng "_", ví dụ "bệnh_viện")
  và "syllable" (tách theo âm tiết). Hai mức có cùng số câu và cùng các thực thể.
- Nhãn theo lược đồ BIO: B-X = bắt đầu thực thể loại X, I-X = tiếp tục thực thể đó, O = ngoài thực thể.
"""
import json
from pathlib import Path

# Một câu = (danh sách token, danh sách nhãn BIO); hai danh sách luôn cùng độ dài.
Sentence = tuple[list[str], list[str]]

# ---- Đường dẫn mặc định (tính từ vị trí file này, nên chạy từ đâu cũng đúng) ----
# data.py nằm ở <gốc repo>/src/common/data.py  ->  parents[2] chính là thư mục gốc của repo.
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
LABELS_PATH = ROOT_DIR / "configs" / "labels.json"
TEST_SUBSET_PATH = ROOT_DIR / "configs" / "test_subset_500.json"

SPLITS = ("train", "dev", "test")
LEVELS = ("word", "syllable")


# ======================================================================================
# 1. Đọc dữ liệu
# ======================================================================================
def read_conll(path: str | Path) -> list[Sentence]:
    """Đọc một file .conll và trả về danh sách câu, mỗi câu là (tokens, tags).

    Ví dụ nội dung file:
        Bộ B-ORGANIZATION
        Y_tế I-ORGANIZATION
        thông_báo O
        <dòng trống>        <- kết thúc câu
    """
    sentences: list[Sentence] = []
    tokens: list[str] = []
    tags: list[str] = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                # Dòng trống = hết một câu. Bỏ qua nếu có nhiều dòng trống liên tiếp.
                if tokens:
                    sentences.append((tokens, tags))
                    tokens, tags = [], []
                continue
            # Tách từ bên phải để phòng trường hợp token có khoảng trắng; cột cuối luôn là nhãn.
            token, tag = line.rsplit(None, 1)
            tokens.append(token)
            tags.append(tag)

    # File có thể không kết thúc bằng dòng trống -> đừng làm mất câu cuối.
    if tokens:
        sentences.append((tokens, tags))
    return sentences


def load_split(split: str, level: str = "word", data_dir: str | Path = DATA_DIR) -> list[Sentence]:
    """Đọc một tập (train/dev/test) ở mức token `level` (word/syllable)."""
    if split not in SPLITS:
        raise ValueError(f"split phải là một trong {SPLITS}, nhận được {split!r}")
    if level not in LEVELS:
        raise ValueError(f"level phải là một trong {LEVELS}, nhận được {level!r}")

    path = Path(data_dir) / level / f"{split}_{level}.conll"
    if not path.exists():
        raise FileNotFoundError(f"Không thấy {path}. Hãy tải dữ liệu trước: python scripts/download_data.py")
    return read_conll(path)


def load_dataset(level: str = "word", data_dir: str | Path = DATA_DIR) -> dict[str, list[Sentence]]:
    """Đọc cả ba tập, trả về {"train": [...], "dev": [...], "test": [...]}."""
    return {split: load_split(split, level, data_dir) for split in SPLITS}


def load_test_subset(sentences: list[Sentence], path: str | Path = TEST_SUBSET_PATH) -> list[Sentence]:
    """Lấy 500 câu test CỐ ĐỊNH (dùng để so sánh LLM few-shot với các mô hình fine-tune).

    `sentences` là toàn bộ tập test (ví dụ load_split("test", level)); hàm trả về đúng các câu có
    chỉ số ghi trong configs/test_subset_500.json. Danh sách chỉ số dùng chung cho cả mức word và
    syllable vì hai phiên bản có cùng số câu và cùng thứ tự câu. Sinh lại file bằng
    `python scripts/make_test_subset.py` (bình thường không cần).
    """
    with open(path, encoding="utf-8") as f:
        indices: list[int] = json.load(f)["indices"]
    return [sentences[i] for i in indices]


# ======================================================================================
# 2. Tách thực thể từ nhãn BIO
# ======================================================================================
def bio_spans(tags: list[str]) -> list[tuple[str, int, int]]:
    """Tách các thực thể (span) từ một chuỗi nhãn BIO.

    Trả về danh sách (loại, bắt_đầu, kết_thúc); vị trí `kết_thúc` KHÔNG bao gồm
    (giống slicing của Python: tokens[bắt_đầu:kết_thúc] là các token của thực thể).

    Ví dụ:
        tags = ["O", "B-AGE", "B-NAME", "I-NAME", "O"]
        bio_spans(tags) == [("AGE", 1, 2), ("NAME", 2, 4)]

    Quy ước khi mô hình dự đoán chuỗi sai chuẩn BIO (rất hay gặp lúc mới huấn luyện):
    một nhãn I-X đứng sau O hoặc sau nhãn của loại khác được coi là BẮT ĐẦU một thực thể mới
    (không bỏ sót). Quy ước này giống thư viện seqeval nên điểm F1 so sánh được với các bài báo.
    """
    spans: list[tuple[str, int, int]] = []
    current_type: str | None = None   # loại thực thể đang mở (None = đang ở ngoài thực thể)
    start = 0

    # Thêm nhãn "O" giả ở cuối để thực thể cuối câu cũng được đóng lại.
    for i, tag in enumerate(list(tags) + ["O"]):
        # Điều kiện kết thúc thực thể đang mở: gặp O, hoặc B- (thực thể mới),
        # hoặc I- của một loại khác.
        closes = tag == "O" or tag.startswith("B-") or (tag.startswith("I-") and tag[2:] != current_type)
        if closes:
            if current_type is not None:
                spans.append((current_type, start, i))
                current_type = None
            if tag != "O":              # B-X hoặc I-X lạc loại -> mở thực thể mới tại vị trí i
                current_type, start = tag[2:], i
        # Còn lại: I-X cùng loại với thực thể đang mở -> thực thể kéo dài thêm, không làm gì.
    return spans


# ======================================================================================
# 3. Danh sách nhãn (label2id) dùng chung
# ======================================================================================
# Thứ tự nhãn QUAN TRỌNG: mô hình nào cũng phải dùng đúng thứ tự này để id khớp nhau
# (và khớp với checkpoint đã lưu). Vì vậy nó được cố định trong configs/labels.json
# thay vì tính lại mỗi lần chạy. File đó sinh bằng: python scripts/make_labels.py
def build_label_list(entity_types: list[str]) -> list[str]:
    """Từ danh sách loại thực thể -> danh sách nhãn BIO: ["O", "B-A", "I-A", "B-B", "I-B", ...].

    Các loại được sắp xếp theo bảng chữ cái để kết quả luôn giống nhau.
    Lưu ý: nhãn I-GENDER không xuất hiện trong dữ liệu (GENDER luôn dài 1 token) nhưng vẫn được
    giữ trong danh sách để mọi loại thực thể có đủ cặp B-/I-.
    """
    labels = ["O"]
    for entity_type in sorted(entity_types):
        labels += [f"B-{entity_type}", f"I-{entity_type}"]
    return labels


def save_labels(entity_types: list[str], path: str | Path = LABELS_PATH) -> list[str]:
    """Ghi danh sách nhãn ra file JSON (chỉ cần chạy khi đổi bộ dữ liệu)."""
    labels = build_label_list(entity_types)
    payload = {
        "entity_types": sorted(entity_types),
        "labels": labels,  # chỉ số trong danh sách này chính là id của nhãn
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return labels


def load_labels(path: str | Path = LABELS_PATH) -> tuple[list[str], dict[str, int], dict[int, str]]:
    """Đọc configs/labels.json, trả về (label_list, label2id, id2label)."""
    with open(path, encoding="utf-8") as f:
        label_list: list[str] = json.load(f)["labels"]
    label2id = {label: i for i, label in enumerate(label_list)}
    id2label = {i: label for label, i in label2id.items()}
    return label_list, label2id, id2label


def tags_to_ids(tags: list[str], label2id: dict[str, int]) -> list[int]:
    """["O", "B-AGE"] -> [0, 1]. Báo lỗi rõ ràng nếu gặp nhãn không có trong label2id."""
    try:
        return [label2id[t] for t in tags]
    except KeyError as e:
        raise KeyError(f"Nhãn {e} không có trong label2id; kiểm tra configs/labels.json") from None


def ids_to_tags(ids: list[int], id2label: dict[int, str]) -> list[str]:
    """[0, 1] -> ["O", "B-AGE"] (chiều ngược lại của tags_to_ids)."""
    return [id2label[i] for i in ids]
