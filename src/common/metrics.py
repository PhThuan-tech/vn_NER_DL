"""Metric đánh giá NER: precision / recall / F1 ở MỨC THỰC THỂ (entity-level).

Vì sao không tính accuracy theo token? Vì ~79% token là nhãn "O", mô hình đoán toàn "O" cũng
được ~79% accuracy mà không tìm được thực thể nào. Thay vào đó ta so sánh cả thực thể:

    Một thực thể dự đoán chỉ được tính ĐÚNG (true positive) khi trùng khớp hoàn toàn
    cả LOẠI lẫn RANH GIỚI (vị trí bắt đầu và kết thúc) với thực thể trong dữ liệu gốc.

    Ví dụ gold  : [Bệnh_viện Bạch_Mai |LOCATION]
         dự đoán: [Bệnh_viện |LOCATION] Bạch_Mai   -> sai ranh giới => vừa là FP vừa là FN.

Công thức (với TP/FP/FN là số thực thể đúng / dự đoán thừa / bị bỏ sót):
    precision = TP / (TP + FP)      recall = TP / (TP + FN)      F1 = 2PR / (P + R)

Có hai cách gộp điểm giữa các loại thực thể, báo cáo CẢ HAI:
    micro: cộng TP/FP/FN của mọi loại rồi mới tính -> bị loại nhiều mẫu (LOCATION...) chi phối.
    macro: tính F1 từng loại rồi lấy trung bình -> mọi loại có trọng số như nhau, lộ ra loại hiếm yếu.

Cách dùng (y_true, y_pred là danh sách các chuỗi nhãn BIO, mỗi câu một chuỗi):

    from src.common.metrics import compute_f1, format_report, flatten_metrics

    result = compute_f1(y_true, y_pred)
    print(format_report(result))               # bảng dễ đọc
    wandb.log(flatten_metrics(result, prefix="val"))   # log lên W&B với tên khoá phẳng

Kết quả đã được kiểm tra khớp với thư viện seqeval (xem tests/test_metrics.py).
"""
from collections import Counter

from src.common.data import bio_spans


def _prf(tp: int, fp: int, fn: int) -> dict:
    """Từ TP/FP/FN tính precision, recall, F1 (trả 0.0 thay vì lỗi chia cho 0)."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": tp + fn,   # số thực thể thật trong dữ liệu gốc
        "tp": tp, "fp": fp, "fn": fn,
    }


def compute_f1(
    y_true: list[list[str]],
    y_pred: list[list[str]],
    entity_types: list[str] | None = None,
) -> dict:
    """Tính precision/recall/F1 mức thực thể.

    Args:
        y_true: nhãn BIO gốc, mỗi phần tử là chuỗi nhãn của một câu.
        y_pred: nhãn BIO dự đoán, cùng số câu và cùng độ dài từng câu với y_true.
        entity_types: các loại cần báo cáo. Mặc định lấy mọi loại xuất hiện trong y_true hoặc y_pred.
            Truyền danh sách đầy đủ 10 loại nếu muốn macro-F1 tính cả loại mô hình bỏ sót hoàn toàn.

    Returns:
        {"micro": {...}, "macro": {...}, "per_type": {loại: {...}}} với mỗi {...} gồm
        precision, recall, f1, support (macro không có tp/fp/fn).
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"Số câu không khớp: y_true={len(y_true)}, y_pred={len(y_pred)}")

    tp, fp, fn = Counter(), Counter(), Counter()   # đếm riêng cho từng loại thực thể
    for i, (gold_tags, pred_tags) in enumerate(zip(y_true, y_pred)):
        if len(gold_tags) != len(pred_tags):
            raise ValueError(f"Câu {i}: độ dài nhãn không khớp ({len(gold_tags)} vs {len(pred_tags)})")

        # Mỗi thực thể là bộ (loại, bắt đầu, kết thúc); so sánh tập hợp = so khớp cả loại lẫn ranh giới.
        gold = set(bio_spans(gold_tags))
        pred = set(bio_spans(pred_tags))
        for span in gold & pred:
            tp[span[0]] += 1      # đoán đúng
        for span in pred - gold:
            fp[span[0]] += 1      # đoán thừa / sai loại / sai ranh giới
        for span in gold - pred:
            fn[span[0]] += 1      # bỏ sót

    types = sorted(entity_types) if entity_types is not None else sorted(set(tp) | set(fp) | set(fn))
    per_type = {t: _prf(tp[t], fp[t], fn[t]) for t in types}

    micro = _prf(sum(tp[t] for t in types), sum(fp[t] for t in types), sum(fn[t] for t in types))
    macro = {
        key: sum(m[key] for m in per_type.values()) / len(per_type) if per_type else 0.0
        for key in ("precision", "recall", "f1")
    }
    macro["support"] = micro["support"]
    return {"micro": micro, "macro": macro, "per_type": per_type}


def flatten_metrics(result: dict, prefix: str = "") -> dict[str, float]:
    """Làm phẳng kết quả của compute_f1 thành dict một cấp để log lên W&B.

    Ví dụ: flatten_metrics(result, "val") -> {"val/f1_micro": ..., "val/f1_macro": ...,
                                              "val/f1/LOCATION": ..., "val/precision_micro": ...}
    """
    p = f"{prefix}/" if prefix else ""
    flat = {}
    for avg in ("micro", "macro"):
        for key in ("precision", "recall", "f1"):
            flat[f"{p}{key}_{avg}"] = result[avg][key]
    for entity_type, m in result["per_type"].items():
        flat[f"{p}f1/{entity_type}"] = m["f1"]
    return flat


def format_report(result: dict) -> str:
    """Bảng kết quả dạng chữ (loại, precision, recall, f1, support) để in ra terminal / lưu log."""
    header = f"{'type':<22}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}"
    lines = [header, "-" * len(header)]
    for entity_type, m in sorted(result["per_type"].items(), key=lambda kv: -kv[1]["support"]):
        lines.append(f"{entity_type:<22}{m['precision']:>10.4f}{m['recall']:>10.4f}{m['f1']:>10.4f}{m['support']:>10d}")
    lines.append("-" * len(header))
    for avg in ("micro", "macro"):
        m = result[avg]
        lines.append(f"{avg + ' avg':<22}{m['precision']:>10.4f}{m['recall']:>10.4f}{m['f1']:>10.4f}{m['support']:>10d}")
    return "\n".join(lines)
