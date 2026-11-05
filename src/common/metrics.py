"""Metric đánh giá NER (entity-level F1 qua seqeval)."""
from typing import List

# TODO: precision / recall / F1 (micro, macro) theo entity
# TODO: báo cáo F1 theo từng loại thực thể


def compute_f1(y_true: List[List[str]], y_pred: List[List[str]]) -> dict:
    """Tính precision, recall, F1 mức thực thể."""
    raise NotImplementedError("TODO")
