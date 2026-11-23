"""Khởi tạo mô hình pretrained cho gán nhãn chuỗi."""
import torch
from transformers import AutoModelForTokenClassification


DEFAULT_MODEL_NAME = "vinai/phobert-base-v2"


def create_token_classifier(
    label2id: dict[str, int],
    id2label: dict[int, str],
    model_name: str = DEFAULT_MODEL_NAME,
) -> torch.nn.Module:
    """Tải encoder pretrained an toàn với đầu phân loại theo nhãn dùng chung."""
    if len(label2id) != len(id2label):
        raise ValueError("label2id và id2label phải có cùng số lượng nhãn")
    if any(id2label.get(label_id) != label for label, label_id in label2id.items()):
        raise ValueError("label2id và id2label không phải hai ánh xạ nghịch đảo")

    return AutoModelForTokenClassification.from_pretrained(
        model_name,
        use_safetensors=True,
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label,
    )
