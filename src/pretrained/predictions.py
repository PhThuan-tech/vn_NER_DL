"""Đổi dự đoán subword thành chuỗi nhãn theo từ để tính metric NER."""
import torch


def decode_word_predictions(
    logits: torch.Tensor,
    word_start_positions: list[list[int]],
    id2label: dict[int, str],
) -> list[list[str]]:
    """Lấy nhãn argmax tại subword đầu mỗi từ, bỏ qua token đặc biệt và padding."""
    if logits.ndim != 3:
        raise ValueError(f"logits phải có 3 chiều [batch, sequence, labels], nhận {logits.ndim}")
    if logits.shape[0] != len(word_start_positions):
        raise ValueError(
            f"Số câu trong logits ({logits.shape[0]}) không khớp "
            f"word_start_positions ({len(word_start_positions)})"
        )

    predicted_ids = logits.argmax(dim=-1)
    predictions: list[list[str]] = []
    sequence_length = logits.shape[1]

    for row, positions in enumerate(word_start_positions):
        if any(position < 0 or position >= sequence_length for position in positions):
            raise ValueError(f"Câu {row}: vị trí subword đầu từ nằm ngoài logits")
        if len(set(positions)) != len(positions):
            raise ValueError(f"Câu {row}: vị trí subword đầu từ bị lặp")
        predictions.append(
            [id2label[label_id] for label_id in predicted_ids[row, positions].tolist()]
        )

    return predictions
