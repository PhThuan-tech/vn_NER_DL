"""Đọc dữ liệu PhoNER_COVID19 định dạng CoNLL (BIO)."""
from typing import List, Tuple

# TODO: đọc file .conll -> danh sách (tokens, tags)
# TODO: xây dựng label2id / id2label từ tập train
# TODO: Dataset/DataLoader dùng chung cho các hướng làm


def read_conll(path: str) -> List[Tuple[List[str], List[str]]]:
    """Đọc file .conll, trả về danh sách (tokens, tags)."""
    raise NotImplementedError("TODO")
