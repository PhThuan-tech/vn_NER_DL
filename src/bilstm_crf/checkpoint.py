"""Lưu và nạp checkpoint BiLSTM-CRF.

Một checkpoint phải tự chứa đủ để dựng lại ĐÚNG mô hình mà không cần chạy lại huấn luyện:
    - trọng số (`model`),
    - từ điển từ và ký tự (`word_itos`, `char_itos`): chỉ số id phải giống hệt lúc train,
    - tham số cấu hình (`args`): kích thước các lớp, có/không nhánh ký tự, có/không CRF.
Nhờ vậy `evaluate.py` chấm test từ checkpoint tốt nhất theo val mà không phải train lại.
"""
from pathlib import Path

import torch

from src.bilstm_crf.model import BiLSTMCRF
from src.bilstm_crf.vocab import Vocab


def save_checkpoint(path: str | Path, model: BiLSTMCRF, args: dict, epoch: int, val_micro_f1: float,
                    word_vocab: Vocab, char_vocab: Vocab) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "args": args, "epoch": epoch, "val_micro_f1": val_micro_f1,
                "word_itos": word_vocab.itos, "char_itos": char_vocab.itos}, path)


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[BiLSTMCRF, Vocab, Vocab, dict]:
    """Dựng lại (mô hình ở chế độ eval, từ điển từ, từ điển ký tự, dict checkpoint gốc)."""
    ckpt = torch.load(path, map_location=device)
    a = ckpt["args"]
    word_vocab, char_vocab = Vocab(ckpt["word_itos"]), Vocab(ckpt["char_itos"])
    n_tags = ckpt["model"]["proj.weight"].shape[0]          # số nhãn = số hàng của lớp Linear cuối
    model = BiLSTMCRF(len(word_vocab), len(char_vocab), n_tags, a["word_dim"], a["char_dim"], a["char_hidden"],
                      a["lstm_hidden"], a["dropout"],
                      use_char=not a.get("no_char", False), use_crf=not a.get("no_crf", False))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), word_vocab, char_vocab, ckpt
