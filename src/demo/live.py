"""Chạy mô hình đã huấn luyện trên câu người dùng gõ vào (không huấn luyện, không sửa checkpoint).

Dùng lại đúng đường xử lý của lúc chấm điểm:
  - BiLSTM-CRF: `load_checkpoint` + `NERDataset` + `predict_tags` (như src/bilstm_crf/evaluate.py);
  - PhoBERT/XLM-R: tokenizer và mô hình từ thư mục checkpoint, `PhoBERTDataset` + `PhoBERTCollator` để căn nhãn
    vào subword đầu, `decode_word_predictions` để lấy nhãn mức token (như src/pretrained/evaluate.py).
Mỗi mô hình được nạp riêng và bắt lỗi riêng: một mô hình hỏng không làm hỏng các mô hình khác.
"""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from src.common.data import ROOT_DIR, load_labels

CHECKPOINT_DIR = ROOT_DIR / "checkpoints"


@dataclass
class LiveModel:
    name: str
    kind: str                    # "bilstm" hoặc "transformer"
    path: Path
    level: str                   # "word" hoặc "syllable"
    status: str = "chưa nạp"
    ok: bool = False
    _obj: dict = field(default_factory=dict, repr=False)


LIVE_MODELS = [
    LiveModel("BiLSTM-CRF · mức từ", "bilstm", CHECKPOINT_DIR / "bilstm-crf-word-seed42.pt", "word"),
    LiveModel("BiLSTM-CRF · mức âm tiết", "bilstm", CHECKPOINT_DIR / "bilstm-crf-syllable-seed42.pt", "syllable"),
    LiveModel("PhoBERT · mức từ", "transformer", CHECKPOINT_DIR / "phobert-word-seed42", "word"),
    LiveModel("XLM-R · mức âm tiết", "transformer", CHECKPOINT_DIR / "xlmr-syllable-seed43", "syllable"),
]


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load(model: LiveModel, device: torch.device) -> None:
    """Nạp một mô hình; ghi trạng thái vào `model.status` thay vì ném lỗi ra ngoài."""
    if not model.path.exists():
        model.ok, model.status = False, f"không có checkpoint trên máy ({model.path.relative_to(ROOT_DIR)})"
        return
    try:
        _, label2id, id2label = load_labels()
        if model.kind == "bilstm":
            from src.bilstm_crf.checkpoint import load_checkpoint
            net, word_vocab, char_vocab, ckpt = load_checkpoint(model.path, device)
            if ckpt["args"]["level"] != model.level:
                raise ValueError(f"checkpoint mức {ckpt['args']['level']}, mong đợi {model.level}")
            model._obj = dict(net=net, word_vocab=word_vocab, char_vocab=char_vocab, label2id=label2id, id2label=id2label)
        else:
            from transformers import AutoTokenizer
            from src.pretrained.model import create_token_classifier
            meta = json.loads((model.path / "training_args.json").read_text(encoding="utf-8"))
            if meta.get("level") != model.level:
                raise ValueError(f"checkpoint mức {meta.get('level')}, mong đợi {model.level}")
            # Như src/pretrained/evaluate.py: XLM-R lấy tokenizer gốc, PhoBERT lấy tokenizer lưu trong checkpoint.
            tok_src = meta["model_name"] if "xlm" in meta["model_name"].lower() else str(model.path)
            tokenizer = AutoTokenizer.from_pretrained(tok_src, use_fast=False)
            net = create_token_classifier(label2id, id2label, str(model.path)).to(device).eval()
            max_len = int(getattr(net.config, "max_position_embeddings", 514)) - 2
            model._obj = dict(net=net, tokenizer=tokenizer, label2id=label2id, id2label=id2label, max_len=max_len)
        model.ok, model.status = True, f"sẵn sàng ({device.type})"
    except Exception as exc:                     # noqa: BLE001 - hiển thị lỗi cho người dùng, không dừng app
        model.ok, model.status = False, f"lỗi khi nạp: {type(exc).__name__}: {exc}"


@torch.no_grad()
def predict(model: LiveModel, tokens: list[str], device: torch.device) -> tuple[list[str], float]:
    """Trả (nhãn BIO cho từng token, số giây chạy mô hình). Ném lỗi nếu mô hình chưa sẵn sàng."""
    if not model.ok:
        raise RuntimeError(model.status)
    o = model._obj
    dummy = [(tokens, ["O"] * len(tokens))]          # nhãn giả, chỉ để dựng dataset; không dùng khi dự đoán
    started = time.perf_counter()
    if model.kind == "bilstm":
        from src.bilstm_crf.dataset import NERDataset
        from src.bilstm_crf.train import make_eval_loader, predict_tags
        ds = NERDataset(dummy, o["word_vocab"], o["char_vocab"], o["label2id"])
        tags = predict_tags(o["net"], make_eval_loader(ds), o["id2label"], device)[0]
    else:
        from torch.utils.data import DataLoader
        from src.pretrained.dataset import PhoBERTCollator, PhoBERTDataset
        from src.pretrained.predictions import decode_word_predictions
        ds = PhoBERTDataset(dummy, o["tokenizer"], o["label2id"])
        if ds.lengths[0] > o["max_len"]:
            raise ValueError(f"câu dài {ds.lengths[0]} subword, vượt giới hạn {o['max_len']} của mô hình")
        batch = next(iter(DataLoader(ds, batch_size=1, collate_fn=PhoBERTCollator(o["tokenizer"].pad_token_id))))
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = o["net"](input_ids=batch["input_ids"].to(device),
                              attention_mask=batch["attention_mask"].to(device)).logits
        tags = decode_word_predictions(logits.float().cpu(), batch["word_start_positions"], o["id2label"])[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    return tags, time.perf_counter() - started
