"""Huấn luyện và đánh giá BiLSTM-CRF trên PhoNER_COVID19.

Chạy từ THƯ MỤC GỐC repo (dùng `python -m`, dấu chấm, không có .py):

    python -m src.bilstm_crf.train                              # mức từ, seed 42, không log W&B
    python -m src.bilstm_crf.train --level syllable
    python -m src.bilstm_crf.train --wandb                      # log lên W&B (team vn_ner_dl)
    python -m src.bilstm_crf.train --overfit 32                 # kiểm tra nhanh: học thuộc 32 câu
    python -m src.bilstm_crf.train --eval-test                  # chấm thêm trên test (chỉ làm ở cuối!)

Quy trình mỗi epoch: huấn luyện trên train -> chấm F1 trên val -> nếu micro-F1 tốt nhất từ trước tới nay
thì lưu checkpoint -> nếu `patience` epoch liên tiếp không tốt hơn thì dừng sớm (early stopping).
Checkpoint được chọn theo VAL micro-F1; tập test không được dùng để chọn gì cả (chỉ chấm một lần ở cuối).
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.bilstm_crf.dataset import NERDataset, collate_fn
from src.bilstm_crf.model import BiLSTMCRF
from src.bilstm_crf.vocab import build_char_vocab, build_word_vocab
from src.common.data import ROOT_DIR, load_labels, load_split
from src.common.metrics import compute_f1, flatten_metrics, format_report
from src.common.predictions import save_predictions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Huấn luyện BiLSTM-CRF (NER tiếng Việt)")
    p.add_argument("--level", choices=["word", "syllable"], default="word", help="mức token của dữ liệu")
    p.add_argument("--seed", type=int, default=42)
    # Siêu tham số mô hình
    p.add_argument("--word-dim", type=int, default=100)
    p.add_argument("--char-dim", type=int, default=30)
    p.add_argument("--char-hidden", type=int, default=50, help="kích thước ẩn MỖI chiều của BiLSTM ký tự")
    p.add_argument("--lstm-hidden", type=int, default=128, help="kích thước ẩn MỖI chiều của BiLSTM từ")
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--unk-prob", type=float, default=0.5, help="xác suất thay từ hiếm (1 lần) bằng <UNK> khi train")
    # Huấn luyện
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5, help="dừng sớm sau chừng này epoch val F1 không tăng")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--clip", type=float, default=5.0, help="cắt gradient để tránh bùng nổ")
    # Chế độ chạy và đầu ra
    p.add_argument("--run-name", default=None, help="mặc định: bilstm-crf-<level>-seed<seed>")
    p.add_argument("--wandb", action="store_true", help="log lên W&B (cần WANDB_API_KEY trong .env)")
    p.add_argument("--eval-test", action="store_true", help="chấm thêm trên test ở cuối (chỉ làm khi đã chốt cấu hình)")
    p.add_argument("--overfit", type=int, default=0, metavar="N", help="kiểm tra: chỉ train trên N câu đầu, không early stopping")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)          # dùng cho việc thay từ hiếm bằng <UNK> trong dataset.py
    np.random.seed(seed)
    torch.manual_seed(seed)    # khởi tạo trọng số, dropout, xáo trộn batch
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def predict_tags(model: BiLSTMCRF, loader: DataLoader, id2label: dict[int, str], device: torch.device) -> list[list[str]]:
    """Dự đoán nhãn (chuỗi chữ) cho mọi câu của loader, theo ĐÚNG thứ tự câu (loader không xáo trộn)."""
    model.eval()                                   # tắt dropout khi dự đoán
    out: list[list[str]] = []
    for batch in loader:
        for ids in model.predict(to_device(batch, device)):
            out.append([id2label[i] for i in ids])
    return out


def main() -> None:
    args = parse_args()
    run_name = args.run_name or f"bilstm-crf-{args.level}-seed{args.seed}"
    set_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)

    # ---------------------------------------------------------------- 1. Dữ liệu
    label_list, label2id, id2label = load_labels()
    train_s = load_split("train", args.level)
    dev_s = load_split("dev", args.level)
    if args.overfit:
        train_s = train_s[:args.overfit]
        dev_s = train_s                               # chấm ngay trên chính các câu đang học
        args.patience = args.epochs                   # không dừng sớm

    word_vocab, word_freq = build_word_vocab(train_s)   # từ điển chỉ lập từ TRAIN
    char_vocab = build_char_vocab(train_s)
    train_ds = NERDataset(train_s, word_vocab, char_vocab, label2id, train=True, word_freq=word_freq, unk_prob=args.unk_prob)
    dev_ds = NERDataset(dev_s, word_vocab, char_vocab, label2id)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    dev_loader = DataLoader(dev_ds, batch_size=64, shuffle=False, collate_fn=collate_fn)

    # ---------------------------------------------------------------- 2. Mô hình
    model = BiLSTMCRF(len(word_vocab), len(char_vocab), len(label_list), args.word_dim, args.char_dim,
                      args.char_hidden, args.lstm_hidden, args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"[{run_name}] device={device} | train={len(train_s)} dev={len(dev_s)} câu | "
          f"từ điển: {len(word_vocab)} từ, {len(char_vocab)} ký tự | {n_params:,} tham số")

    run = None
    if args.wandb:
        import wandb
        from dotenv import load_dotenv
        load_dotenv()
        run = wandb.init(project=os.getenv("WANDB_PROJECT", "vi-ner-phoner"), entity=os.getenv("WANDB_ENTITY") or None,
                         name=run_name, tags=["bilstm-crf", args.level],
                         config={**vars(args), "n_params": n_params, "train_sentences": len(train_s)})

    # ---------------------------------------------------------------- 3. Huấn luyện
    ckpt_path = ROOT_DIR / "checkpoints" / f"{run_name}.pt"
    best_f1, best_epoch, bad_epochs, epoch_times = -1.0, 0, 0, []
    gold_dev = [tags for _, tags in dev_s]

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()                                 # bật dropout
        total_loss, n_sent = 0.0, 0
        for batch in train_loader:
            batch = to_device(batch, device)
            optimizer.zero_grad()
            loss = model.loss(batch)                  # NLL trung bình theo câu
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            total_loss += loss.item() * len(batch["lengths"])
            n_sent += len(batch["lengths"])
        train_loss = total_loss / n_sent
        epoch_times.append(time.time() - t0)

        val = compute_f1(gold_dev, predict_tags(model, dev_loader, id2label, device), entity_types=None)
        f1 = val["micro"]["f1"]
        print(f"epoch {epoch:2d} | train loss {train_loss:8.3f} | val micro-F1 {f1:.4f} | macro-F1 {val['macro']['f1']:.4f} "
              f"| {epoch_times[-1]:.1f}s")
        if run:
            run.log({"epoch": epoch, "train/loss": train_loss, "epoch_time_s": epoch_times[-1], **flatten_metrics(val, "val")})

        if f1 > best_f1:
            best_f1, best_epoch, bad_epochs = f1, epoch, 0
            if not args.overfit:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch, "val_micro_f1": f1,
                            "word_itos": word_vocab.itos, "char_itos": char_vocab.itos}, ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Dừng sớm: {args.patience} epoch liên tiếp val F1 không tăng.")
                break

    # ---------------------------------------------------------------- 4. Kết quả cuối với checkpoint TỐT NHẤT
    if not args.overfit:
        model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
    final_pred = predict_tags(model, dev_loader, id2label, device)
    final_val = compute_f1(gold_dev, final_pred)
    print(f"\nTốt nhất ở epoch {best_epoch}: val micro-F1 = {best_f1:.4f}")
    print(format_report(final_val))
    print(f"Thời gian trung bình mỗi epoch: {np.mean(epoch_times):.1f}s")

    if not args.overfit:
        pred_dir = ROOT_DIR / "results" / "predictions"
        save_predictions(pred_dir / f"{run_name}_val.jsonl", dev_s, final_pred)
        print(f"Đã lưu dự đoán val: {pred_dir / (run_name + '_val.jsonl')}")

        if args.eval_test:                            # CHỈ chạy một lần ở cuối, sau khi đã chốt cấu hình
            test_s = load_split("test", args.level)
            test_ds = NERDataset(test_s, word_vocab, char_vocab, label2id)
            test_pred = predict_tags(model, DataLoader(test_ds, batch_size=64, collate_fn=collate_fn), id2label, device)
            test_res = compute_f1([t for _, t in test_s], test_pred)
            print(f"\nTEST micro-F1 = {test_res['micro']['f1']:.4f} | macro-F1 = {test_res['macro']['f1']:.4f}")
            save_predictions(pred_dir / f"{run_name}_test.jsonl", test_s, test_pred)
            if run:
                run.log(flatten_metrics(test_res, "test"))

    summary = {"run": run_name, "best_epoch": best_epoch, "val_micro_f1": best_f1,
               "val_macro_f1": final_val["macro"]["f1"], "mean_epoch_time_s": float(np.mean(epoch_times)), "n_params": n_params}
    print("\n" + json.dumps(summary, ensure_ascii=False))
    if run:
        run.summary.update(summary)
        run.finish()


if __name__ == "__main__":
    main()
