"""Chấm một checkpoint BiLSTM-CRF đã huấn luyện trên val hoặc test, KHÔNG huấn luyện lại.

    python -m src.bilstm_crf.evaluate --run bilstm-crf-word-seed42 --split test      # chấm test (một lần!)
    python -m src.bilstm_crf.evaluate --run bilstm-crf-word-seed42 --split dev       # kiểm tra: phải ra đúng val F1 khi train

Quy trình đúng: (1) chạy nhiều cấu hình, chọn cấu hình theo VAL; (2) chỉ với cấu hình đã chọn mới chấm test.
Để không lỡ tay chấm test nhiều lần rồi chọn số đẹp, lệnh chấm test từ chối chạy nếu file dự đoán test của run
đó đã tồn tại, trừ khi thêm `--force`.

Kết quả: in báo cáo, lưu dự đoán `results/predictions/<run>_<val|test>.jsonl` (định dạng chung của nhóm) và số liệu
`results/metrics/<run>_<val|test>.json`.
"""
import argparse
import json
import os

import torch

from src.bilstm_crf.checkpoint import load_checkpoint
from src.bilstm_crf.dataset import NERDataset
from src.bilstm_crf.train import make_eval_loader, predict_tags
from src.common.data import ROOT_DIR, load_labels, load_split
from src.common.metrics import compute_f1, flatten_metrics, format_report
from src.common.predictions import save_predictions


def main() -> None:
    p = argparse.ArgumentParser(description="Chấm checkpoint BiLSTM-CRF trên val/test")
    p.add_argument("--run", required=True, help="tên run = tên file trong checkpoints/ (không có .pt)")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--wandb", action="store_true", help="log kết quả lên W&B (run mới tên <run>-eval-<split>)")
    p.add_argument("--force", action="store_true", help="cho phép chấm test lại dù đã có kết quả test của run này")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    split_name = "val" if args.split == "dev" else "test"
    pred_path = ROOT_DIR / "results" / "predictions" / f"{args.run}_{split_name}.jsonl"
    if args.split == "test" and pred_path.exists() and not args.force:
        raise SystemExit(f"Đã có kết quả test cho run này ({pred_path}). Chấm test lại làm mất ý nghĩa của tập test; "
                         f"nếu thật sự cần thì thêm --force.")

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    model, word_vocab, char_vocab, ckpt = load_checkpoint(ROOT_DIR / "checkpoints" / f"{args.run}.pt", device)
    level = ckpt["args"]["level"]
    _, label2id, id2label = load_labels()

    sentences = load_split(args.split, level)
    ds = NERDataset(sentences, word_vocab, char_vocab, label2id)
    pred = predict_tags(model, make_eval_loader(ds), id2label, device)
    result = compute_f1([tags for _, tags in sentences], pred)

    print(f"[{args.run}] mức {level}, epoch {ckpt['epoch']} (val micro-F1 lúc train = {ckpt['val_micro_f1']:.4f}), "
          f"chấm trên {args.split} ({len(sentences)} câu)")
    print(format_report(result))
    print(f"{split_name.upper()} micro-F1 = {result['micro']['f1']:.4f} | macro-F1 = {result['macro']['f1']:.4f}")

    save_predictions(pred_path, sentences, pred)
    metrics_path = ROOT_DIR / "results" / "metrics" / f"{args.run}_{split_name}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã lưu: {pred_path}\n        {metrics_path}")

    if args.wandb:
        import wandb
        from dotenv import load_dotenv
        load_dotenv()
        run = wandb.init(project=os.getenv("WANDB_PROJECT", "vi-ner-phoner"), entity=os.getenv("WANDB_ENTITY") or None,
                         name=f"{args.run}-eval-{split_name}", tags=["bilstm-crf", "eval", split_name],
                         config={"checkpoint_run": args.run, "level": level, "epoch": ckpt["epoch"]})
        run.log(flatten_metrics(result, split_name))
        run.finish()


if __name__ == "__main__":
    main()
