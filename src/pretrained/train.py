"""Huấn luyện PhoBERT word-level và chọn checkpoint theo validation micro-F1."""
import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.common.data import ids_to_tags, load_labels, load_split
from src.common.metrics import compute_f1, flatten_metrics, format_report
from src.common.predictions import save_predictions
from src.pretrained.dataset import (
    LengthGroupedBatchSampler,
    PhoBERTBatch,
    PhoBERTCollator,
    PhoBERTDataset,
)
from src.pretrained.model import DEFAULT_MODEL_NAME, create_token_classifier
from src.pretrained.predictions import decode_word_predictions


_GIB = 1024**3


def _model_resource_config(
    model: torch.nn.Module, device: torch.device
) -> dict[str, int | float | str | None]:
    """Thông tin tham số và bộ nhớ để lưu cùng cấu hình W&B."""
    parameters = list(model.parameters())
    config: dict[str, int | float | str | None] = {
        "model_parameters_total": sum(parameter.numel() for parameter in parameters),
        "model_parameters_trainable": sum(
            parameter.numel() for parameter in parameters if parameter.requires_grad
        ),
        "gpu_name": None,
        "gpu_total_memory_gib": None,
        "gpu_memory_allocated_at_start_gib": None,
        "gpu_memory_reserved_at_start_gib": None,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        torch.cuda.reset_peak_memory_stats(device)
        config.update(
            {
                "gpu_name": properties.name,
                "gpu_total_memory_gib": properties.total_memory / _GIB,
                "gpu_memory_allocated_at_start_gib": (
                    torch.cuda.memory_allocated(device) / _GIB
                ),
                "gpu_memory_reserved_at_start_gib": (
                    torch.cuda.memory_reserved(device) / _GIB
                ),
            }
        )
    return config


def _gpu_peak_memory_config(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {}
    return {
        "gpu_peak_memory_allocated_gib": (
            torch.cuda.max_memory_allocated(device) / _GIB
        ),
        "gpu_peak_memory_reserved_gib": (
            torch.cuda.max_memory_reserved(device) / _GIB
        ),
    }


def _model_inputs(batch: PhoBERTBatch, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: batch[key].to(device)
        for key in ("input_ids", "attention_mask", "labels")
    }


def _forward(
    model: torch.nn.Module,
    batch: PhoBERTBatch,
    device: torch.device,
    use_fp16: bool,
) -> Any:
    with torch.autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=use_fp16,
    ):
        return model(**_model_inputs(batch, device))


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader[PhoBERTBatch],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_fp16: bool = False,
    max_grad_norm: float = 1.0,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> float:
    """Huấn luyện một epoch; trả loss trung bình theo số subword có nhãn."""
    amp_enabled = use_fp16 and device.type == "cuda"
    if scaler is None and amp_enabled:
        scaler = torch.cuda.amp.GradScaler()

    model.train()
    total_loss = 0.0
    total_labeled_tokens = 0

    for batch in dataloader:
        labeled_tokens = int(batch["labels"].ne(-100).sum().item())
        if labeled_tokens == 0:
            raise ValueError("Batch không có subword mang nhãn để tính loss")

        optimizer.zero_grad(set_to_none=True)
        outputs = _forward(model, batch, device, amp_enabled)
        loss = outputs.loss
        if loss is None or not torch.isfinite(loss):
            raise ValueError("Mô hình trả loss không hợp lệ")

        if scaler is None:
            loss.backward()
        else:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
            scaler.update()

        total_loss += float(loss.detach().item()) * labeled_tokens
        total_labeled_tokens += labeled_tokens

    if total_labeled_tokens == 0:
        raise ValueError("Dataloader train rỗng")
    return total_loss / total_labeled_tokens


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader[PhoBERTBatch],
    device: torch.device,
    id2label: dict[int, str],
    entity_types: list[str],
    use_fp16: bool = False,
) -> tuple[dict[str, Any], list[list[str]]]:
    """Đánh giá trên tập validation theo mức từ bằng entity-level F1."""
    amp_enabled = use_fp16 and device.type == "cuda"
    model.eval()
    if not hasattr(dataloader, "dataset"):
        if not dataloader:
            raise ValueError("Dataloader validation rỗng")
        raise TypeError("dataloader phải là torch.utils.data.DataLoader")
    dataset_size = len(dataloader.dataset)
    y_true: list[list[str] | None] = [None] * dataset_size
    y_pred: list[list[str] | None] = [None] * dataset_size

    for batch in dataloader:
        outputs = _forward(model, batch, device, amp_enabled)
        predictions = decode_word_predictions(
            outputs.logits.detach().float(),
            batch["word_start_positions"],
            id2label,
        )
        for row, (index, prediction) in enumerate(
            zip(batch["example_indices"], predictions)
        ):
            if index < 0 or index >= dataset_size or y_pred[index] is not None:
                raise ValueError(f"Chỉ số câu validation không hợp lệ hoặc bị lặp: {index}")
            y_pred[index] = prediction
            word_count = int(batch["word_attention_mask"][row].sum().item())
            labels = batch["word_labels"][row]
            y_true[index] = ids_to_tags(labels[:word_count].tolist(), id2label)

    if dataset_size == 0:
        raise ValueError("Dataloader validation rỗng")
    if any(tags is None for tags in y_true) or any(tags is None for tags in y_pred):
        raise ValueError("Không nhận được dự đoán cho toàn bộ câu validation")
    ordered_y_true = [tags for tags in y_true if tags is not None]
    ordered_y_pred = [tags for tags in y_pred if tags is not None]
    result = compute_f1(ordered_y_true, ordered_y_pred, entity_types=entity_types)
    return result, ordered_y_pred


def save_best_checkpoint(
    model: torch.nn.Module,
    tokenizer: Any,
    checkpoint_dir: str | Path,
    metadata: dict[str, Any],
) -> None:
    """Lưu model/tokenizer theo định dạng có thể nạp lại bằng from_pretrained."""
    path = Path(checkpoint_dir)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    with open(path / "training_args.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
        file.write("\n")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
    return torch.device(device_name)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train PhoBERT or XLM-R for Vietnamese NER."
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=4,
        help="Batch size for validation/test; larger values reduce forward passes",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Compute device; use cpu to avoid GPU load",
    )
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--predictions-dir", type=Path, default=Path("results/predictions"))
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb", action="store_true", help="Log metrics to Weights & Biases")
    parser.add_argument(
        "--eval-test",
        action="store_true",
        help="Evaluate test once after validation checkpoint selection",
    )
    parser.add_argument(
        "--level",
        choices=("word", "syllable"),
        default="word",
        help="Input level: word for PhoBERT, syllable for XLM-R",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.eval_batch_size < 1 or args.patience < 1:
        raise ValueError("epochs, batch-size, eval-batch-size và patience phải >= 1")
    if args.learning_rate <= 0:
        raise ValueError("learning-rate phải > 0")

    seed = args.seed
    model_name_lower = args.model_name.lower()
    if "phobert" in model_name_lower:
        model_short_name = "phobert"
    elif "xlm-roberta" in model_name_lower or "xlmr" in model_name_lower:
        model_short_name = "xlmr"
    else:
        model_short_name = "pretrained"
    run_name = f"{model_short_name}-{args.level}-seed{seed}"
    checkpoint_dir = args.checkpoint_dir or Path("checkpoints") / run_name
    predictions_path = args.predictions_dir / f"{run_name}_val.jsonl"
    _set_seed(seed)

    device = _resolve_device(args.device)
    use_fp16 = bool(args.fp16 and device.type == "cuda")
    label_list, label2id, id2label = load_labels()
    entity_types = [label[2:] for label in label_list if label.startswith("B-")]

    print(f"Device: {device}; fp16: {use_fp16}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=False)
    collator = PhoBERTCollator(pad_token_id=tokenizer.pad_token_id)
    train_sentences = load_split("train", args.level)
    dev_sentences = load_split("dev", args.level)
    train_dataset = PhoBERTDataset(train_sentences, tokenizer, label2id)
    dev_dataset = PhoBERTDataset(dev_sentences, tokenizer, label2id)
    train_batch_sampler = LengthGroupedBatchSampler(
        train_dataset.lengths,
        args.batch_size,
        seed=seed,
        shuffle=True,
    )
    eval_batch_sampler = LengthGroupedBatchSampler(
        dev_dataset.lengths,
        args.eval_batch_size,
        shuffle=False,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_batch_sampler,
        collate_fn=collator,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_sampler=eval_batch_sampler,
        collate_fn=collator,
    )
    model = create_token_classifier(label2id, id2label, args.model_name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.cuda.amp.GradScaler() if use_fp16 else None

    wandb_run = None
    if args.wandb:
        from dotenv import load_dotenv
        import wandb

        load_dotenv()
        resource_config = _model_resource_config(model, device)
        wandb_run = wandb.init(
            project=os.getenv("WANDB_PROJECT", "vi-ner-phoner"),
            entity=os.getenv("WANDB_ENTITY") or None,
            name=run_name,
            config={
                "model": args.model_name,
                "level": args.level,
                "seed": seed,
                "device": device.type,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "eval_batch_size": args.eval_batch_size,
                "learning_rate": args.learning_rate,
                "patience": args.patience,
                "fp16": use_fp16,
                **resource_config,
            },
            tags=[model_short_name, args.level],
        )

    best_f1 = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0
    epoch_seconds: list[float] = []

    try:
        for epoch in range(1, args.epochs + 1):
            train_batch_sampler.set_epoch(epoch - 1)
            started_at = time.perf_counter()
            train_loss = train_one_epoch(
                model, train_loader, optimizer, device, use_fp16, scaler=scaler
            )
            metrics, predictions = evaluate(
                model,
                dev_loader,
                device,
                id2label,
                entity_types,
                use_fp16,
            )
            elapsed = time.perf_counter() - started_at
            epoch_seconds.append(elapsed)
            val_f1 = metrics["micro"]["f1"]

            print(f"\nEpoch {epoch}/{args.epochs} - {elapsed:.1f}s - train loss {train_loss:.4f}")
            print(format_report(metrics))

            if wandb_run is not None:
                import wandb

                wandb.log(
                    {
                        "epoch": epoch,
                        "train/loss": train_loss,
                        "epoch_seconds": elapsed,
                        **flatten_metrics(metrics, prefix="val"),
                    },
                    step=epoch,
                )

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_epoch = epoch
                epochs_without_improvement = 0
                save_best_checkpoint(
                    model,
                    tokenizer,
                    checkpoint_dir,
                    {
                        "model_name": args.model_name,
                        "level": args.level,
                        "seed": seed,
                        "best_epoch": best_epoch,
                        "best_val_micro_f1": best_f1,
                        "epoch_seconds": epoch_seconds,
                    },
                )
                save_predictions(predictions_path, dev_sentences, predictions)
                print(f"Saved best checkpoint to {checkpoint_dir}")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= args.patience:
                    print(f"Early stopping after {epoch} epochs.")
                    break

        if wandb_run is not None:
            wandb_run.config.update(
                {
                    "best_epoch": best_epoch,
                    "best_val_micro_f1": best_f1,
                    "epoch_seconds": epoch_seconds,
                    "mean_epoch_seconds": sum(epoch_seconds) / len(epoch_seconds),
                },
                allow_val_change=True,
            )
        if args.eval_test:
            test_sentences = load_split("test", args.level)
            test_dataset = PhoBERTDataset(test_sentences, tokenizer, label2id)
            test_loader = DataLoader(
                test_dataset,
                batch_sampler=LengthGroupedBatchSampler(
                    test_dataset.lengths,
                    args.eval_batch_size,
                    shuffle=False,
                ),
                collate_fn=collator,
            )
            best_model = create_token_classifier(
                label2id,
                id2label,
                str(checkpoint_dir),
            ).to(device)
            test_metrics, test_predictions = evaluate(
                best_model,
                test_loader,
                device,
                id2label,
                entity_types,
                use_fp16,
            )
            test_predictions_path = (
                args.predictions_dir / f"{run_name}_test.jsonl"
            )
            save_predictions(test_predictions_path, test_sentences, test_predictions)
            print("\nFinal test results (run once):")
            print(format_report(test_metrics))
            print(f"Test predictions: {test_predictions_path}")
            if wandb_run is not None:
                import wandb

                wandb.log(
                    flatten_metrics(test_metrics, prefix="test"),
                    step=max(epoch_seconds and len(epoch_seconds), 1),
                )
        print(
            f"\nBest result: epoch={best_epoch}, "
            f"val micro-F1={best_f1:.4f}\n"
            f"Validation predictions: {predictions_path}"
        )
    finally:
        if wandb_run is not None:
            import wandb

            try:
                wandb_run.config.update(
                    _gpu_peak_memory_config(device),
                    allow_val_change=True,
                )
            finally:
                wandb.finish()


if __name__ == "__main__":
    main()
