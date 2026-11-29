"""Đánh giá các checkpoint pretrained đã huấn luyện trên test đúng một lần."""
import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.common.data import load_labels, load_split
from src.common.metrics import flatten_metrics, format_report
from src.common.predictions import save_predictions
from src.pretrained.dataset import (
    LengthGroupedBatchSampler,
    PhoBERTCollator,
    PhoBERTDataset,
)
from src.pretrained.model import create_token_classifier
from src.pretrained.train import _resolve_device, evaluate

MODEL_CONFIGS = {
    "phobert": {"run_prefix": "phobert-word", "level": "word"},
    "xlmr": {"run_prefix": "xlmr-syllable", "level": "syllable"},
}


def _output_paths(
    run_name: str,
    predictions_dir: str | Path,
    results_dir: str | Path,
) -> tuple[Path, Path]:
    return (
        Path(predictions_dir) / f"{run_name}_test.jsonl",
        Path(results_dir) / f"{run_name}_test_metrics.json",
    )


def _run_name(model_family: str, seed: int) -> str:
    try:
        run_prefix = MODEL_CONFIGS[model_family]["run_prefix"]
    except KeyError as error:
        raise ValueError(f"Unsupported model family: {model_family}") from error
    return f"{run_prefix}-seed{seed}"


def _discover_seeds(model_family: str) -> list[int]:
    run_prefix = MODEL_CONFIGS[model_family]["run_prefix"]
    checkpoint_root = Path("checkpoints")
    seeds = []
    for checkpoint_dir in checkpoint_root.glob(f"{run_prefix}-seed*"):
        try:
            seeds.append(int(checkpoint_dir.name.rsplit("seed", 1)[1]))
        except ValueError as error:
            raise ValueError(
                f"Invalid seed checkpoint directory: {checkpoint_dir}"
            ) from error
    return sorted(seeds)


def evaluate_seed(
    seed: int,
    device: torch.device,
    eval_batch_size: int,
    predictions_dir: str | Path,
    results_dir: str | Path,
    use_wandb: bool = False,
    model_family: str = "phobert",
) -> dict[str, Any]:
    """Đánh giá checkpoint seed đã có; từ chối chạy nếu đầu ra test đã tồn tại."""
    model_config = MODEL_CONFIGS[model_family]
    level = model_config["level"]
    run_name = _run_name(model_family, seed)
    checkpoint_dir = Path("checkpoints") / run_name
    prediction_path, metrics_path = _output_paths(
        run_name, predictions_dir, results_dir
    )
    existing_outputs = [path for path in (prediction_path, metrics_path) if path.exists()]
    if existing_outputs:
        paths = ", ".join(str(path) for path in existing_outputs)
        raise FileExistsError(
            f"Test output already exists for seed {seed}: {paths}. "
            "Refusing to evaluate the test set more than once."
        )

    metadata_path = checkpoint_dir / "training_args.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Checkpoint metadata not found: {metadata_path}")
    with open(metadata_path, encoding="utf-8") as file:
        checkpoint_metadata = json.load(file)
    if checkpoint_metadata.get("seed") != seed:
        raise ValueError(f"Checkpoint seed mismatch in {metadata_path}")
    if checkpoint_metadata.get("level") != level:
        raise ValueError(
            f"Expected {level}-level {model_family} checkpoint: {metadata_path}"
        )

    label_list, label2id, id2label = load_labels()
    entity_types = [label[2:] for label in label_list if label.startswith("B-")]
    tokenizer_source = (
        checkpoint_metadata["model_name"]
        if model_family == "xlmr"
        else str(checkpoint_dir)
    )
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=False)
    if not hasattr(tokenizer, "pad_token_id"):
        raise TypeError(f"Tokenizer could not be loaded from {tokenizer_source}")
    collator = PhoBERTCollator(pad_token_id=tokenizer.pad_token_id)
    test_sentences = load_split("test", level)
    test_dataset = PhoBERTDataset(test_sentences, tokenizer, label2id)
    test_loader = DataLoader(
        test_dataset,
        batch_sampler=LengthGroupedBatchSampler(
            test_dataset.lengths,
            eval_batch_size,
            shuffle=False,
        ),
        collate_fn=collator,
    )
    model = create_token_classifier(
        label2id,
        id2label,
        str(checkpoint_dir),
    ).to(device)

    started_at = time.perf_counter()
    result, predictions = evaluate(
        model,
        test_loader,
        device,
        id2label,
        entity_types,
        use_fp16=device.type == "cuda",
    )
    elapsed = time.perf_counter() - started_at

    save_predictions(prediction_path, test_sentences, predictions)
    summary = {
        "run_name": run_name,
        "model_family": model_family,
        "model_name": checkpoint_metadata["model_name"],
        "level": level,
        "seed": seed,
        "checkpoint_dir": str(checkpoint_dir),
        "best_epoch": checkpoint_metadata["best_epoch"],
        "best_val_micro_f1": checkpoint_metadata["best_val_micro_f1"],
        "test_seconds": elapsed,
        "test_metrics": result,
        "predictions_path": str(prediction_path),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
        file.write("\n")

    print(f"\n{run_name}: test evaluation ({elapsed:.1f}s)")
    print(format_report(result))
    print(f"Predictions: {prediction_path}")
    print(f"Metrics: {metrics_path}")

    if use_wandb:
        from dotenv import load_dotenv
        import wandb

        load_dotenv()
        wandb_run = wandb.init(
            project=os.getenv("WANDB_PROJECT", "vi-ner-phoner"),
            entity=os.getenv("WANDB_ENTITY") or None,
            name=f"{run_name}-test-eval",
            config={
                "model": checkpoint_metadata["model_name"],
                "level": level,
                "seed": seed,
                "checkpoint_dir": str(checkpoint_dir),
                "best_epoch": checkpoint_metadata["best_epoch"],
                "best_val_micro_f1": checkpoint_metadata["best_val_micro_f1"],
                "test_seconds": elapsed,
            },
            tags=[model_family, level, "test-evaluation"],
        )
        try:
            wandb.log(flatten_metrics(result, prefix="test"))
        finally:
            wandb.finish()

    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate saved PhoBERT or XLM-R checkpoints on test once."
    )
    parser.add_argument("--model", choices=tuple(MODEL_CONFIGS), default="phobert")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=Path("results/predictions"),
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results/evaluations"))
    parser.add_argument("--wandb", action="store_true")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    seeds = args.seeds if args.seeds is not None else _discover_seeds(args.model)
    if not seeds or any(seed < 0 for seed in seeds):
        raise ValueError("No valid checkpoint seeds found; pass --seeds explicitly")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seed list must not contain duplicates")
    if args.eval_batch_size < 1:
        raise ValueError("eval-batch-size must be >= 1")

    run_names = [_run_name(args.model, seed) for seed in seeds]
    output_paths = [
        _output_paths(name, args.predictions_dir, args.results_dir)
        for name in run_names
    ]
    existing_outputs = [
        path for paths in output_paths for path in paths if path.exists()
    ]
    if existing_outputs:
        paths = ", ".join(str(path) for path in existing_outputs)
        raise FileExistsError(
            f"Refusing duplicate test evaluation; outputs already exist: {paths}"
        )

    device = _resolve_device(args.device)
    print(f"Device: {device}; fp16: {device.type == 'cuda'}")
    for seed in seeds:
        evaluate_seed(
            seed,
            device,
            args.eval_batch_size,
            args.predictions_dir,
            args.results_dir,
            use_wandb=args.wandb,
            model_family=args.model,
        )


if __name__ == "__main__":
    main()
