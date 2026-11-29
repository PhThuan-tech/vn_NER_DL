import json
from pathlib import Path

import pytest
import torch

from src.common.data import load_labels
from src.pretrained import evaluate as pretrained_evaluate


class FakeTokenizer:
    pad_token_id = 1


class FakeModel:
    def to(self, device):
        return self


@pytest.mark.parametrize(
    ("model_family", "seed", "level", "model_name"),
    [
        ("phobert", 43, "word", "vinai/phobert-base-v2"),
        ("xlmr", 42, "syllable", "xlm-roberta-base"),
    ],
)
def test_evaluate_seed_uses_saved_checkpoint_and_persists_test_outputs(
    tmp_path, monkeypatch, model_family, seed, level, model_name
):
    run_name = pretrained_evaluate._run_name(model_family, seed)
    checkpoint_dir = tmp_path / "checkpoints" / run_name
    checkpoint_dir.mkdir(parents=True)
    metadata = {
        "model_name": model_name,
        "level": level,
        "seed": seed,
        "best_epoch": 3,
        "best_val_micro_f1": 0.95,
    }
    (checkpoint_dir / "training_args.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )

    _, label2id, id2label = load_labels()
    tokens, gold = (
        (["Bệnh_viện"], ["B-LOCATION"])
        if level == "word"
        else (["Bệnh", "viện"], ["B-LOCATION", "I-LOCATION"])
    )
    sentences = [(tokens, gold)]
    predictions = [["B-LOCATION"]] if level == "word" else [["B-LOCATION", "I-LOCATION"]]
    expected_metrics = {
        "micro": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1, "tp": 1, "fp": 0, "fn": 0},
        "macro": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1},
        "per_type": {"LOCATION": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1, "tp": 1, "fp": 0, "fn": 0}},
    }
    calls = {}

    class FakeDataset:
        lengths = [2]

        def __init__(self, examples, tokenizer, labels):
            assert examples == sentences
            assert labels == label2id

    class FakeCollator:
        def __init__(self, pad_token_id):
            assert pad_token_id == 1

    class FakeLoader:
        def __init__(self, dataset, batch_sampler, collate_fn):
            self.dataset = dataset
            self.batch_sampler = batch_sampler
            self.collate_fn = collate_fn

    def fake_evaluate(model, loader, device, labels, types, use_fp16):
        calls["evaluate"] = calls.get("evaluate", 0) + 1
        assert model is fake_model
        assert loader.dataset is not None
        assert device == torch.device("cpu")
        assert labels == id2label
        assert "LOCATION" in types
        assert use_fp16 is False
        return expected_metrics, predictions

    fake_model = FakeModel()
    monkeypatch.chdir(tmp_path)

    def fake_tokenizer(path, use_fast):
        calls["tokenizer_source"] = path
        assert use_fast is False
        return FakeTokenizer()

    monkeypatch.setattr(
        pretrained_evaluate.AutoTokenizer,
        "from_pretrained",
        fake_tokenizer,
    )
    monkeypatch.setattr(pretrained_evaluate, "load_labels", lambda: (list(label2id), label2id, id2label))
    monkeypatch.setattr(
        pretrained_evaluate,
        "load_split",
        lambda split, split_level: sentences if (split, split_level) == ("test", level) else None,
    )
    monkeypatch.setattr(pretrained_evaluate, "PhoBERTDataset", FakeDataset)
    monkeypatch.setattr(pretrained_evaluate, "PhoBERTCollator", FakeCollator)
    monkeypatch.setattr(pretrained_evaluate, "DataLoader", FakeLoader)
    monkeypatch.setattr(pretrained_evaluate, "create_token_classifier", lambda *args: fake_model)
    monkeypatch.setattr(pretrained_evaluate, "evaluate", fake_evaluate)

    summary = pretrained_evaluate.evaluate_seed(
        seed,
        torch.device("cpu"),
        4,
        "results/predictions",
        "results/evaluations",
        model_family=model_family,
    )

    assert calls["evaluate"] == 1
    expected_tokenizer_source = (
        model_name
        if model_family == "xlmr"
        else str(Path("checkpoints") / run_name)
    )
    assert calls["tokenizer_source"] == expected_tokenizer_source
    assert summary["test_metrics"] == expected_metrics
    assert summary["level"] == level
    assert (tmp_path / f"results/predictions/{run_name}_test.jsonl").is_file()
    assert (tmp_path / f"results/evaluations/{run_name}_test_metrics.json").is_file()


def test_evaluate_seed_refuses_to_repeat_existing_test_prediction(tmp_path, monkeypatch):
    seed = 42
    monkeypatch.chdir(tmp_path)
    prediction_path = tmp_path / "predictions" / "phobert-word-seed42_test.jsonl"
    prediction_path.parent.mkdir()
    prediction_path.write_text("", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to evaluate the test set more than once"):
        pretrained_evaluate.evaluate_seed(
            seed,
            torch.device("cpu"),
            4,
            "predictions",
            "evaluations",
        )


def test_discover_seeds_finds_xlmr_syllable_checkpoints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint_root.mkdir()
    for seed in (43, 42):
        (checkpoint_root / f"xlmr-syllable-seed{seed}").mkdir()

    assert pretrained_evaluate._discover_seeds("xlmr") == [42, 43]
