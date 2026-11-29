from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from src.common.data import load_labels
from src.pretrained.dataset import PhoBERTCollator, PhoBERTDataset
from src.pretrained.dataset import LengthGroupedBatchSampler
from src.pretrained.train import (
    _build_parser,
    _gpu_peak_memory_config,
    _model_resource_config,
    _resolve_device,
    evaluate,
    train_one_epoch,
)


class FakeTokenizer:
    pieces = {"Bệnh_viện": ["Bệnh", "_viện"], "tại": ["tại"]}
    vocab = {"Bệnh": 10, "_viện": 11, "tại": 12}

    def tokenize(self, text):
        return self.pieces.get(text, [])

    def convert_tokens_to_ids(self, tokens):
        return [self.vocab[piece] for piece in tokens]

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        return [101, *token_ids_0, 102]

    def get_special_tokens_mask(
        self, token_ids_0, token_ids_1=None, already_has_special_tokens=False
    ):
        return [1, *([0] * len(token_ids_0)), 1]


class TinyTokenClassifier(torch.nn.Module):
    def __init__(self, num_labels):
        super().__init__()
        self.embedding = torch.nn.Embedding(128, 8)
        self.classifier = torch.nn.Linear(8, num_labels)

    def forward(self, input_ids, attention_mask, labels):
        logits = self.classifier(self.embedding(input_ids))
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
        )
        return SimpleNamespace(loss=loss, logits=logits)


SENTENCES = [
    (["Bệnh_viện", "tại"], ["B-LOCATION", "O"]),
    (["tại"], ["O"]),
]


def _loader():
    _, label2id, _ = load_labels()
    dataset = PhoBERTDataset(SENTENCES, FakeTokenizer(), label2id)
    return DataLoader(dataset, batch_size=2, collate_fn=PhoBERTCollator(1))


def test_train_one_epoch_updates_model_and_returns_finite_loss():
    label_list, _, _ = load_labels()
    model = TinyTokenClassifier(len(label_list))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    before = model.classifier.weight.detach().clone()

    loss = train_one_epoch(model, _loader(), optimizer, torch.device("cpu"))

    assert torch.isfinite(torch.tensor(loss))
    assert not torch.equal(before, model.classifier.weight)


def test_evaluate_returns_word_level_metrics_and_predictions():
    label_list, _, id2label = load_labels()
    model = TinyTokenClassifier(len(label_list))
    result, predictions = evaluate(
        model,
        _loader(),
        torch.device("cpu"),
        id2label,
        [label[2:] for label in label_list if label.startswith("B-")],
    )

    assert len(predictions) == len(SENTENCES)
    assert [len(row) for row in predictions] == [2, 1]
    assert set(result["per_type"]) == {
        label[2:] for label in label_list if label.startswith("B-")
    }


def test_evaluate_restores_original_sentence_order_after_length_grouping():
    label_list, _, id2label = load_labels()
    _, label2id, _ = load_labels()
    sentences = [
        (["tại"], ["O"]),
        (["Bệnh_viện", "tại"], ["B-LOCATION", "O"]),
    ]
    dataset = PhoBERTDataset(sentences, FakeTokenizer(), label2id)
    batch_sampler = LengthGroupedBatchSampler(
        dataset.lengths,
        batch_size=1,
        shuffle=False,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        collate_fn=PhoBERTCollator(1),
    )
    model = TinyTokenClassifier(len(label_list))

    _, predictions = evaluate(
        model,
        loader,
        torch.device("cpu"),
        id2label,
        [label[2:] for label in label_list if label.startswith("B-")],
    )

    assert [len(row) for row in predictions] == [1, 2]


def test_train_one_epoch_rejects_empty_dataloader():
    label_list, _, _ = load_labels()
    model = TinyTokenClassifier(len(label_list))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    with pytest.raises(ValueError, match="Dataloader train rỗng"):
        train_one_epoch(model, [], optimizer, torch.device("cpu"))


def test_evaluate_rejects_empty_dataloader():
    label_list, _, id2label = load_labels()
    model = TinyTokenClassifier(len(label_list))

    with pytest.raises(ValueError, match="Dataloader validation rỗng"):
        evaluate(
            model,
            [],
            torch.device("cpu"),
            id2label,
            [label[2:] for label in label_list if label.startswith("B-")],
        )


def test_cli_supports_syllable_xlmr_and_explicit_test_eval():
    parser = _build_parser()
    args = parser.parse_args(
        [
            "--model-name",
            "xlm-roberta-base",
            "--level",
            "syllable",
            "--seed",
            "43",
            "--batch-size",
            "2",
            "--eval-batch-size",
            "4",
            "--eval-test",
            "--wandb",
        ]
    )

    assert args.model_name == "xlm-roberta-base"
    assert args.level == "syllable"
    assert args.seed == 43
    assert args.batch_size == 2
    assert args.eval_batch_size == 4
    assert args.eval_test is True
    assert args.wandb is True


def test_cli_can_force_cpu():
    args = _build_parser().parse_args(["--device", "cpu"])
    assert args.device == "cpu"
    assert _resolve_device(args.device) == torch.device("cpu")


def test_forced_cuda_requires_available_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        _resolve_device("cuda")


def test_model_resource_config_reports_parameter_counts_on_cpu():
    model = TinyTokenClassifier(num_labels=3)

    config = _model_resource_config(model, torch.device("cpu"))

    expected_total = sum(parameter.numel() for parameter in model.parameters())
    expected_trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    assert config["model_parameters_total"] == expected_total
    assert config["model_parameters_trainable"] == expected_trainable
    assert config["gpu_name"] is None
    assert config["gpu_total_memory_gib"] is None
    assert _gpu_peak_memory_config(torch.device("cpu")) == {}


def test_model_resource_config_reports_gpu_memory_in_gib(monkeypatch):
    model = TinyTokenClassifier(num_labels=3)
    stats_reset = []
    gib = 1024**3
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(name="Mock GPU", total_memory=8 * gib),
    )
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda device: stats_reset.append(device)
    )
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 2 * gib)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 3 * gib)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 4 * gib)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 5 * gib)

    device = torch.device("cuda")
    config = _model_resource_config(model, device)
    peak_config = _gpu_peak_memory_config(device)

    assert stats_reset == [device]
    assert config["gpu_name"] == "Mock GPU"
    assert config["gpu_total_memory_gib"] == 8
    assert config["gpu_memory_allocated_at_start_gib"] == 2
    assert config["gpu_memory_reserved_at_start_gib"] == 3
    assert peak_config == {
        "gpu_peak_memory_allocated_gib": 4,
        "gpu_peak_memory_reserved_gib": 5,
    }
