import pytest

from src.common.data import load_labels
from src.pretrained import model as pretrained_model


def test_create_token_classifier_uses_shared_label_mappings(monkeypatch):
    label_list, label2id, id2label = load_labels()
    expected_model = object()
    calls = {}

    def fake_from_pretrained(model_name, **kwargs):
        calls["model_name"] = model_name
        calls.update(kwargs)
        return expected_model

    monkeypatch.setattr(
        pretrained_model.AutoModelForTokenClassification,
        "from_pretrained",
        fake_from_pretrained,
    )

    result = pretrained_model.create_token_classifier(label2id, id2label)

    assert result is expected_model
    assert calls == {
        "model_name": pretrained_model.DEFAULT_MODEL_NAME,
        "use_safetensors": True,
        "num_labels": len(label_list),
        "label2id": label2id,
        "id2label": id2label,
    }


def test_create_token_classifier_rejects_inconsistent_label_maps():
    with pytest.raises(ValueError, match="nghịch đảo"):
        pretrained_model.create_token_classifier(
            {"O": 0}, {0: "B-AGE"}
        )
