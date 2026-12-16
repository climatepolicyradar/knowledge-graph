from unittest.mock import patch

import pytest
import torch
from transformers import ModernBertConfig, ModernBertForSequenceClassification

from knowledge_graph.classifier.bert_based import BertBasedClassifier
from knowledge_graph.classifier.classifier import Classifier
from knowledge_graph.concept import Concept
from knowledge_graph.identifiers import WikibaseID
from scripts.import_document_mentions_bert import build_classifier

CONCEPT = Concept(
    preferred_label="document mentioned in a document",
    wikibase_id=WikibaseID("Q2994"),
)


def make_model(num_labels: int = 2) -> ModernBertForSequenceClassification:
    """Create a tiny, randomly initialised ModernBERT."""
    return ModernBertForSequenceClassification(
        ModernBertConfig(
            vocab_size=100,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_labels=num_labels,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            cls_token_id=1,
            sep_token_id=2,
        )
    )


@pytest.fixture(autouse=True)
def no_downloads():
    """Stand in for the generic base model, so nothing is fetched from Huggingface."""

    def fake_download(self):
        self.model = make_model()
        self.tokenizer = "tokenizer"
        self.pipeline = "pipeline with the untrained model"

    with (
        patch.object(
            BertBasedClassifier, "download_model_and_tokenizer", fake_download
        ),
        patch(
            "scripts.import_document_mentions_bert.pipeline",
            side_effect=lambda *_, model, **__: {"model": model},
        ),
    ):
        yield


@pytest.mark.transformers
def test_build_classifier_keeps_weights_and_settings_after_reload(tmp_path):
    fine_tuned = make_model()
    fine_tuned.save_pretrained(tmp_path)

    classifier = build_classifier(CONCEPT, tmp_path, "checksum", threshold=0.75)
    assert classifier.pipeline["model"] is classifier.model  # type: ignore[index]

    classifier.save(tmp_path / "model.pickle")
    loaded = Classifier.load(tmp_path / "model.pickle")

    assert type(loaded) is BertBasedClassifier
    assert loaded.id == classifier.id
    assert loaded.is_fitted
    assert loaded.max_length == 512
    assert loaded.prediction_threshold == 0.75
    loaded_weights = loaded.model.state_dict()
    for name, weights in fine_tuned.state_dict().items():
        assert torch.equal(loaded_weights[name].cpu(), weights), name


@pytest.mark.transformers
def test_classifier_id_depends_on_the_weights(tmp_path):
    make_model().save_pretrained(tmp_path)

    first, again, different = (
        build_classifier(CONCEPT, tmp_path, checksum, threshold=0.75).id
        for checksum in ("a", "a", "b")
    )

    assert first == again
    assert first != different


@pytest.mark.transformers
def test_build_classifier_rejects_non_binary_models(tmp_path):
    make_model(num_labels=3).save_pretrained(tmp_path)

    with pytest.raises(ValueError, match="binary"):
        build_classifier(CONCEPT, tmp_path, "checksum", threshold=0.75)
