"""Folder format for saved classifiers: config.json, concept.json and any model files. No pickle."""

import importlib
from datetime import datetime
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from knowledge_graph.identifiers import ClassifierID, WikibaseID

if TYPE_CHECKING:
    from knowledge_graph.classifier.classifier import Classifier

# Version of the folder layout, not the library. Bump when older code can't read new saves.
FORMAT_VERSION = 1

CONFIG_FILENAME = "config.json"
CONCEPT_FILENAME = "concept.json"

# Module paths, not classes, so loading a keyword classifier never imports torch
CLASSIFIER_MODULES: dict[str, str] = {
    "KeywordClassifier": "knowledge_graph.classifier.keyword",
    "LLMClassifier": "knowledge_graph.classifier.large_language_model",
    "LocalLLMClassifier": "knowledge_graph.classifier.large_language_model",
    "AutoLLMClassifier": "knowledge_graph.classifier.autollm",
    "BertBasedClassifier": "knowledge_graph.classifier.bert_based",
    "BertTokenClassifier": "knowledge_graph.classifier.bert_token_classifier",
}


class Provenance(BaseModel):
    """Where a classifier came from."""

    saved_at: datetime
    wandb_run_path: str | None = None


class ClassifierConfig(BaseModel):
    """The contents of a saved classifier's config.json."""

    format_version: int
    class_name: str
    classifier_id: ClassifierID
    wikibase_id: WikibaseID | None
    init_args: dict[str, Any]  # constructor args, minus the concept
    # Set by training rather than the constructor
    state: dict[str, Any] = Field(default_factory=dict)
    library_version: str
    provenance: Provenance


def get_classifier_class(class_name: str) -> type["Classifier"]:
    """Import and return the classifier class named in a saved config."""
    if class_name not in CLASSIFIER_MODULES:
        raise ValueError(
            f"Unknown classifier class {class_name!r}. Classes which can be loaded "
            f"from a saved folder are: {', '.join(CLASSIFIER_MODULES)}"
        )
    module = importlib.import_module(CLASSIFIER_MODULES[class_name])
    return getattr(module, class_name)
