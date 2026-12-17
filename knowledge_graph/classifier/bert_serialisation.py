from abc import abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

from typing_extensions import Self

from knowledge_graph.classifier.classifier import Classifier
from knowledge_graph.classifier.serialisation import ClassifierConfig
from knowledge_graph.concept import Concept

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizer

MODEL_FOLDER = "model"


def check_saved_weights_loaded(loading_info: dict[str, Any], path: str | Path) -> None:
    """
    Raise if a saved model's weights don't match its architecture.

    Hugging Face fills any missing weights with random values and only logs a warning,
    so the classifier would load with its ID unchanged but behave differently.
    """
    if mismatched_weights := {
        kind: loading_info[kind]
        for kind in ("missing_keys", "unexpected_keys")
        if loading_info[kind]
    }:
        raise ValueError(
            f"The saved model in {path} doesn't match its architecture: "
            f"{mismatched_weights}"
        )


class SaveableBertClassifier(Classifier):
    """
    Save and load shared by the BERT classifiers.

    The fine-tuned model and tokenizer are saved in Hugging Face's own format, which
    stores the weights as safetensors rather than pickle.
    """

    model: "PreTrainedModel"
    tokenizer: "PreTrainedTokenizer"
    model_name: str
    unfreeze_layers: int
    max_length: int
    _random_id_component: str
    _use_dropout_during_inference: bool

    @abstractmethod
    def download_model_and_tokenizer(
        self, model_name_or_path: str | Path | None = None
    ) -> None:
        """Load the model and tokenizer from the Hugging Face hub or a local folder."""

    def _init_args(self) -> dict[str, Any]:
        """Return the settings which rebuild the classifier around its saved model."""
        return {
            "model_name": self.model_name,
            "unfreeze_layers": self.unfreeze_layers,
            "max_length": self.max_length,
        }

    def _state(self) -> dict[str, Any]:
        """Add whether the model is trained, and the random part of a trained model's ID."""
        # Dropout settings aren't part of the ID, so a reloaded variant would quietly
        # predict without dropout
        if self._use_dropout_during_inference:
            raise ValueError("Dropout variants can't be saved")
        return {
            **super()._state(),
            "is_fitted": self.is_fitted,
            "random_id_component": self._random_id_component,
        }

    def _save_artifacts(self, path: Path) -> None:
        """Write the fine-tuned model and tokenizer."""
        self.model.save_pretrained(path / MODEL_FOLDER)
        self.tokenizer.save_pretrained(path / MODEL_FOLDER)

    @classmethod
    def _from_saved(
        cls, concept: Concept, config: ClassifierConfig, path: Path
    ) -> Self:
        """Rebuild the classifier around its saved model, without downloading the base model."""
        classifier = cls(
            concept, download_pretrained_model_on_init=False, **config.init_args
        )
        classifier.download_model_and_tokenizer(path / MODEL_FOLDER)
        classifier.is_fitted = config.state["is_fitted"]
        classifier._random_id_component = config.state["random_id_component"]
        return classifier
