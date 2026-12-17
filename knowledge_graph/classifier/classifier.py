import pickle
import shutil
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version
from pathlib import Path
from typing import (
    Any,
    Optional,
    Protocol,
    Sequence,
    Union,
    overload,
    runtime_checkable,
)
from uuid import uuid4

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
)
from typing_extensions import Self

from knowledge_graph.classifier.serialisation import (
    CLASSIFIER_MODULES,
    CONCEPT_FILENAME,
    CONFIG_FILENAME,
    FORMAT_VERSION,
    ClassifierConfig,
    Provenance,
    get_classifier_class,
)
from knowledge_graph.concept import Concept
from knowledge_graph.identifiers import ClassifierID, WikibaseID
from knowledge_graph.span import Span
from knowledge_graph.utils import iterate_batch
from knowledge_graph.version import Version


class Classifier(ABC):
    """Abstract class for all classifier types."""

    concept: Concept
    version: Optional[Version]
    allowed_concept_ids: Optional[Sequence[WikibaseID]] = None

    def __init__(
        self,
        concept: Concept,
        version: Optional[Version] = None,
        **kwargs,
    ):
        self.concept = concept
        self.version = version
        self.is_fitted = False
        self.prediction_threshold: Optional[float] = None

        if self.allowed_concept_ids:
            self._validate_concept_id(self.allowed_concept_ids)

    def _validate_concept_id(self, expected_ids: Sequence[WikibaseID]) -> None:
        """Check whether the supplied concept matches one of the expected IDs."""
        if self.concept.wikibase_id not in expected_ids:
            expected = (
                f"one of {','.join(str(id) for id in expected_ids)}"
                if len(expected_ids) > 1
                else str(expected_ids[0])
            )
            raise ValueError(
                f"The concept supplied to a {self.name} must be "
                f"{expected}, not {self.concept.wikibase_id}"
            )

    def set_prediction_threshold(self, threshold: float) -> Self:
        """
        Set a prediction threshold for the classifier.

        :param float threshold: The prediction threshold to use
        :return Self: The classifier instance.
        """

        self.prediction_threshold = threshold

        return self

    def fit(self, *args, **kwargs) -> "Classifier":
        """
        Train the classifier on the data in the concept.

        This is a template method, which subclasses can override to implement their
        specific training logic. The base class is a no-op, allowing subclasses to
        optionally implement it, only when training is needed. Keeping the template
        method here provides a consistent interface across all classifiers while
        allowing flexibility in implementation.


        :param *args: Training data or other required parameters.
        :param **kwargs: Training configuration parameters. The specific parameters
                required will depend on the classifier implementation.

        :returns Classifier: The trained classifier
        """
        self.is_fitted = True
        return self

    @overload
    def predict(
        self,
        text: str,
        batch_size: int | None = None,
        show_progress: bool = False,
        console: Console | None = None,
        threshold: float | None = None,
        **kwargs,
    ) -> list[Span]: ...

    @overload
    def predict(
        self,
        text: list[str],
        batch_size: int | None = None,
        show_progress: bool = False,
        console: Console | None = None,
        threshold: float | None = None,
        **kwargs,
    ) -> list[list[Span]]: ...

    def predict(
        self,
        text: str | list[str],
        batch_size: int | None = None,
        show_progress: bool = False,
        console: Console | None = None,
        threshold: float | None = None,
        **kwargs,
    ) -> list[Span] | list[list[Span]]:
        """
        Predict whether the supplied text contains an instance of the concept.

        :param str | list[str] text: The text to predict on
        :param int | None batch_size: Batch size to use if predicting on multiple texts.
            If not passed, defaults to predicting all texts in one batch.
        :param bool show_progress: Whether to show progress in predicting. Defaults to
            False.
        :param Console console: Optional rich console used to render the progress bar.
            This is to avoid flickering when multiple consoles are created.
        :param float | None threshold: Optional prediction threshold that overrides the
            classifier's default threshold. Predictions with confidence scores below this
            threshold will be filtered out.
        :return list[Span] | list[list[Span]]: A list of spans in the text or texts
        """

        if isinstance(text, str):
            return self._predict(text, threshold=threshold, **kwargs)

        batch_size = batch_size or len(text)
        text_batches = list(iterate_batch(text, batch_size))
        preds = []

        if show_progress:
            with Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TimeRemainingColumn(),
                console=console,
            ) as progress:
                task = progress.add_task(
                    "Processing batches...", total=len(text_batches)
                )
                for batch in text_batches:
                    batch_preds = self._predict_batch(
                        batch, threshold=threshold, **kwargs
                    )
                    preds.extend(batch_preds)
                    progress.advance(task)
        else:
            for batch in text_batches:
                batch_preds = self._predict_batch(batch, threshold=threshold, **kwargs)
                preds.extend(batch_preds)

        return preds

    @abstractmethod
    def _predict(self, text: str, threshold: float | None = None) -> list[Span]:
        """
        Predict whether the supplied text contains an instance of the concept.

        :param str text: The text to predict on
        :param float | None threshold: Optional prediction threshold that overrides the
            classifier's default threshold
        :return list[Span]: A list of spans in the text
        """
        raise NotImplementedError

    def _predict_batch(
        self, texts: Sequence[str], threshold: float | None = None
    ) -> list[list[Span]]:
        """
        Predict whether the supplied texts contain instances of the concept.

        :param list[str] texts: The texts to predict on
        :param float | None threshold: Optional prediction threshold that overrides the
            classifier's default threshold
        :return list[list[Span]]: A list of spans in the texts for each text
        """
        return [self._predict(text, threshold=threshold) for text in texts]

    def get_variant_sub_classifier(self) -> Self:
        """
        Get a variant of the classifier, used for uncertainty estimation.

        Subclasses should override this method to return a variant of the classifier
        with some stochastic variation, eg a different random seed, or dropout enabled.
        """
        raise NotImplementedError

    def __repr__(self):
        """Return a string representation of the classifier."""
        return f'{self.name}("{self.concept.preferred_label}")'

    @property
    def name(self):
        """Return the name of the classifier."""
        return self.__class__.__name__

    def __eq__(self, other):
        """Return whether two classifiers are equal."""
        if not isinstance(other, Classifier):
            return False
        return self.id == other.id

    @property
    @abstractmethod
    def id(self) -> ClassifierID:
        """
        Return a deterministic, human-readable identifier for the classifier.

        Identifiers are generated from each classifier's core properties (name, concept,
        and behavior-driving parameters). They should be:

        - deterministic: the same classifier configuration will always produce
          the same id
        - cross-session consistent: the id remains identical across different
          python sessions, processes, and machines
        - unique: different classifier configurations will produce different ids
        - human-readable: an 8-character string using unambiguous characters

        This property should be used for:
        - Persistent storage and retrieval of classifiers
        - Tracing and debugging classifiers across different environments

        Classifier subclasses should override this method to return a unique identifier
        for the classifier according to its specific parameters and implementation.

        :return ClassifierID: A deterministic 8-character identifier
        """
        ...

    def __hash__(self) -> int:
        """
        Return a hash for the classifier for use in Python collections.

        This hash is derived from the classifier's id, but is only intended to be used
        for in-memory collection/comparison purposes (sets, dictionaries, equality
        checks, etc.). Unlike the classifier.id, hashes are session-dependent and
        should not be used for persistent, cross-session identification.

        :return int: A hash value for in-memory collection/comparison usage
        """
        return hash(self.id)

    def _init_args(self) -> dict[str, Any]:
        """
        Return the constructor arguments, other than the concept, which rebuild this classifier.

        Subclasses which can be saved without pickle must override this.
        """
        raise NotImplementedError

    def _state(self) -> dict[str, Any]:
        """
        Return the settings which change after the classifier is built, eg by training.

        Subclasses which add to this should restore their extra settings in _from_saved.
        """
        state: dict[str, Any] = {}
        if self.prediction_threshold is not None:
            state["prediction_threshold"] = self.prediction_threshold
        if self.version is not None:
            state["version"] = str(self.version)
        return state

    def _save_artifacts(self, path: Path) -> None:
        """Write any files beyond config.json and concept.json, eg model weights."""

    @classmethod
    def _from_saved(
        cls, concept: Concept, config: ClassifierConfig, path: Path
    ) -> Self:
        """
        Rebuild a classifier from its saved concept, config and folder.

        Subclasses which convert init_args, or read files from _save_artifacts, should
        override this.
        """
        return cls(concept, **config.init_args)

    def save(
        self,
        path: Union[str, Path],
        overwrite: bool = False,
        wandb_run_path: str | None = None,
    ):
        """
        Save the classifier as a folder of plain data, which Classifier.load can rebuild.

        :param Union[str, Path] path: The folder to save the classifier to. Unless
            overwrite is set, it must not exist yet, or be empty.
        :param bool overwrite: Whether to replace anything already saved at the path
        :param str | None wandb_run_path: The W&B run which trained the classifier, if any
        :raises NotImplementedError: If this type of classifier can't be saved without
            pickle yet
        :raises FileExistsError: If something is already saved at the path and
            overwrite isn't set
        """
        if self.name not in CLASSIFIER_MODULES:
            raise NotImplementedError(f"{self.name} can't be saved without pickle yet")

        path = Path(path)
        if not overwrite and path.exists() and (path.is_file() or any(path.iterdir())):
            raise FileExistsError(f"Can't save {self} to {path}, it isn't empty")

        try:
            library_version = installed_version("knowledge-graph")
        except PackageNotFoundError:
            # Running from a checkout which isn't installed as a package
            library_version = "unknown"

        config = ClassifierConfig(
            format_version=FORMAT_VERSION,
            class_name=self.name,
            classifier_id=self.id,
            wikibase_id=self.concept.wikibase_id,
            init_args=self._init_args(),
            state=self._state(),
            library_version=library_version,
            provenance=Provenance(
                saved_at=datetime.now(timezone.utc), wandb_run_path=wandb_run_path
            ),
        )
        # Labelled passages are expert-labelled evaluation data, which mustn't ship
        # with the model
        concept_snapshot = self.concept.model_copy(update={"labelled_passages": []})

        # Write into a sibling folder and rename it into place, so that a failed save
        # never leaves a half-written classifier behind
        staging_path = path.parent / f".{path.name}.partial-{uuid4().hex}"
        staging_path.mkdir(parents=True)
        try:
            (staging_path / CONFIG_FILENAME).write_text(
                config.model_dump_json(indent=2), encoding="utf-8"
            )
            (staging_path / CONCEPT_FILENAME).write_text(
                concept_snapshot.model_dump_json(indent=2), encoding="utf-8"
            )
            self._save_artifacts(staging_path)
            # Only removed once the new classifier is fully written
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()
            staging_path.rename(path)
        except BaseException:
            shutil.rmtree(staging_path, ignore_errors=True)
            raise

    @classmethod
    def load(cls, path: Union[str, Path], model_to_cuda: bool = False) -> "Classifier":
        """
        Load a classifier saved by Classifier.save, or a legacy pickle file.

        :param Union[str, Path] path: A saved classifier folder, or a pickle file
        :param bool model_to_cuda: Whether to move the model to CUDA if available. Only
            used by legacy pickles for now.
        :raises ValueError: If the folder was saved in a newer format, names an unknown
            class, or rebuilds a classifier with a different ID from the saved one
        :return Classifier: The loaded classifier
        """
        path = Path(path)
        if not path.is_dir():
            return cls._deprecated_load_using_pickle(path, model_to_cuda=model_to_cuda)

        config = ClassifierConfig.model_validate_json(
            (path / CONFIG_FILENAME).read_text(encoding="utf-8")
        )
        if config.format_version > FORMAT_VERSION:
            raise ValueError(
                f"{path} was saved in format version {config.format_version}, but this "
                f"code can only read up to version {FORMAT_VERSION}"
            )
        concept = Concept.model_validate_json(
            (path / CONCEPT_FILENAME).read_text(encoding="utf-8")
        )

        classifier_class = get_classifier_class(config.class_name)
        classifier = classifier_class._from_saved(concept, config, path)
        # Restored before the ID check, because some classifiers hash their threshold
        if "prediction_threshold" in config.state:
            classifier.set_prediction_threshold(config.state["prediction_threshold"])
        if "version" in config.state:
            classifier.version = Version(config.state["version"])

        # A different ID means the code has drifted from the code which saved the
        # classifier, and it would no longer behave the same
        if classifier.id != config.classifier_id:
            raise ValueError(
                f"Rebuilt {config.class_name} has ID {classifier.id}, but {path} "
                f"says {config.classifier_id}"
            )
        return classifier

    def _deprecated_save_using_pickle(self, path: Union[str, Path]):
        """
        Save the classifier to a pickle file.

        Only kept until every artefact is migrated to the folder format, see FUS-936.

        :param Union[str, Path] path: The path to save the classifier to
        """
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def _deprecated_load_using_pickle(
        cls, path: Union[str, Path], model_to_cuda: bool = False
    ) -> "Classifier":
        """
        Load a classifier from a pickle file.

        Only kept until every artefact is migrated to the folder format, see FUS-936.

        :param Union[str, Path] path: The path to load the classifier from
        :param bool model_to_cuda: Whether to move the model to CUDA if available
        :return Classifier: The loaded classifier
        """
        with open(path, "rb") as f:
            classifier = pickle.load(f)
        assert isinstance(classifier, Classifier)

        # Avoids circular import
        from knowledge_graph.classifier.bert_based import BertBasedClassifier  # noqa: I001
        from knowledge_graph.classifier.bert_token_classifier import BertTokenClassifier  # noqa: I001

        if isinstance(classifier, (BertBasedClassifier, BertTokenClassifier)):
            new_classifier = classifier.__class__(
                concept=classifier.concept,
                model_name=classifier.model_name,
                download_pretrained_model_on_init=False,
            )

            # The BertBasedClassifier stores its Huggingface model, tokenizer and
            # pipeline as attributes. So, we can load these in from the old classifier
            # into the new classifier, whilst using any updates to the code from the
            # new classifier.
            # This is vulnerable to changes in the code that break compatibility with
            # the HF model, tokenizer and pipeline. This should be unlikely as the
            # methods which use these underlying objects contain nothing specific to our
            # domain, so are assumed to not have regular updates.
            vars(new_classifier).update(vars(classifier))

            if model_to_cuda:
                import torch  # type: ignore[import-untyped]

                new_classifier.move_model_to_device(torch.device("cuda:0"))
            else:
                new_classifier.move_model_to_device()

            classifier = new_classifier
        return classifier


class ZeroShotClassifier(ABC):
    """
    A mixin which identifies classifiers that can make predictions without training.

    Zero-shot classifiers can make predictions based only on a concept object, without
    seeing any examples of the concept appearing in real passages of text. Zero-shot
    classifiers do not require calling .fit() before running .predict().

    See: https://en.wikipedia.org/wiki/Zero-shot_learning
    """


class GPUBoundClassifier(ABC):
    """
    A mixin which identifies classifiers which should run on GPU hardware.

    GPU-bound classifiers should ideally run on GPU hardware during both training and
    inference.
    """


class ProbabilityCapableClassifier(ABC):
    """
    A mixin which identifies classifiers that output probabilities of predictions.

    This is useful to know when we need probabilities, or want to use a process that
    overwrites probabilities – like the VotingClassifier.
    """

    @abstractmethod
    def predict_proba_batch(self, texts: Sequence[str]) -> list[float]:
        """
        Return per-text positive-class probability P(class=1) in [0, 1].

        Unlike `predict`, which only emits a `Span` (and thus a probability) for
        positive predictions, this returns a probability for *every* text, including
        negatives, independent of the threshold/argmax decision. This is needed for
        threshold calibration and for reporting probabilities on negative predictions.
        """
        ...


@runtime_checkable
class VariantEnabledClassifier(Protocol):
    """
    Protocol for classifiers that can generate variants of themselves.

    Classes implementing this protocol can:

    1. Create variant instances of themselves (with stochastic variation)
    2. Make predictions on text

    This protocol ensures type safety when performing uncertainty estimation.
    """

    def get_variant(self) -> "VariantEnabledClassifier": ...  # noqa: D102
    def _predict(self, text: str, threshold: float | None = None) -> list[Span]: ...  # noqa: D102
