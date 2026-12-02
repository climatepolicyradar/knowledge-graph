import os
import uuid
from collections import defaultdict
from functools import lru_cache
from logging import getLogger
from typing import Any, Literal, NamedTuple, Sequence, overload
from uuid import UUID

from argilla import (
    Argilla,
    Dataset,
    Record,
    Response,
    ResponseStatus,
    Settings,
    SpanQuestion,
    Suggestion,
    TaskDistribution,
    TermsMetadataProperty,
    TextField,
    User,
    Workspace,
)
from argilla._models import Role
from dotenv import find_dotenv, load_dotenv
from pydantic import SecretStr

from knowledge_graph.classifier import Classifier
from knowledge_graph.classifier.classifier import ProbabilityCapableClassifier
from knowledge_graph.classifier.large_language_model import (
    LLMClassifier,
    LLMClassifierPrompt,
)
from knowledge_graph.concept import Concept
from knowledge_graph.ensemble import Ensemble
from knowledge_graph.ensemble.aggregation import SpanAggregator, UnionAggregator
from knowledge_graph.ensemble.metrics import MajorityVote
from knowledge_graph.identifiers import WikibaseID
from knowledge_graph.labelled_passage import (
    LabelledPassage,
    consolidate_passages_by_text,
)
from knowledge_graph.span import Span

logger = getLogger(__name__)

load_dotenv(find_dotenv())

# Key for Argilla records metadata that says whether a record has been LLM-prelabelled.
# This is needed to be able to tell a prelabelled passage with 0 spans from one that
# hasn't been prelabelled.
LLM_PRELABELLED_METADATA_KEY = "llm_prelabelled"


def create_llm_ensemble_for_prelabelling_validation_dataset(
    concept: Concept, system_prompt_template: LLMClassifierPrompt
) -> Ensemble:
    """
    Create an LLM ensemble for pre-labelling examples for validation datasets.

    See scripts/benchmarks/eval_set_autolabelling_experiment/ for the reasoning behind
    the specific ensemble config.
    """

    temperature = 0.7

    classifiers = [
        LLMClassifier(
            concept=concept,
            model_name="openrouter:anthropic/claude-opus-5",
            random_seed=1,
            temperature=temperature,
            system_prompt_template=system_prompt_template,
        ),
        LLMClassifier(
            concept=concept,
            model_name="openrouter:anthropic/claude-opus-5",
            random_seed=2,
            temperature=temperature,
            system_prompt_template=system_prompt_template,
        ),
        LLMClassifier(
            concept=concept,
            model_name="openrouter:google/gemini-3.1-pro-preview",
            random_seed=3,
            temperature=temperature,
            system_prompt_template=system_prompt_template,
        ),
    ]

    return Ensemble(
        concept=concept,
        classifiers=classifiers,
    )


class ResourceAlreadyExistsError(Exception):
    """
    Raise this error if a user is trying to create a resource which already exists.

    :param resource_type: The type of resource that already exists
    :param resource_name: The name of the resource that already exists
    """

    def __init__(
        self,
        resource_type: str,
        resource_name: str,
        *args: object,
    ) -> None:
        super().__init__(*args)
        self.resource_type = resource_type
        self.resource_name = resource_name

    def __str__(self) -> str:  # noqa: D105
        return f"{self.resource_type} '{self.resource_name}' already exists"


class ResourceDoesNotExistError(Exception):
    """
    Raise this error if the user is trying to fetch a resource which does not exist.

    :param resource_type: The type of resource that does not exist
    :param resource_name: The name of the resource that does not exist
    """

    def __init__(
        self,
        resource_type: str,
        resource_name: str,
        *args: object,
    ) -> None:
        super().__init__(*args)
        self.resource_type = resource_type
        self.resource_name = resource_name

    def __str__(self) -> str:  # noqa: D105
        return (
            f"{self.resource_type} '{self.resource_name}' doesn't exist. "
            f"Try running ArgillaSession().create_{self.resource_type.lower()}({self.resource_name}) to create it first"
        )


class ArgillaSession:
    """Session for interacting with Argilla"""

    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        workspace: str = "knowledge-graph",
    ):
        """
        Initialize an Argilla session.

        :param api_url: URL of the Argilla API. If not provided, uses ARGILLA_API_URL env var
        :param api_key: API key for authentication. If not provided, uses ARGILLA_API_KEY env var
        :param workspace: Default workspace name for this session
        """
        self.client = Argilla(
            api_key=api_key or os.getenv("ARGILLA_API_KEY"),
            api_url=api_url or os.getenv("ARGILLA_API_URL"),
        )
        self.default_workspace = workspace
        logger.debug(
            "Initialized Argilla session with default workspace: %s",
            self.default_workspace,
        )

        # Used to define `rg.Response` objects – see https://docs.argilla.io/latest/reference/argilla/records/responses/#format-per-question-type
        # These are unique identifiers for each question asked on the record. In the
        # setup as configured we only ask one question, with name 'entities'.
        self._default_question_name = "entities"

    def __repr__(self) -> str:
        """Return a string representation of the Argilla session"""
        return f"<ArgillaSession: workspace={self.default_workspace}>"

    def get_workspace(self, name: str | None = None) -> Workspace:
        """
        Get a workspace by name.

        :param name: Name of the workspace to get. If not provided, the session's
            default_workspace will be used.
        :return: The requested Workspace object
        :raises ResourceDoesNotExistError: If the workspace does not exist
        """
        workspace_name = name or self.default_workspace
        logger.info("Fetching workspace: %s", workspace_name)

        if workspace_object := self.client.workspaces(name=workspace_name):
            logger.debug("Successfully retrieved workspace: %s", workspace_object.name)
            return workspace_object
        else:
            raise ResourceDoesNotExistError("Workspace", workspace_name)

    def create_workspace(self, name: str) -> Workspace:
        """
        Create a new workspace in Argilla.

        :param name: Name of the workspace to create
        :return: The created Workspace object
        :raises ResourceAlreadyExistsError: If a workspace with this name already exists
        """
        try:
            # First, check whether the workspace already exists
            self.get_workspace(name)
            raise ResourceAlreadyExistsError("Workspace", name)
        except ResourceDoesNotExistError:
            logger.info("Creating workspace: %s", name)
            workspace = Workspace(name=name)
            created_workspace: Workspace = workspace.create()  # type: ignore[assignment]
            logger.info("Successfully created workspace: %s", created_workspace.name)
            return created_workspace

    def get_dataset(
        self,
        dataset_name: WikibaseID | str,
        workspace: str | None = None,
    ) -> Dataset:
        """
        Get a dataset by its name (or Wikibase ID of concept) in the given workspace.

        :param dataset_name: name of dataset to retrieve
        :param workspace: Name of the workspace to get the dataset from. If not
            provided, uses the session's default_workspace.
        :return: The requested Dataset object
        :raises ResourceDoesNotExistError: If the dataset or workspace does not exist
        """
        logger.info("Fetching dataset '%s'", dataset_name)
        workspace_object = self.get_workspace(workspace)
        if dataset_object := self.client.datasets(
            name=str(dataset_name), workspace=workspace_object
        ):
            logger.debug("Successfully retrieved dataset: %s", dataset_object.name)
            return dataset_object
        else:
            logger.debug("Couldn't find dataset: %s", dataset_name)
            raise ResourceDoesNotExistError("Dataset", str(dataset_name))

    def get_all_datasets(self, workspace: str | None = None) -> list[Dataset]:
        """
        Get all datasets in a workspace.

        :param workspace: Name of the workspace to get the datasets from. If not
            provided, uses the session's default_workspace
        :return: List of Dataset objects in the workspace
        """
        workspace_object = self.get_workspace(workspace)
        datasets = workspace_object.datasets
        logger.info(
            "Found %d dataset(s) in workspace '%s'",
            len(datasets),
            workspace_object.name,
        )
        return datasets

    def _llm_prelabelled_metadata_property(self) -> TermsMetadataProperty:
        """Build the metadata property recording whether a record was pre-labelled."""
        return TermsMetadataProperty(
            name=LLM_PRELABELLED_METADATA_KEY,
            options=["true", "false"],
            title="Pre-labelled by LLM ensemble",
            visible_for_annotators=True,
            client=self.client,
        )

    def create_dataset(
        self,
        concept: Concept,
        workspace: str | None = None,
    ) -> Dataset:
        """
        Create a new dataset for a concept in the given workspace.

        :param concept: Concept object to create a dataset for
        :param workspace: Name of the workspace to create the dataset in. If not
            provided, uses the session's default_workspace
        :return: The created Dataset object
        :raises ResourceAlreadyExistsError: If the dataset already exists
        :raises ValueError: If the supplied concept doesn't have a Wikibase ID
        """
        logger.info("Creating dataset for concept: %s", concept)

        workspace_object = self.get_workspace(workspace)
        if not concept.wikibase_id:
            raise ValueError(
                f"Concept '{concept}' must have a Wikibase ID to create a dataset"
            )

        try:
            self.get_dataset(concept.wikibase_id, workspace)
            raise ResourceAlreadyExistsError("Dataset", str(concept.wikibase_id))
        except ResourceDoesNotExistError:
            pass

        settings = Settings(
            guidelines="Highlight the entity if it is present in the text",
            fields=[TextField(name="text", title="Text", use_markdown=True)],
            questions=[
                SpanQuestion(
                    name=self._default_question_name,
                    field="text",
                    labels={str(concept.wikibase_id): concept.preferred_label},
                    required=True,
                    allow_overlapping=False,
                )
            ],
            metadata=[self._llm_prelabelled_metadata_property()],
            distribution=TaskDistribution(min_submitted=2),
            allow_extra_metadata=True,
        )
        dataset = Dataset(
            name=str(concept.wikibase_id),
            workspace=workspace_object,
            settings=settings,
            client=self.client,
        )
        created_dataset = dataset.create()
        logger.info(
            "Successfully created dataset %s for concept %s in workspace %s",
            created_dataset.name,
            concept,
            workspace_object.name,
        )
        return created_dataset

    def copy_dataset(
        self,
        dataset_name: str,
        workspace: str | None = None,
        new_workspace: str | None = None,
        new_name: str | None = None,
    ) -> Dataset:
        """
        Copy a dataset to a new dataset name or workspace.

        :param dataset: Existing dataset in Argilla
        :param workspace: Name of the workspace to get the dataset from. If not
            provided, uses the session's default_workspace.
        :param new_workspace: Workspace to push new dataset to
        :param new_name: Name of new dataset
        :return Dataset: new dataset
        """

        if not (new_workspace or new_name):
            raise ValueError("One of new_workspace or new_name must be specified.")

        existing_dataset = self.get_dataset(
            dataset_name=dataset_name,
            workspace=workspace,
        )
        existing_records = list(existing_dataset.records)

        if new_workspace:
            new_workspace_object = self.get_workspace(new_workspace)
        else:
            new_workspace_object = existing_dataset.workspace

        new_dataset_name = new_name or existing_dataset.name

        if (
            new_workspace_object == existing_dataset.workspace
            and new_dataset_name == existing_dataset.name
        ):
            raise ResourceAlreadyExistsError(
                "Dataset",
                resource_name=f"{new_dataset_name} (workspace {new_workspace_object.name})",
            )

        logger.info(
            f"Copying dataset {existing_dataset.name} (workspace {existing_dataset.workspace.name}) to new dataset {new_dataset_name} in {new_workspace_object.name}"
        )

        new_dataset = Dataset(
            name=new_dataset_name,
            workspace=new_workspace_object,
            settings=existing_dataset.settings,
        )

        new_dataset.create()
        new_dataset.records.log(existing_records)

        return new_dataset

    @lru_cache(maxsize=64)
    def _get_user_by_id(self, user_id: UUID | str) -> User | None:
        """
        Get user object by ID.

        :param user_id: User ID to look up
        :return: User object if found, None otherwise
        """
        return self.client.users(id=user_id)

    @lru_cache(maxsize=64)
    def _get_user_by_username(self, username: str) -> User | None:
        """
        Get user object by username.

        :param username: Username to look up
        :return: User object if found, None otherwise
        """
        return self.client.users(username=username)

    @overload
    def get_user(self, *, username: str) -> User: ...

    @overload
    def get_user(self, *, user_id: UUID | str) -> User: ...

    def get_user(
        self,
        *,  # Force keyword-only args
        username: str | None = None,
        user_id: UUID | str | None = None,
    ) -> User:
        """
        Get user object by username or ID.

        :param username: Username to look up
        :param user_id: User ID to look up
        :return: User object
        :raises ValueError: If both or neither username and user_id are provided
        :raises ResourceDoesNotExistError: If the user is not found
        """
        if not (username or user_id):
            raise ValueError("One of 'username' or 'user_id' must be provided")
        if username and user_id:
            raise ValueError("Only one of 'username' or 'user_id' must be provided")

        if user_id is not None:
            user = self._get_user_by_id(user_id)
            identifier = str(user_id)
        else:
            assert username is not None
            user = self._get_user_by_username(username)
            identifier = username

        if not user:
            raise ResourceDoesNotExistError("User", identifier)
        return user

    def create_user(
        self,
        username: str,
        password: str | None = None,
        first_name: str | None = None,
        last_name: str | None = None,
        role: Role | str = Role.annotator,
    ) -> User:
        """
        Create a new user in Argilla.

        :param username: Username for the new user. Must be unique in Argilla
        :param password: Password for the new user. If not provided, a random one will
            be generated
        :param first_name: First name of the new user. Defaults to username if not
            provided
        :param last_name: Last name of the new user
        :param role: Role of the new user. Can be a Role enum or string. Default is
            Role.annotator. Options are:
            - Role.annotator or "annotator": Can annotate records and submit responses
            - Role.admin or "admin": Full administrative access
            - Role.owner or "owner": Full ownership of the workspace
        :return: The created User object
        :raises ResourceAlreadyExistsError: If a user with this username already exists
        """
        logger.info("Creating user: %s (role: %s)", username, role)

        # First, check whether the user already exists
        try:
            self.get_user(username=username)
            raise ResourceAlreadyExistsError("User", username)
        except ResourceDoesNotExistError:
            # The user doesn't exist so we can go ahead and create it
            pass

        user = User(
            username=username,
            password=password,
            first_name=first_name or username,
            last_name=last_name,
            role=Role(role),
        )
        created_user = user.create()
        logger.info("Successfully created user: %s", created_user.username)
        return created_user

    def _modify_user_workspace(
        self,
        username: str,
        workspace: str | None,
        action: Literal["add", "remove"],
    ):
        """
        Modify a user's workspace membership.

        :param username: Username of the user to modify
        :param workspace: Name of the workspace to add the user to or remove the user
            from. If not provided, use the session's default workspace.
        :param action: The action to perform. Must be either "add" or "remove".
        :raises ResourceDoesNotExistError: If the user or workspace does not exist
        :raises ValueError: If action is not "add" or "remove"
        """
        workspace_name = workspace or self.default_workspace
        logger.info(
            "%s user '%s' to workspace '%s'", action.title(), username, workspace_name
        )

        workspace_object = self.get_workspace(workspace_name)
        user_object = self.get_user(username=username)

        if action.lower() == "add":
            user_object.add_to_workspace(workspace_object)
        elif action.lower() == "remove":
            user_object.remove_from_workspace(workspace_object)
        else:
            raise ValueError(f"Unknown action: {action}")

        logger.info(
            "%s user '%s' to workspace '%s'", action.lower(), username, workspace_name
        )

    def add_user_to_workspace(self, username: str, workspace: str | None = None):
        """
        Add an existing user to a workspace.

        :param username: Username of the user to add
        :param workspace: Name of the workspace to add the user to. If not provided,
            uses the session's default_workspace
        :raises ResourceDoesNotExistError: If the user or workspace does not exist
        """
        self._modify_user_workspace(
            username=username, workspace=workspace, action="add"
        )

    def remove_user_from_workspace(self, username: str, workspace: str | None = None):
        """
        Remove a user from a workspace.

        :param username: Username of the user to remove
        :param workspace: Name of the workspace to remove the user from. If not
            provided, uses the session's default_workspace
        :raises ResourceDoesNotExistError: If the user or workspace does not exist
        """
        self._modify_user_workspace(
            username=username, workspace=workspace, action="remove"
        )

    def _group_spans_by_labeller(
        self,
        spans: list[Span],
        default_users: list[str] | None,
    ) -> dict[str, list[Span]]:
        """
        Group spans by labeller, using default_users for spans without labellers.

        :param spans: List of Span objects to group
        :param default_users: Usernames to use for spans without labellers
        :return: Dictionary mapping labeller names to their spans
        """
        spans_by_labeller = defaultdict(list)
        for span in spans:
            if span.labellers:
                for labeller in span.labellers:
                    spans_by_labeller[labeller].append(span)
            elif default_users:
                for default_user in default_users:
                    spans_by_labeller[default_user].append(span)
            else:
                logger.warning(
                    "Span '%s' has no labellers and no default users provided, skipping",
                    span.labelled_text,
                )
        return spans_by_labeller

    def _spans_to_argilla_value(
        self,
        spans: list[Span],
        wikibase_id: WikibaseID | str,
    ) -> list[dict]:
        """
        Transform Span objects to Argilla span format.

        :param spans: List of Span objects to transform
        :param wikibase_id: The dataset's wikibase ID (used as the label)
        :return: List of span dictionaries in Argilla format
        """
        expected_label = str(wikibase_id)
        span_values = []
        for span in spans:
            concept_id = str(span.concept_id) if span.concept_id else None
            if not concept_id:
                logger.warning("Span has no concept_id, skipping")
                continue
            if concept_id != expected_label:
                logger.warning(
                    f"Span has concept_id '{concept_id}' but dataset expects '{expected_label}', skipping"
                )
                continue
            span_values.append(
                {
                    "start": span.start_index,
                    "end": span.end_index,
                    "label": concept_id,
                }
            )
        return span_values

    def _create_argilla_responses_for_labelled_passage(
        self,
        labelled_passage: LabelledPassage,
        wikibase_id: WikibaseID | str,
        default_users: list[str] | None,
    ) -> list[Response]:
        """
        Create Response objects for all labellers in a passage.

        For passages with spans, creates one response per labeller with their spans.
        For passages without spans or where all spans are filtered out, creates
        a response with empty spans to represent a negative example.

        :param labelled_passage: LabelledPassage containing spans to upload
        :param wikibase_id: The dataset's wikibase ID (used as the label)
        :param default_users: Usernames to use for spans without labellers
        :return: List of Response objects for Argilla
        """
        # If passage has no spans and no default users, we can't create a response
        if not labelled_passage.spans and not default_users:
            logger.warning(
                "Passage has no spans and no default users provided, skipping"
            )
            return []

        spans_by_labeller: dict[str, list[Span]] = self._group_spans_by_labeller(
            labelled_passage.spans, default_users
        )

        # If no labellers were found (empty dict), use the default users for a negative example
        if not spans_by_labeller and default_users:
            spans_by_labeller = {user: [] for user in default_users}

        responses = []
        for labeller, labeller_spans in spans_by_labeller.items():
            try:
                user = self.get_user(username=labeller)
            except ResourceDoesNotExistError:
                logger.warning(
                    f"User '{labeller}' not found in Argilla, skipping their annotations"
                )
                continue

            if not user.id:
                logger.warning(
                    f"User '{labeller}' has no ID, skipping their annotations"
                )
                continue

            # Get span values (may be empty for negative examples)
            span_values = self._spans_to_argilla_value(labeller_spans, wikibase_id)

            # Always create a response, even with empty spans (for negative examples)
            responses.append(
                Response(
                    question_name=self._default_question_name,
                    value=span_values,
                    user_id=user.id,
                    status=ResponseStatus.submitted,
                )
            )

        return responses

    @overload
    def _predict_suggestion_spans_and_score(
        self,
        suggestion_model: Ensemble,
        texts: list[str],
        batch_size: int,
        span_aggregator: SpanAggregator,
    ) -> Sequence[tuple[list[Span], float]]: ...

    @overload
    def _predict_suggestion_spans_and_score(
        self,
        suggestion_model: Classifier,
        texts: list[str],
        batch_size: int,
    ) -> Sequence[tuple[list[Span], None]]: ...

    def _predict_suggestion_spans_and_score(
        self,
        suggestion_model: Classifier | Ensemble,
        texts: list[str],
        batch_size: int,
        span_aggregator: SpanAggregator | None = None,
    ) -> Sequence[tuple[list[Span], float | None]]:
        """
        Predict spans to suggest to annotators, with a confidence score where available.

        For an Ensemble, the per-classifier spans are reduced to a single set of spans
        by `span_aggregator`, and scored by the ensemble's majority vote. A single
        classifier has no equivalent notion of agreement, so it needs no aggregator and
        its spans are unscored.

        :param suggestion_model: The classifier or ensemble to predict with
        :param texts: The passage texts to predict on
        :param batch_size: Number of texts to predict on at a time
        :param span_aggregator: Reduces an ensemble's per-classifier spans to one set.
            Required for an Ensemble, and not used for a single Classifier.
        :return: A (spans, score) tuple per text, in the order the texts were given
        """
        if isinstance(suggestion_model, Ensemble):
            if span_aggregator is None:
                raise ValueError(
                    "A span_aggregator is required to reduce an ensemble's "
                    "per-classifier spans to a single set of suggested spans"
                )
            spans_per_classifier_per_passage = suggestion_model.predict(
                texts, batch_size=batch_size
            )
            majority_vote = MajorityVote()
            return [
                (
                    span_aggregator(spans_per_classifier),
                    float(majority_vote(spans_per_classifier)),
                )
                for spans_per_classifier in spans_per_classifier_per_passage
            ]

        return [
            (spans, None)
            for spans in suggestion_model.predict(texts, batch_size=batch_size)
        ]

    def _ensure_llm_prelabelled_metadata_property(self, dataset: Dataset) -> None:
        """Declare the pre-labelling metadata property on a dataset which lacks it."""
        if LLM_PRELABELLED_METADATA_KEY in {
            metadata_property.name for metadata_property in dataset.settings.metadata
        }:
            return

        logger.info(
            "Adding the '%s' metadata property to dataset: %s",
            LLM_PRELABELLED_METADATA_KEY,
            dataset.name,
        )
        dataset.settings.metadata.add(self._llm_prelabelled_metadata_property())
        dataset.update()

    def add_labelled_passages(
        self,
        labelled_passages: list[LabelledPassage],
        wikibase_id: WikibaseID | str,
        workspace: str | None = None,
        users: list[str] | None = None,
        suggestion_model: Classifier | Ensemble | None = None,
        suggestion_batch_size: int = 15,
        span_aggregator: SpanAggregator | None = None,
    ) -> Dataset:
        """
        Add labelled passages to an existing dataset in Argilla.

        Any spans in the labelled passages are added as completed responses for each
        labeller. Labellers can be provided in the spans themselves, or overwritten by
        the `users` argument.

        If a `suggestion_model` is provided, it predicts on every passage and its spans
        are attached as Argilla suggestions: hints which every annotator sees and can
        accept or reject. Every passage gets a suggestion, empty ones included, so that
        a passage the model judged negative is distinguishable from one it never saw.
        Suggestions are kept separate from the passages' own spans, so model predictions
        are never mistaken for submitted human responses.

        Every record also records whether it was pre-labelled under the
        `llm_prelabelled` metadata key, which Argilla exposes in its metadata filter
        and sort controls.

        :param labelled_passages: List of LabelledPassage objects to add.
        :param wikibase_id: Wikibase ID of the dataset to add passages to
        :param workspace: Name of the workspace to add passages to. If not provided,
            the session's default_workspace will be used
        :param users: Optional list of usernames to attribute spans to if they have no
            labellers. If not provided, spans without labellers will be skipped.
        :param suggestion_model: Optional classifier or ensemble whose predictions are
            attached to each record as suggestions for annotators
        :param suggestion_batch_size: Number of passages the suggestion_model predicts
            on at a time
        :param span_aggregator: Reduces an ensemble suggestion_model's per-classifier
            spans to a single set of spans. Defaults to UnionAggregator, which suggests
            every span any of the ensemble's classifiers predicted.
        :return: The updated dataset
        :raises ResourceDoesNotExistError: If the dataset or workspace does not exist
        """
        dataset = self.get_dataset(wikibase_id, workspace)
        self._ensure_llm_prelabelled_metadata_property(dataset)
        logger.info(
            "Pushing %d labelled passages to dataset: %s",
            len(labelled_passages),
            dataset.name,
        )

        suggested_spans_and_score: Sequence[tuple[list[Span], float | None]] | None = (
            None
        )
        if suggestion_model is not None:
            logger.info(
                "Predicting suggestions for %d passages with %s",
                len(labelled_passages),
                suggestion_model,
            )
            texts = [passage.text for passage in labelled_passages]
            suggested_spans_and_score = (
                self._predict_suggestion_spans_and_score(
                    suggestion_model,
                    texts,
                    suggestion_batch_size,
                    span_aggregator or UnionAggregator(),
                )
                if isinstance(suggestion_model, Ensemble)
                else self._predict_suggestion_spans_and_score(
                    suggestion_model, texts, suggestion_batch_size
                )
            )

        records = []
        for idx, passage in enumerate(labelled_passages):
            fields = {
                "text": passage.text,
            }

            responses = self._create_argilla_responses_for_labelled_passage(
                passage, wikibase_id, users
            )

            suggestions = None
            if suggested_spans_and_score is not None:
                spans, score = suggested_spans_and_score[idx]
                span_values = self._spans_to_argilla_value(spans, wikibase_id)
                # an empty suggestion is still attached, so that a passage the model
                # judged negative is distinguishable from one it never saw
                suggestions = [
                    Suggestion(
                        question_name=self._default_question_name,
                        value=span_values,
                        # a span question scores each span separately, and rejects a
                        # single value. The score is passage-level, so it's repeated.
                        score=[score] * len(span_values)
                        if score is not None and span_values
                        else None,
                        agent=str(suggestion_model),
                        type="model",
                    )
                ]

            metadata = self._format_metadata_keys_for_argilla(passage.metadata)
            metadata[LLM_PRELABELLED_METADATA_KEY] = (
                "true" if suggested_spans_and_score is not None else "false"
            )

            record = Record(
                id=str(uuid.uuid4()),
                fields=fields,  # type: ignore
                responses=responses,
                suggestions=suggestions,
                metadata=metadata,
            )
            records.append(record)

        if suggested_spans_and_score is not None:
            logger.info(
                "Suggested at least one span on %d of %d records",
                sum(1 for spans, _ in suggested_spans_and_score if spans),
                len(records),
            )

        logger.debug("Formatted %d records for Argilla ingestion", len(records))
        dataset.records.log(records)
        logger.info(
            "Successfully pushed %d labelled passages to dataset: %s",
            len(labelled_passages),
            dataset.name,
        )
        return dataset

    def get_labelled_passages(
        self,
        wikibase_id: WikibaseID | str,
        workspace: str | None = None,
        include_statuses: Sequence[ResponseStatus] | None = None,
        limit: int | None = None,
        merge_responses_by_text: bool = True,
    ) -> list[LabelledPassage]:
        """
        Pull labelled passages from a dataset.

        Creates one LabelledPassage per response. For records with multiple responses
        (e.g., from different labellers), each response will produce a separate passage.
        This allows downstream code to explicitly decide how to merge or aggregate
        across labellers.

        :param wikibase_id: Wikibase ID of the dataset to pull passages from
        :param workspace: Name of the workspace to pull passages from. If not provided,
            the session's default_workspace will be used
        :param include_statuses: Response statuses to include. Defaults to submitted
            responses only.
        :param limit: Max number of records to pull (note: may return more passages if
            records have multiple responses)
        :param merge_responses_by_text: Whether to merge responses from multiple
            labellers into single passages with combined spans. Defaults to True. If
            False, each response will be returned as a separate passage, which may be
            useful for tracking individual labeller contributions
        :return: List of LabelledPassage objects, one per response (or merged by text
            if merge_responses_by_text=True)
        :raises ResourceDoesNotExistError: If the dataset or workspace does not exist
        """
        dataset = self.get_dataset(wikibase_id, workspace)

        if include_statuses is None:
            include_statuses = [ResponseStatus.submitted]

        logger.info(
            "Pulling labelled passages from dataset: %s (limit: %s, statuses: %s)",
            dataset.name,
            limit or "none",
            ", ".join(str(s.value) for s in include_statuses),
        )

        passages = []
        for record in dataset.records(with_responses=True, limit=limit):
            text = record.fields.get("text", "")
            if not text:
                continue

            # create a LabelledPassage for each response in each record
            for response in record.responses:
                if response.status not in include_statuses:
                    continue

                user = self.get_user(user_id=response.user_id)
                labeller = user.username if user else str(response.user_id)

                spans = []
                if response.value:
                    for span_data in response.value:
                        span = Span(
                            text=text,
                            start_index=span_data["start"],
                            end_index=span_data["end"],
                            concept_id=span_data["label"],
                            labellers=[labeller],
                            timestamps=[record.updated_at or record.inserted_at],
                        )
                        spans.append(span)

                passages.append(
                    LabelledPassage(
                        text=text,
                        metadata=record.metadata,
                        spans=spans,
                    )
                )

        logger.info("Pulled %d labelled passages", len(passages))
        if merge_responses_by_text:
            merged_passages = consolidate_passages_by_text(passages)
            logger.info(
                "Merged %d responses into %d LabelledPassages",
                len(passages),
                len(merged_passages),
            )
            return merged_passages
        else:
            return passages

    def _format_metadata_keys_for_argilla(
        self, metadata: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Format metadata keys for Argilla by lowercasing and replacing dots with hyphens.

        :param metadata: Dictionary of metadata to format
        :return: Dictionary with formatted keys
        :raises ValueError: If normalizing keys would cause a collision
        """
        if not metadata:
            return {}

        formatted = {}
        for key, value in metadata.items():
            normalized_key = key.replace(".", "-").lower()
            if normalized_key in formatted:
                raise ValueError(
                    f"Metadata key collision: both '{key}' and another key "
                    f"normalize to '{normalized_key}'. Please ensure metadata "
                    f"keys are unique after lowercasing and replacing dots with hyphens."
                )
            formatted[normalized_key] = value

        return formatted


def label_passages_with_classifier(
    classifier: Classifier,
    labelled_passages: list[LabelledPassage],
    batch_size: int = 16,
    show_progress: bool = False,
    include_prediction_probabilities: bool = False,
) -> list[LabelledPassage]:
    """
    Label passages using the provided classifier.

    Overwrites any spans that already exist in the labelled passages.

    If `include_prediction_probabilities` is set and the classifier is a
    `ProbabilityCapableClassifier`, the passage-level P(class=1) is stored under
    `metadata["prediction_probability"]` on every output passage, including negatives.
    """

    input_texts = [lp.text for lp in labelled_passages]
    model_predicted_spans = classifier.predict(
        input_texts,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    prediction_probabilities: list[float] | None = None
    if include_prediction_probabilities and isinstance(
        classifier, ProbabilityCapableClassifier
    ):
        prediction_probabilities = classifier.predict_proba_batch(input_texts)

    output_labelled_passages = []
    for idx, labelled_passage in enumerate(labelled_passages):
        update: dict = {"spans": model_predicted_spans[idx]}
        if prediction_probabilities is not None:
            update["metadata"] = {
                **labelled_passage.metadata,
                "prediction_probability": prediction_probabilities[idx],
            }
        output_labelled_passages.append(
            labelled_passage.model_copy(update=update, deep=True)
        )

    return output_labelled_passages


ArgillaConfig = NamedTuple(
    "ArgillaConfig",
    [
        ("api_key", SecretStr),
        ("url", str),
    ],
)
