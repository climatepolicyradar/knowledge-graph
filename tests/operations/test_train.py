import asyncio
import os
import threading
import time
from pathlib import Path
from unittest.mock import ANY, AsyncMock, MagicMock, Mock, patch

import pytest
from wandb.errors.errors import CommError

from knowledge_graph.classifier import ModelPath
from knowledge_graph.classifier.large_language_model import LLMClassifierPrompt
from knowledge_graph.classifier.targets import TargetClassifier
from knowledge_graph.cloud import AwsEnv, Namespace
from knowledge_graph.concept import Concept
from knowledge_graph.config import wandb_model_artifact_filename
from knowledge_graph.identifiers import ClassifierID, WikibaseID
from knowledge_graph.labelled_passage import LabelledPassage
from knowledge_graph.operations.train import (
    StorageLink,
    StorageUpload,
    classifier_exists_in_wandb,
    create_and_link_model_artifact,
    deduplicate_training_data,
    get_next_version,
    limit_and_balance_training_samples,
    run_training,
    train_classifier,
    upload_model_artifact,
)
from knowledge_graph.span import Span


@pytest.mark.parametrize(
    "aws_env, expected_bucket",
    [
        (AwsEnv.labs, "cpr-labs-models"),
        (AwsEnv.sandbox, "cpr-sandbox-models"),
        (AwsEnv.staging, "cpr-staging-models"),
        (AwsEnv.production, "cpr-prod-models"),
    ],
)
def test_upload_model_artifact(aws_env, expected_bucket, tmp_path):
    # Create a mock classifier
    mock_classifier = Mock()
    mock_classifier.name = "test_classifier"

    # Create a temporary file to upload
    test_file_path = Path(os.path.join(tmp_path, wandb_model_artifact_filename))
    with open(test_file_path, "w") as f:
        f.write("test model content")

    # Create a mock S3 client
    mock_s3_client = Mock()

    target_path = "Q123/v4prnc54"
    storage_upload = StorageUpload(
        target_path=target_path,
        next_version="v3",
        aws_env=aws_env,
    )

    # Call the function
    bucket, key = upload_model_artifact(
        classifier=mock_classifier,
        classifier_path=test_file_path,
        storage_upload=storage_upload,
        s3_client=mock_s3_client,
    )

    # Assert the correct bucket was used
    assert bucket == expected_bucket

    # Assert the key structure is correct
    assert key == f"Q123/v4prnc54/v3/{wandb_model_artifact_filename}"

    # Verify that the upload_file method was called with correct arguments
    mock_s3_client.upload_file.assert_called_once_with(
        test_file_path,
        expected_bucket,
        key,
        ExtraArgs={"ContentType": "application/octet-stream"},
        Callback=ANY,
    )


@pytest.mark.parametrize(
    ("classifier_class_to_spec", "extra_metadata"),
    [
        (None, {}),
        (TargetClassifier, {"compute_environment": {"gpu": True}}),
    ],
)
@pytest.mark.asyncio
async def test_run_training(
    classifier_class_to_spec, extra_metadata, MockedWikibaseSession, mock_s3_client
):
    mock_s3_client.create_bucket(
        Bucket="cpr-labs-models",
        CreateBucketConfiguration={"LocationConstraint": "eu-west-1"},
    )

    # Setup test data
    mock_classifier = Mock(spec=classifier_class_to_spec)
    mock_classifier.fit.return_value = None
    mock_classifier._deprecated_save_using_pickle.return_value = None
    mock_classifier.id = "aaaa2222"
    mock_classifier.version = None
    # Set model_name to a non-OpenRouter model to avoid pricing lookups
    mock_classifier.model_name = "gpt-4"

    mock_concept = Mock()
    mock_concept.id = "5d4xcy5g"
    mock_concept.wikibase_revision = 12300
    mock_concept.labelled_passages = []
    mock_classifier.concept = mock_concept

    mock_path = Path("tests/fixtures/data/processed/classifiers")
    mock_artifact = Mock(_version="v0")
    mock_artifact_instance = Mock()

    mock_file = MagicMock()
    mock_new_file_context_manager = MagicMock()
    mock_new_file_context_manager.__enter__ = Mock(return_value=mock_file)
    mock_new_file_context_manager.__exit__ = Mock(return_value=None)
    mock_artifact_instance.new_file.return_value = mock_new_file_context_manager

    with (
        patch(
            "knowledge_graph.classifier.ClassifierFactory.create",
            return_value=mock_classifier,
        ),
        patch("knowledge_graph.config.classifier_dir", mock_path),
        patch("knowledge_graph.operations.train.validate_params"),
        patch("wandb.init"),
        patch(
            "wandb.Api", return_value=Mock(artifact=Mock(return_value=mock_artifact))
        ),
        patch(
            "wandb.Artifact", return_value=mock_artifact_instance
        ) as mock_artifact_class,
        patch(
            "knowledge_graph.operations.get_concept.ArgillaSession"
        ) as mock_argilla_session,
        patch("knowledge_graph.operations.train.evaluate_classifier") as mock_evaluate,
        patch(
            "knowledge_graph.operations.train.classifier_exists_in_wandb",
            return_value=False,
        ),
    ):
        mock_argilla_instance = Mock()
        mock_argilla_instance.get_labelled_passages.return_value = []
        mock_argilla_session.return_value = mock_argilla_instance

        mock_metrics_df = Mock()
        mock_labelled_passages = []
        mock_confusion_matrix = Mock()
        mock_evaluate.return_value = (
            mock_metrics_df,
            mock_labelled_passages,
            mock_confusion_matrix,
        )

        result = await run_training(
            wikibase_id=WikibaseID("Q787"),
            track_and_upload=True,
            aws_env=AwsEnv.labs,
            s3_client=mock_s3_client,
        )

        # Two artifacts are created: a model and a set of labelled passages
        assert mock_artifact_class.call_count == 2

        model_artifact_call = mock_artifact_class.call_args_list[0]
        assert model_artifact_call[1]["name"] == mock_classifier.id
        assert model_artifact_call[1]["type"] == "model"
        assert model_artifact_call[1]["metadata"] == {
            "aws_env": "labs",
            "classifier_name": mock_classifier.name,
            "concept_id": mock_classifier.concept.id,
            "concept_wikibase_revision": mock_classifier.concept.wikibase_revision,
            **extra_metadata,
        }

        labelled_passages_call = mock_artifact_class.call_args_list[1]
        assert (
            labelled_passages_call[1]["name"]
            == f"{mock_classifier.id}-labelled-passages"
        )
        assert labelled_passages_call[1]["type"] == "labelled_passages"

    assert result == mock_classifier


def test_create_and_link_model_artifact():
    # Given there's a model that's been uploaded to S3
    mock_run = Mock()
    mock_classifier = Mock()
    mock_classifier.name = "test_classifier"
    mock_classifier.concept = Mock()
    mock_classifier.concept.id = "5d4xcy5g"
    mock_classifier.concept.wikibase_revision = 12300
    bucket = "cpr-labs-models"
    key = f"Q123/v4prnc54/v3/{wandb_model_artifact_filename}"
    aws_env = AwsEnv.labs

    storage_link = StorageLink(
        bucket=bucket,
        key=key,
        aws_env=aws_env,
    )

    # When it's linked from S3 to a W&B artifact
    with patch("wandb.Artifact") as mock_artifact_class:
        mock_artifact_instance = Mock()
        mock_artifact_class.return_value = mock_artifact_instance

        create_and_link_model_artifact(
            mock_run,
            mock_classifier,
            storage_link,
        )

        # Then the artifact was created with correct parameters
        mock_artifact_class.assert_called_once_with(
            name=mock_classifier.id,
            type="model",
            metadata={
                "aws_env": aws_env.value,
                "classifier_name": "test_classifier",
                "concept_id": "5d4xcy5g",
                "concept_wikibase_revision": 12300,
            },
        )

        # Then the S3 reference was added to the artifact
        mock_artifact_instance.add_reference.assert_called_once_with(
            uri=f"s3://{bucket}/{key}", checksum=True
        )

        # Then the artifact was logged in W&B
        mock_run.log_artifact.assert_called_once_with(
            mock_artifact_instance,
            aliases=[],
        )

        # Then the artifact was waited for
        mock_run.log_artifact.return_value.wait.assert_called_once()


@patch("wandb.Api")
def test_get_next_version_with_existing(mock_api):
    mock_artifact = Mock()
    mock_artifact._version = "v2"
    mock_api.return_value.artifact_exists.return_value = True
    mock_api.return_value.artifact.return_value = mock_artifact

    namespace = Namespace(project=WikibaseID("Q123"), entity="test_entity")
    mock_classifier = Mock()
    mock_classifier.concept.wikibase_id = "Q123"

    wandb_target_entity = f"{namespace.project}/{mock_classifier.id}"
    next_version = get_next_version(namespace, wandb_target_entity, mock_classifier)

    assert next_version == "v3"


@patch("wandb.Api")
def test_get_next_version_with_default(mock_api):
    """A concept with no existing artifact starts at v0."""
    namespace = Namespace(project=WikibaseID("Q123"), entity="test_entity")
    mock_classifier = Mock()
    mock_classifier.concept.wikibase_id = "Q123"

    # False covers both a missing artifact and a project that doesn't exist yet
    mock_api.return_value.artifact_exists.return_value = False

    wandb_target_entity = f"{namespace.project}/{mock_classifier.id}"
    next_version = get_next_version(namespace, wandb_target_entity, mock_classifier)

    assert next_version == "v0"
    # The artifact itself must not be fetched when it doesn't exist
    mock_api.return_value.artifact.assert_not_called()


@patch("wandb.Api")
def test_get_next_version_propagates_transport_errors(mock_api):
    """A network failure must not be mistaken for a missing artifact."""
    namespace = Namespace(project=WikibaseID("Q123"), entity="test_entity")
    mock_classifier = Mock()
    mock_classifier.concept.wikibase_id = "Q123"

    mock_api.return_value.artifact_exists.side_effect = CommError("connection failed")

    target_path = ModelPath(
        wikibase_id=WikibaseID("Q123"), classifier_id=ClassifierID("v4prnc54")
    )
    with pytest.raises(CommError):
        get_next_version(namespace, target_path, mock_classifier)


@pytest.mark.parametrize("exists", [True, False])
@patch("wandb.Api")
def test_classifier_exists_in_wandb(mock_api, exists):
    """
    Existence is delegated to W&B rather than inferred from error messages.

    `artifact_exists` reports False both when the artifact is missing and when the
    project doesn't exist at all, which is the case for a never-before-trained concept.
    """
    mock_api.return_value.artifact_exists.return_value = exists

    namespace = Namespace(project=WikibaseID("Q123"), entity="test_entity")
    target_path = ModelPath(
        wikibase_id=WikibaseID("Q123"), classifier_id=ClassifierID("v4prnc54")
    )

    assert classifier_exists_in_wandb(namespace=namespace, target_path=target_path) is (
        exists
    )
    mock_api.return_value.artifact_exists.assert_called_once_with(
        "test_entity/Q123/v4prnc54:latest"
    )


@patch("wandb.Api")
def test_classifier_exists_in_wandb_propagates_transport_errors(mock_api):
    """A network failure must not be reported as a missing classifier."""
    mock_api.return_value.artifact_exists.side_effect = CommError("connection failed")

    namespace = Namespace(project=WikibaseID("Q123"), entity="test_entity")
    target_path = ModelPath(
        wikibase_id=WikibaseID("Q123"), classifier_id=ClassifierID("v4prnc54")
    )

    with pytest.raises(CommError):
        classifier_exists_in_wandb(namespace=namespace, target_path=target_path)


@pytest.mark.asyncio
async def test_run_training_uploads_labelled_passages_when_evaluate_is_true(
    MockedWikibaseSession, mock_s3_client
):
    """Test that labelled passages artifact is created and uploaded when evaluate=True and track_and_upload=True."""
    mock_s3_client.create_bucket(
        Bucket="cpr-labs-models",
        CreateBucketConfiguration={"LocationConstraint": "eu-west-1"},
    )

    # Setup test data
    mock_classifier = Mock()
    mock_classifier.fit.return_value = None
    mock_classifier._deprecated_save_using_pickle.return_value = None
    mock_classifier.id = "aaaa2222"
    mock_classifier.version = None
    # Set model_name to a non-OpenRouter model to avoid pricing lookups
    mock_classifier.model_name = "gpt-4"

    mock_concept = Mock()
    mock_concept.id = "5d4xcy5g"
    mock_concept.wikibase_revision = 12300
    mock_concept.labelled_passages = []
    mock_classifier.concept = mock_concept

    mock_path = Path("tests/fixtures/data/processed/classifiers")
    mock_artifact = Mock(_version="v0")
    mock_run = MagicMock()
    mock_run.__enter__ = Mock(return_value=mock_run)
    mock_run.__exit__ = Mock(return_value=None)

    # Mock labelled passages that would be returned by evaluate_classifier
    mock_passage_1 = Mock()
    mock_passage_1.model_dump_json.return_value = '{"passage": "test passage 1"}'
    mock_passage_2 = Mock()
    mock_passage_2.model_dump_json.return_value = '{"passage": "test passage 2"}'
    mock_labelled_passages = [mock_passage_1, mock_passage_2]
    mock_metrics_df = Mock()

    with (
        patch(
            "knowledge_graph.classifier.ClassifierFactory.create",
            return_value=mock_classifier,
        ),
        patch("knowledge_graph.config.classifier_dir", mock_path),
        patch("knowledge_graph.operations.train.validate_params"),
        patch("wandb.init", return_value=mock_run),
        patch(
            "wandb.Api", return_value=Mock(artifact=Mock(return_value=mock_artifact))
        ),
        patch("wandb.Artifact") as mock_artifact_class,
        patch(
            "knowledge_graph.operations.get_concept.ArgillaSession"
        ) as mock_argilla_session,
        patch("knowledge_graph.operations.train.evaluate_classifier") as mock_evaluate,
        patch(
            "knowledge_graph.operations.train.classifier_exists_in_wandb",
            return_value=False,
        ),
    ):
        mock_argilla_instance = Mock()
        mock_argilla_instance.get_labelled_passages.return_value = []
        mock_argilla_session.return_value = mock_argilla_instance
        mock_confusion_matrix = Mock()

        # Configure evaluate_classifier to return mock data
        mock_evaluate.return_value = (
            mock_metrics_df,
            mock_labelled_passages,
            mock_confusion_matrix,
        )

        # Create mock artifact instances with proper context manager support
        mock_labelled_passages_artifact = Mock()
        mock_artifact_file = MagicMock()
        mock_context_manager = MagicMock()
        mock_context_manager.__enter__ = Mock(return_value=mock_artifact_file)
        mock_context_manager.__exit__ = Mock(return_value=None)
        mock_labelled_passages_artifact.new_file.return_value = mock_context_manager

        mock_artifact_class.return_value = mock_labelled_passages_artifact

        result = await run_training(
            wikibase_id=WikibaseID("Q787"),
            track_and_upload=True,
            aws_env=AwsEnv.labs,
            s3_client=mock_s3_client,
            evaluate=True,
        )

        assert mock_artifact_class.call_count == 2
        labelled_passages_call = mock_artifact_class.call_args_list[1]
        assert (
            labelled_passages_call[1]["name"]
            == f"{mock_classifier.id}-labelled-passages"
        )
        assert labelled_passages_call[1]["type"] == "labelled_passages"

        log_artifact_calls = mock_run.log_artifact.call_args_list
        assert len(log_artifact_calls) == 2

    assert result == mock_classifier


@pytest.mark.asyncio
async def test_whether_run_training_skips_classifier_when_it_already_exists_in_wandb_and_force_false_is_set(
    MockedWikibaseSession, mock_s3_client
):
    """Test that training is skipped when classifier already exists in W&B."""
    mock_s3_client.create_bucket(
        Bucket="cpr-labs-models",
        CreateBucketConfiguration={"LocationConstraint": "eu-west-1"},
    )

    # Setup test data
    mock_classifier = Mock()
    mock_classifier.fit = Mock()
    mock_classifier._deprecated_save_using_pickle = Mock()
    mock_classifier.id = ClassifierID.generate("existing_classifier")
    mock_classifier.version = None

    mock_concept = Mock()
    mock_concept.id = "5d4xcy5g"
    mock_concept.wikibase_revision = 12300
    mock_concept.labelled_passages = []
    mock_classifier.concept = mock_concept

    mock_path = Path("tests/fixtures/data/processed/classifiers")

    with (
        patch(
            "knowledge_graph.classifier.ClassifierFactory.create",
            return_value=mock_classifier,
        ),
        patch("knowledge_graph.config.classifier_dir", mock_path),
        patch("knowledge_graph.operations.train.validate_params"),
        patch("wandb.init"),
        patch(
            "knowledge_graph.operations.get_concept.ArgillaSession"
        ) as mock_argilla_session,
        patch(
            "knowledge_graph.operations.train.classifier_exists_in_wandb",
            return_value=True,
        ),
        patch("wandb.Artifact") as mock_artifact_class,
    ):
        mock_argilla_instance = Mock()
        mock_argilla_instance.get_labelled_passages.return_value = []
        mock_argilla_session.return_value = mock_argilla_instance

        result = await run_training(
            wikibase_id=WikibaseID("Q787"),
            track_and_upload=True,
            aws_env=AwsEnv.labs,
            s3_client=mock_s3_client,
            force=False,
        )

        # Should return classifier without training
        assert result == mock_classifier

        # Verify training was skipped
        mock_classifier.fit.assert_not_called()
        mock_classifier._deprecated_save_using_pickle.assert_not_called()

        # Verify no artifacts were created
        mock_artifact_class.assert_not_called()


@pytest.mark.asyncio
async def test_run_training_continues_when_openrouter_api_fails(
    MockedWikibaseSession, mock_s3_client
):
    """Test that training continues successfully even when OpenRouter API fails."""
    mock_s3_client.create_bucket(
        Bucket="cpr-labs-models",
        CreateBucketConfiguration={"LocationConstraint": "eu-west-1"},
    )

    mock_classifier = Mock()
    mock_classifier.fit.return_value = None
    mock_classifier._deprecated_save_using_pickle.return_value = None
    mock_classifier.id = "aaaa2222"
    mock_classifier.version = None
    mock_classifier.model_name = "openrouter:openai/gpt-4"  # OpenRouter model

    mock_concept = Mock()
    mock_concept.id = "5d4xcy5g"
    mock_concept.wikibase_revision = 12300
    mock_concept.labelled_passages = []
    mock_classifier.concept = mock_concept

    mock_path = Path("tests/fixtures/data/processed/classifiers")
    mock_artifact = Mock(_version="v0")
    mock_artifact_instance = Mock()

    mock_file = MagicMock()
    mock_new_file_context_manager = MagicMock()
    mock_new_file_context_manager.__enter__ = Mock(return_value=mock_file)
    mock_new_file_context_manager.__exit__ = Mock(return_value=None)
    mock_artifact_instance.new_file.return_value = mock_new_file_context_manager

    mock_run = MagicMock()

    with (
        patch(
            "knowledge_graph.classifier.ClassifierFactory.create",
            return_value=mock_classifier,
        ),
        patch("knowledge_graph.config.classifier_dir", mock_path),
        patch("knowledge_graph.operations.train.validate_params"),
        patch("wandb.init", return_value=mock_run),
        patch(
            "wandb.Api", return_value=Mock(artifact=Mock(return_value=mock_artifact))
        ),
        patch("wandb.Artifact", return_value=mock_artifact_instance) as _,
        patch(
            "knowledge_graph.operations.get_concept.ArgillaSession"
        ) as mock_argilla_session,
        patch("knowledge_graph.operations.train.evaluate_classifier") as mock_evaluate,
        patch(
            "knowledge_graph.operations.train.classifier_exists_in_wandb",
            return_value=False,
        ),
        patch(
            "knowledge_graph.operations.train.get_openrouter_pricing", return_value=None
        ) as mock_pricing,
        patch(
            "knowledge_graph.operations.train.get_aws_ssm_param",
            return_value="test-openrouter-key",
        ),
    ):
        mock_argilla_instance = Mock()
        mock_argilla_instance.get_labelled_passages.return_value = []
        mock_argilla_session.return_value = mock_argilla_instance

        mock_metrics_df = Mock()
        mock_labelled_passages = []
        mock_confusion_matrix = Mock()
        mock_evaluate.return_value = (
            mock_metrics_df,
            mock_labelled_passages,
            mock_confusion_matrix,
        )

        result = await run_training(
            wikibase_id=WikibaseID("Q787"),
            track_and_upload=True,
            aws_env=AwsEnv.labs,
            s3_client=mock_s3_client,
        )

        # Verify the pricing function was called
        mock_pricing.assert_called_once_with("openrouter:openai/gpt-4")

        # Verify training still completed successfully
        assert result == mock_classifier
        mock_classifier.fit.assert_called_once()
        mock_classifier._deprecated_save_using_pickle.assert_called_once()


@pytest.mark.asyncio
async def test_run_training_includes_pricing_when_openrouter_api_succeeds(
    MockedWikibaseSession, mock_s3_client
):
    """Test that OpenRouter pricing is included in W&B config when API succeeds."""
    mock_s3_client.create_bucket(
        Bucket="cpr-labs-models",
        CreateBucketConfiguration={"LocationConstraint": "eu-west-1"},
    )

    # Setup test data with an OpenRouter model
    mock_classifier = Mock()
    mock_classifier.fit.return_value = None
    mock_classifier._deprecated_save_using_pickle.return_value = None
    mock_classifier.id = "aaaa2222"
    mock_classifier.version = None
    mock_classifier.model_name = "openrouter:anthropic/claude-3-5-sonnet"

    mock_concept = Mock()
    mock_concept.id = "5d4xcy5g"
    mock_concept.wikibase_revision = 12300
    mock_concept.labelled_passages = []
    mock_classifier.concept = mock_concept

    mock_path = Path("tests/fixtures/data/processed/classifiers")
    mock_artifact = Mock(_version="v0")
    mock_artifact_instance = Mock()

    mock_file = MagicMock()
    mock_new_file_context_manager = MagicMock()
    mock_new_file_context_manager.__enter__ = Mock(return_value=mock_file)
    mock_new_file_context_manager.__exit__ = Mock(return_value=None)
    mock_artifact_instance.new_file.return_value = mock_new_file_context_manager

    mock_run = MagicMock()

    from knowledge_graph.openrouter_pricing import ModelPricing

    mock_pricing_data = ModelPricing(prompt_price=0.00003, completion_price=0.00015)

    with (
        patch(
            "knowledge_graph.classifier.ClassifierFactory.create",
            return_value=mock_classifier,
        ),
        patch("knowledge_graph.config.classifier_dir", mock_path),
        patch("knowledge_graph.operations.train.validate_params"),
        patch("wandb.init", return_value=mock_run) as mock_wandb_init,
        patch(
            "wandb.Api", return_value=Mock(artifact=Mock(return_value=mock_artifact))
        ),
        patch("wandb.Artifact", return_value=mock_artifact_instance) as _,
        patch(
            "knowledge_graph.operations.get_concept.ArgillaSession"
        ) as mock_argilla_session,
        patch("knowledge_graph.operations.train.evaluate_classifier") as mock_evaluate,
        patch(
            "knowledge_graph.operations.train.classifier_exists_in_wandb",
            return_value=False,
        ),
        patch(
            "knowledge_graph.operations.train.get_openrouter_pricing",
            return_value=mock_pricing_data,
        ) as mock_pricing_func,
        patch(
            "knowledge_graph.operations.train.get_aws_ssm_param",
            return_value="test-openrouter-key",
        ),
    ):
        mock_argilla_instance = Mock()
        mock_argilla_instance.get_labelled_passages.return_value = []
        mock_argilla_session.return_value = mock_argilla_instance

        mock_metrics_df = Mock()
        mock_labelled_passages = []
        mock_confusion_matrix = Mock()
        mock_evaluate.return_value = (
            mock_metrics_df,
            mock_labelled_passages,
            mock_confusion_matrix,
        )

        result = await run_training(
            wikibase_id=WikibaseID("Q787"),
            track_and_upload=True,
            aws_env=AwsEnv.labs,
            s3_client=mock_s3_client,
        )

        # Verify the pricing function was called
        mock_pricing_func.assert_called_once_with(
            "openrouter:anthropic/claude-3-5-sonnet"
        )

        # Verify training completed successfully
        assert result == mock_classifier

        # Verify wandb.init was called with config including pricing
        mock_wandb_init.assert_called_once()
        call_kwargs = mock_wandb_init.call_args[1]
        wandb_config = call_kwargs["config"]

        # Check that pricing fields were added to the config
        assert "prompt_price_usd" in wandb_config
        assert wandb_config["prompt_price_usd"] == 0.00003
        assert "completion_price_usd" in wandb_config
        assert wandb_config["completion_price_usd"] == 0.00015


@pytest.mark.asyncio
async def test_run_training_skips_pricing_for_non_openrouter_models(
    MockedWikibaseSession, mock_s3_client
):
    """Test that OpenRouter pricing is not fetched for non-OpenRouter models."""
    mock_s3_client.create_bucket(
        Bucket="cpr-labs-models",
        CreateBucketConfiguration={"LocationConstraint": "eu-west-1"},
    )

    mock_classifier = Mock()
    mock_classifier.fit.return_value = None
    mock_classifier._deprecated_save_using_pickle.return_value = None
    mock_classifier.id = "aaaa2222"
    mock_classifier.version = None
    mock_classifier.model_name = "gpt-4"  # Not an OpenRouter model

    mock_concept = Mock()
    mock_concept.id = "5d4xcy5g"
    mock_concept.wikibase_revision = 12300
    mock_concept.labelled_passages = []
    mock_classifier.concept = mock_concept

    mock_path = Path("tests/fixtures/data/processed/classifiers")
    mock_artifact = Mock(_version="v0")
    mock_artifact_instance = Mock()

    mock_file = MagicMock()
    mock_new_file_context_manager = MagicMock()
    mock_new_file_context_manager.__enter__ = Mock(return_value=mock_file)
    mock_new_file_context_manager.__exit__ = Mock(return_value=None)
    mock_artifact_instance.new_file.return_value = mock_new_file_context_manager

    mock_run = MagicMock()

    with (
        patch(
            "knowledge_graph.classifier.ClassifierFactory.create",
            return_value=mock_classifier,
        ),
        patch("knowledge_graph.config.classifier_dir", mock_path),
        patch("knowledge_graph.operations.train.validate_params"),
        patch("wandb.init", return_value=mock_run) as mock_wandb_init,
        patch(
            "wandb.Api", return_value=Mock(artifact=Mock(return_value=mock_artifact))
        ),
        patch("wandb.Artifact", return_value=mock_artifact_instance) as _,
        patch(
            "knowledge_graph.operations.get_concept.ArgillaSession"
        ) as mock_argilla_session,
        patch("knowledge_graph.operations.train.evaluate_classifier") as mock_evaluate,
        patch(
            "knowledge_graph.operations.train.classifier_exists_in_wandb",
            return_value=False,
        ),
        patch(
            "knowledge_graph.operations.train.get_openrouter_pricing"
        ) as mock_pricing_func,
    ):
        mock_argilla_instance = Mock()
        mock_argilla_instance.get_labelled_passages.return_value = []
        mock_argilla_session.return_value = mock_argilla_instance

        mock_metrics_df = Mock()
        mock_labelled_passages = []
        mock_confusion_matrix = Mock()
        mock_evaluate.return_value = (
            mock_metrics_df,
            mock_labelled_passages,
            mock_confusion_matrix,
        )

        result = await run_training(
            wikibase_id=WikibaseID("Q787"),
            track_and_upload=True,
            aws_env=AwsEnv.labs,
            s3_client=mock_s3_client,
        )

        mock_pricing_func.assert_not_called()

        # Verify training completed successfully
        assert result == mock_classifier

        # Verify wandb.init was called without pricing fields
        mock_wandb_init.assert_called_once()
        call_kwargs = mock_wandb_init.call_args[1]
        wandb_config = call_kwargs["config"]

        assert "prompt_price_usd" not in wandb_config
        assert "completion_price_usd" not in wandb_config


def _negative_passage(text: str) -> LabelledPassage:
    return LabelledPassage(text=text, spans=[])


def _positive_passage(text: str) -> LabelledPassage:
    return LabelledPassage(
        text=text, spans=[Span(text=text, start_index=0, end_index=min(5, len(text)))]
    )


def test_deduplicate_training_data_removes_passages_present_in_eval_set():
    training = [_negative_passage("a"), _negative_passage("b"), _negative_passage("c")]
    evaluation = [_negative_passage("b"), _negative_passage("d")]
    result = deduplicate_training_data(training, evaluation)
    assert [p.text for p in result] == ["a", "c"]


def test_deduplicate_training_data_with_empty_evaluation_returns_all():
    training = [_negative_passage("a"), _negative_passage("b")]
    result = deduplicate_training_data(training, [])
    assert len(result) == 2


def test_deduplicate_training_data_when_all_overlap_returns_empty():
    training = [_negative_passage("a"), _negative_passage("b")]
    result = deduplicate_training_data(
        training, [_negative_passage("a"), _negative_passage("b")]
    )
    assert result == []


def test_limit_training_samples_output_never_exceeds_max():
    passages = [_positive_passage(f"pos {i}") for i in range(20)] + [
        _negative_passage(f"neg {i}") for i in range(20)
    ]
    result = limit_and_balance_training_samples(passages, max_samples=10)
    assert len(result) <= 10


def test_limit_training_samples_aims_for_balanced_split():
    passages = [_positive_passage(f"pos {i}") for i in range(20)] + [
        _negative_passage(f"neg {i}") for i in range(20)
    ]
    result = limit_and_balance_training_samples(passages, max_samples=10)
    positives = [p for p in result if p.spans]
    negatives = [p for p in result if not p.spans]
    assert len(positives) == 5
    assert len(negatives) == 5


def test_limit_training_samples_fills_remainder_from_larger_class():
    passages = [_positive_passage(f"pos {i}") for i in range(2)] + [
        _negative_passage(f"neg {i}") for i in range(20)
    ]
    result = limit_and_balance_training_samples(passages, max_samples=10)
    positives = [p for p in result if p.spans]
    negatives = [p for p in result if not p.spans]
    assert len(positives) == 2
    assert len(negatives) == 8


def test_limit_training_samples_returns_all_when_below_max():
    passages = [
        _positive_passage("pos 1"),
        _negative_passage("neg 1"),
        _negative_passage("neg 2"),
    ]
    result = limit_and_balance_training_samples(passages, max_samples=10)
    assert len(result) == 3


def test_train_classifier_never_has_two_wandb_runs_active_at_once(tmp_path):
    """
    Concurrent training must not overlap W&B runs.

    `wandb.init()` returns the *previously active* run when one is already active in
    the process, because `reinit` defaults to "return_previous" outside notebooks. Two
    concepts training at the same time would therefore silently share a single run: the
    first one to leave its `with` block finishes the run, and the other's artifact
    commit then dies with "context canceled".
    """
    active = 0
    max_active = 0
    state_lock = threading.Lock()

    class FakeRun:
        """Stands in for a W&B run, recording how many are active at once."""

        def __init__(self):
            self.summary = {}

        def __enter__(self):
            nonlocal active, max_active
            with state_lock:
                active += 1
                max_active = max(max_active, active)
            return self

        def __exit__(self, *exc_info):
            nonlocal active
            with state_lock:
                active -= 1
            return False

    def make_classifier() -> Mock:
        classifier = Mock()
        classifier.id = ClassifierID("aaaa2222")
        classifier.version = None
        classifier.model_name = "gpt-4"
        # Hold the run open long enough for a second thread to reach wandb.init()
        classifier.fit.side_effect = lambda *args, **kwargs: time.sleep(0.3)
        return classifier

    def train(wikibase_id: str) -> None:
        asyncio.run(
            train_classifier(
                classifier=make_classifier(),
                wikibase_id=WikibaseID(wikibase_id),
                track_and_upload=True,
                aws_env=AwsEnv.labs,
                s3_client=Mock(),
                evaluate=False,
            )
        )

    with (
        patch("knowledge_graph.operations.train.validate_params"),
        patch("wandb.init", new=lambda **kwargs: FakeRun()),
        patch("knowledge_graph.operations.train.get_next_version", return_value="v0"),
        patch(
            "knowledge_graph.operations.train.get_local_classifier_path",
            return_value=tmp_path / "model.pickle",
        ),
        patch(
            "knowledge_graph.operations.train.upload_model_artifact",
            return_value=("bucket", "key"),
        ),
        patch("knowledge_graph.operations.train.create_and_link_model_artifact"),
    ):
        threads = [
            threading.Thread(target=train, args=(wikibase_id,))
            for wikibase_id in ("Q2420", "Q2421")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    assert max_active == 1, (
        f"{max_active} W&B runs were active at once; concurrent runs in one process "
        "share a single run object and corrupt each other"
    )


@pytest.mark.asyncio
async def test_run_training_builds_llm_prompt_from_concept_store():
    concept = Concept(
        preferred_label="permits and licenses", wikibase_id=WikibaseID("Q1283")
    )
    prompt = LLMClassifierPrompt(system_prompt_template="{concept_description}")
    with (
        patch(
            "knowledge_graph.operations.train.get_concept_async",
            new_callable=AsyncMock,
            return_value=concept,
        ),
        patch("knowledge_graph.operations.train.WikibaseSession"),
        patch(
            "knowledge_graph.operations.train.build_llm_classifier_prompt_async",
            new_callable=AsyncMock,
            return_value=prompt,
        ) as mock_build,
        patch(
            "knowledge_graph.operations.train.ClassifierFactory.create"
        ) as mock_create,
        patch(
            "knowledge_graph.operations.train.train_classifier", new_callable=AsyncMock
        ),
        patch("knowledge_graph.operations.train.validate_params"),
    ):
        mock_create.return_value.model_name = "local-model"
        await run_training(
            wikibase_id=WikibaseID("Q1283"),
            track_and_upload=False,
            aws_env=AwsEnv.labs,
            classifier_type="LLMClassifier",
        )

    mock_build.assert_awaited_once()
    kwargs = mock_create.call_args.kwargs["classifier_kwargs"]
    assert kwargs["system_prompt_template"] is prompt
