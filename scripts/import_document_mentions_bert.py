"""
One-off import of the document mentions BERT (Q2994) as a BertBasedClassifier.

The model was fine-tuned outside this repo in policy-mentions-classifier, so `uv run train` can't register it: that
would call `fit()` and change the weights. This script loads the existing weights into
a standard `BertBasedClassifier`, then saves and registers it in the same way as
training does. It can be deleted once Q2994 has been retrained with `uv run train`.

This does NOT promote the classifier. See "Promote, demote and update specs" in
RUNBOOK.md for that.

    # build and save locally only
    uv run python scripts/import_document_mentions_bert.py --no-track-and-upload

    # upload to the production S3 bucket and register in W&B
    uv run python scripts/import_document_mentions_bert.py
"""

import asyncio
import hashlib
import os
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import Annotated

import typer
import wandb
from transformers import AutoModelForSequenceClassification, pipeline

from knowledge_graph.classifier import ModelPath, get_local_classifier_path
from knowledge_graph.classifier.bert_based import BertBasedClassifier
from knowledge_graph.cloud import AwsEnv, Namespace, get_s3_client
from knowledge_graph.concept import Concept
from knowledge_graph.config import WANDB_ENTITY, aws_region
from knowledge_graph.identifiers import WikibaseID
from knowledge_graph.operations.evaluate import evaluate_classifier
from knowledge_graph.operations.get_concept import get_concept_async
from knowledge_graph.operations.train import (
    StorageLink,
    StorageUpload,
    create_and_link_model_artifact,
    get_next_version,
    move_model_to_cpu,
    upload_model_artifact,
    validate_params,
)
from knowledge_graph.utils import get_logger
from knowledge_graph.version import Version
from knowledge_graph.wandb_helpers import log_labelled_passages_artifact_to_wandb_run

logger = get_logger(__name__)

JOB_TYPE = "import_model"
WIKIBASE_ID = WikibaseID("Q2994")

AWS_ENV = AwsEnv.production
WEIGHTS_BUCKET = "policy-mentions-classifier"
WEIGHTS_PREFIX = "models/"
WEIGHTS_FILENAME = "model.safetensors"

# The model was fine-tuned on passages truncated to 512 tokens
MAX_LENGTH = 512
DEFAULT_THRESHOLD = 0.75

app = typer.Typer()


def download_weights(s3_client, target_dir: Path) -> None:
    """Download the fine-tuned model files from S3."""
    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=WEIGHTS_BUCKET, Prefix=WEIGHTS_PREFIX):
        for obj in page.get("Contents", []):
            if obj["Size"] == 0:  # skip the "directory" placeholder key
                continue
            logger.info(f"Downloading s3://{WEIGHTS_BUCKET}/{obj['Key']}")
            s3_client.download_file(
                WEIGHTS_BUCKET, obj["Key"], str(target_dir / Path(obj["Key"]).name)
            )

    if not (target_dir / WEIGHTS_FILENAME).exists():
        raise FileNotFoundError(
            f"No {WEIGHTS_FILENAME} found in s3://{WEIGHTS_BUCKET}/{WEIGHTS_PREFIX}"
        )


def get_weights_checksum(weights_dir: Path) -> str:
    """Return the SHA-256 of the model weights."""
    with open(weights_dir / WEIGHTS_FILENAME, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build_classifier(
    concept: Concept, weights_dir: Path, weights_checksum: str, threshold: float
) -> BertBasedClassifier:
    """Create a fitted BertBasedClassifier from the fine-tuned weights."""
    classifier = BertBasedClassifier(concept=concept, max_length=MAX_LENGTH)

    # Same kwargs as BertBasedClassifier.download_model_and_tokenizer
    classifier.model = AutoModelForSequenceClassification.from_pretrained(
        weights_dir, reference_compile=False
    )
    if classifier.model.config.num_labels != 2:
        raise ValueError(
            f"Expected a binary model, got {classifier.model.config.num_labels} labels"
        )
    classifier.move_model_to_device()

    # Rebuild the pipeline, as it still holds the untrained model
    classifier.pipeline = pipeline(
        "text-classification",
        model=classifier.model,
        tokenizer=classifier.tokenizer,
        device=classifier.device,
    )

    classifier.set_prediction_threshold(threshold)
    classifier.is_fitted = True
    # fit() sets this to a random value. Using the checksum means that importing the
    # same weights again gives the same classifier ID.
    classifier._random_id_component = weights_checksum  # noqa: SLF001

    return classifier


async def run_import(threshold: float, track_and_upload: bool) -> BertBasedClassifier:
    """Build the classifier, save it, and optionally upload and evaluate it."""
    validate_params(track_and_upload=True, aws_env=AWS_ENV)
    if os.environ.get("USE_AWS_PROFILES", "true").lower() == "true":
        os.environ["AWS_PROFILE"] = AWS_ENV.value
    s3_client = get_s3_client(AWS_ENV, aws_region)

    concept = await get_concept_async(
        wikibase_id=WIKIBASE_ID,
        include_labels_from_subconcepts=True,
        include_recursive_has_subconcept=True,
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        weights_dir = Path(temp_dir)
        download_weights(s3_client, weights_dir)
        weights_checksum = get_weights_checksum(weights_dir)
        classifier = build_classifier(concept, weights_dir, weights_checksum, threshold)
    logger.info(f"Built {classifier} with ID {classifier.id}")

    namespace = Namespace(project=WIKIBASE_ID, entity=WANDB_ENTITY)
    target_path = ModelPath(wikibase_id=WIKIBASE_ID, classifier_id=classifier.id)

    with (
        wandb.init(
            entity=namespace.entity,
            project=namespace.project,
            job_type=JOB_TYPE,
            config={
                "classifier_type": classifier.name,
                "concept_id": concept.id,
                "prediction_threshold": threshold,
                "max_length": MAX_LENGTH,
                "weights_s3_uri": f"s3://{WEIGHTS_BUCKET}/{WEIGHTS_PREFIX}",
                "weights_sha256": weights_checksum,
            },
        )
        if track_and_upload
        else nullcontext()
    ) as run:
        next_version = (
            get_next_version(namespace, target_path, classifier)
            if track_and_upload
            else "v0"
        )
        # Set this _before_ the model is saved to disk
        classifier.version = Version(next_version)

        classifier_path = get_local_classifier_path(target_path, next_version)
        classifier_path.parent.mkdir(parents=True, exist_ok=True)
        move_model_to_cpu(classifier)
        classifier.save(classifier_path)
        logger.info(f"Saved {classifier} to {classifier_path}")

        if run:
            bucket, key = upload_model_artifact(
                classifier,
                classifier_path,
                StorageUpload(
                    target_path=str(target_path),
                    next_version=next_version,
                    aws_env=AWS_ENV,
                ),
                s3_client=s3_client,
            )
            create_and_link_model_artifact(
                run,
                classifier,
                StorageLink(bucket=bucket, key=key, aws_env=AWS_ENV),
            )

        if concept.labelled_passages:
            classifier.move_model_to_device()
            _, model_labelled_passages, _ = evaluate_classifier(
                classifier=classifier,
                labelled_passages=concept.labelled_passages,
                wandb_run=run,
                batch_size=50,
            )
            if run:
                log_labelled_passages_artifact_to_wandb_run(
                    labelled_passages=model_labelled_passages,
                    run=run,
                    concept=concept,
                    classifier=classifier,
                )
        else:
            logger.warning(
                f"No labelled passages found for {WIKIBASE_ID}, skipping evaluation"
            )

    return classifier


@app.command()
def main(
    threshold: Annotated[
        float,
        typer.Option(
            min=0, max=1, help="Probability at or above which a passage is positive."
        ),
    ] = DEFAULT_THRESHOLD,
    track_and_upload: Annotated[
        bool,
        typer.Option(
            help="Whether to upload the classifier to S3 and register it in W&B.",
        ),
    ] = True,
) -> None:
    """Import the document mentions BERT as a BertBasedClassifier for Q2994."""
    asyncio.run(run_import(threshold=threshold, track_and_upload=track_and_upload))


if __name__ == "__main__":
    app()
