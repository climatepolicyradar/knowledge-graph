import asyncio
import json
import os
import random
from collections.abc import Generator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple, Optional, TypeAlias, cast, overload

import wandb
from aiobotocore.config import AioConfig
from botocore.exceptions import ClientError
from mypy_boto3_s3.type_defs import (
    PutObjectOutputTypeDef,
)
from prefect import flow
from prefect.artifacts import acreate_table_artifact
from prefect.client.schemas import FlowRun
from prefect.concurrency.asyncio import concurrency
from prefect.context import FlowRunContext, TaskRunContext, get_run_context
from prefect.exceptions import MissingContextError
from prefect.utilities.names import generate_slug
from pydantic import (
    BaseModel,
    ConfigDict,
    PositiveInt,
    SecretStr,
)
from tenacity import retry, retry_if_exception_type, stop_after_attempt
from types_aiobotocore_s3.client import S3Client
from wandb.errors import AuthenticationError
from wandb.sdk.wandb_run import Run

from flows.classifier_specs.spec_interface import (
    ClassifierSpec,
    disallow_latest_alias,
    load_classifier_specs,
    should_skip_doc,
)
from flows.config import Config, validate_s3_prefix
from flows.models import BaseParserOutputV2, BlockType
from flows.utils import (
    DocumentImportId,
    DocumentStem,
    Fault,
    JsonDict,
    ParameterisedFlow,
    Profiler,
    RunOutputIdentifier,
    S3Uri,
    SlackNotify,
    build_inference_result_s3_uri,
    build_run_output_identifier,
    filter_non_english_language_file_stems,
    map_as_sub_flow,
    return_with,
    sanitise_artifact_key_component,
    wait_for_semaphore,
)
from knowledge_graph.classifier import Classifier
from knowledge_graph.cloud import get_async_session, get_aws_ssm_param
from knowledge_graph.energy import EnergyReport, track_compute_energy_usage
from knowledge_graph.labelled_passage import LabelledPassage
from knowledge_graph.span import Span
from knowledge_graph.utils import (
    get_logger,
    iterate_batch,
    serialise_pydantic_list_as_jsonl,
)

# The "parent" AKA the higher level flows that do multiple things
PARENT_TIMEOUT_S: int = int(timedelta(hours=12).total_seconds())
# A singular task doing one thing
TASK_TIMEOUT_S: int = int(timedelta(minutes=60).total_seconds())
# Retries for transient sub-flow infrastructure startup failures
INFERENCE_BATCH_RETRIES: Final[int] = 2
INFERENCE_BATCH_RETRY_DELAY_S: Final[int] = int(timedelta(minutes=2).total_seconds())

# NOTE: Comparable list being maintained at https://github.com/climatepolicyradar/navigator-search-indexer/blob/91e341b8a20affc38cd5ce90c7d5651f21a1fd7a/src/config.py#L13.
BLOCKED_BLOCK_TYPES: Final[set[BlockType]] = {
    BlockType.PAGE_NUMBER,
    BlockType.TABLE,
    BlockType.FIGURE,
}

CLASSIFIER_CPU_CONCURRENCY_LIMIT: Final[PositiveInt] = 40
CLASSIFIER_GPU_CONCURRENCY_LIMIT: Final[PositiveInt] = 20
EXISTING_RESULTS_CONCURRENCY_LIMIT: Final[PositiveInt] = 20
INFERENCE_BATCH_SIZE_DEFAULT: Final[PositiveInt] = 200
CLASSIFIER_PREDICT_BATCH_SIZE: Final[PositiveInt] = 32
AWS_ENV: str = os.environ["AWS_ENV"]
S3_BLOCK_RESULTS_CACHE: str = f"s3-bucket/cpr-{AWS_ENV}-prefect-results-cache"

METADATA_FILE_NAME = "metadata.json"
# Per-batch-attempt energy records in the cache bucket, summed by the parent flow
INFERENCE_ENERGY_PREFIX: Final[str] = "inference_energy/"

DocumentRunIdentifier: TypeAlias = tuple[str, str, str]
FilterResult = NamedTuple(
    "FilterResult",
    [("removed", Sequence[DocumentStem]), ("accepted", Sequence[DocumentStem])],
)
ParserOutput: TypeAlias = BaseParserOutputV2


class BatchInferenceResult(BaseModel):
    """Result from running inference on a batch of documents."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    batch_document_stems: list[DocumentStem]
    """All document stems assigned to this batch, regardless of outcome."""

    successful_document_stems: list[DocumentStem]
    """Document stems that were processed successfully."""

    skipped_document_stems: list[DocumentStem] = []
    """Document stems that were skipped (e.g. non-English, no valid text)."""

    failed_document_stems: list[DocumentStem] = []
    """Document stems that failed during load, inference, or storage."""

    classifier_spec: ClassifierSpec
    """The classifier specification used to process this batch of documents."""

    failed: bool
    """Whether every runnable document in the batch failed."""


class S3Download(BaseModel):
    """Content & Relevant Metadata for a file downloaded from S3."""

    content: str
    etag: str
    last_modified: datetime


def did_inference_fail(
    batch_inference_results: list[BatchInferenceResult],
    requested_document_stems: set[DocumentStem],
    successful_document_stems: set[DocumentStem],
    noop_document_stems: set[DocumentStem] | None = None,
) -> bool:
    """
    Whether the Inference run failed.

    True equates to a failed run.
    """
    accounted_for = len(successful_document_stems) + len(noop_document_stems or set())

    # Check if no batch results, but if all documents were
    # skipped/cached/nooped, that's okay.
    if not batch_inference_results:
        return not (
            len(requested_document_stems) > 0
            and len(requested_document_stems) == accounted_for
        )

    # Check if any batch failed
    if any(result.failed for result in batch_inference_results):
        return True

    # Check if document counts don't match
    if len(requested_document_stems) != accounted_for:
        return True

    return False


def gather_document_stems(
    parameterised_batches: list[ParameterisedFlow],
    requested_document_stems: set[DocumentStem],
    batch_inference_results: list[BatchInferenceResult],
) -> tuple[set[DocumentStem], set[DocumentStem], set[DocumentStem]]:
    """
    Looks across all batches to get successful, failed, and noop documents.

    Reads outcomes directly from each BatchInferenceResult. Tracks results
    per-classifier so that a stem succeeding for one classifier doesn't
    mask a missing result for another. Also catches stems from batches
    that crashed entirely and returned no result.
    """
    failed_document_stems: set[DocumentStem] = set()
    skipped_document_stems: set[DocumentStem] = set()

    # Index accounted-for stems per classifier from returned results.
    accounted_by_classifier: dict[ClassifierSpec, set[DocumentStem]] = {}
    for result in batch_inference_results:
        accounted = accounted_by_classifier.setdefault(result.classifier_spec, set())
        accounted.update(result.successful_document_stems)
        accounted.update(result.skipped_document_stems)
        accounted.update(result.failed_document_stems)
        failed_document_stems.update(result.failed_document_stems)
        skipped_document_stems.update(result.skipped_document_stems)

    # Any stem in a parameterised batch but not accounted for under that
    # batch's classifier came from a batch that crashed without returning
    # a BatchInferenceResult.
    for parameterised_batch in parameterised_batches:
        classifier_spec_json = parameterised_batch.params.get("classifier_spec_json")
        if classifier_spec_json is None:
            raise KeyError(
                f"'classifier_spec_json' not found in parameterised batch: {parameterised_batch.params}"
            )
        batch_document_stems = parameterised_batch.params.get("batch")
        if batch_document_stems is None:
            raise KeyError(
                f"'batch' not found in parameterised batch: {parameterised_batch.params}"
            )
        classifier_spec = ClassifierSpec(**classifier_spec_json)
        accounted = accounted_by_classifier.get(classifier_spec, set())
        failed_document_stems.update(set(batch_document_stems) - accounted)

    successful_documents = (
        requested_document_stems - failed_document_stems - skipped_document_stems
    )
    return successful_documents, failed_document_stems, skipped_document_stems


async def get_bucket_paginator(config: Config, prefix: str, s3_client: S3Client):
    """Returns an S3 paginator for the pipeline cache bucket"""
    paginator = s3_client.get_paginator("list_objects_v2")
    return paginator.paginate(
        Bucket=config.cache_bucket,  # pyright: ignore[reportArgumentType]
        Prefix=prefix,
    )


async def get_file_stems_for_document_ids(
    document_ids: list[DocumentImportId],
    s3_prefix_document_stems: list[DocumentStem],
    target_languages: Sequence[str] = ("en",),
) -> list[DocumentStem]:
    """Collect all the Document Stems for the Document Import Ids"""

    s3_prefix_document_stems_set = set(s3_prefix_document_stems)
    document_stems: list[DocumentStem] = []

    for document_id in document_ids:
        found_translated = False

        for target_language in target_languages:
            document_stem_translated = DocumentStem(
                f"{document_id}_translated_{target_language}"
            )

            if document_stem_translated in s3_prefix_document_stems_set:
                document_stems.append(document_stem_translated)
                found_translated = True

        if not found_translated:
            document_stems.append(DocumentStem(document_id))

    return document_stems


async def list_bucket_file_stems(config: Config) -> dict[DocumentStem, datetime]:
    """
    Scan configured bucket and return all file stems with their last modified dates.

    Where a stem refers to a file name without the extension. Often, this is the same as
    the document id, but not always as we have translated documents.
    """
    session = get_async_session(
        region_name=config.bucket_region,
        aws_env=config.aws_env,
    )
    async with session.client("s3") as s3_client:
        page_iterator = await get_bucket_paginator(
            config, config.inference_document_source_prefix, s3_client
        )
        file_stems: dict[DocumentStem, datetime] = {}

        async for p in page_iterator:
            if "Contents" in p:
                for o in p["Contents"]:
                    file_stem = DocumentStem(Path(o["Key"]).stem)  # pyright: ignore[reportTypedDictNotRequiredAccess]
                    file_stems[file_stem] = o["LastModified"]  # pyright: ignore[reportTypedDictNotRequiredAccess]
    return file_stems


async def filter_existing_inference_results(
    config: Config,
    classifier_spec: ClassifierSpec,
    filter_result: FilterResult,
    text_extraction_dates: dict[DocumentStem, datetime],
    s3_client: S3Client,
) -> tuple[
    list[DocumentStem],
    set[DocumentStem],
    int,
]:
    logger = get_logger()

    existing_results = await get_existing_inference_results(
        config=config,
        classifier_spec=classifier_spec,
        s3_client=s3_client,
    )

    # Filter out documents that already have results and were produced from the latest
    # version of text for a document.
    documents_to_process: list[DocumentStem] = []
    for stem in filter_result.accepted:
        if stem not in existing_results:
            documents_to_process.append(stem)
            continue

        inference_date: datetime = existing_results[stem]
        text_extraction_date: datetime | None = text_extraction_dates.get(stem)

        if not text_extraction_date:
            key = os.path.join(config.inference_document_source_prefix, f"{stem}.json")
            logger.warning(
                f"No latestModified date for: s3://{config.cache_bucket_str}/{key}"
            )

        if not text_extraction_date or inference_date < text_extraction_date:
            documents_to_process.append(stem)

    # Track which documents were skipped
    skipped_stems = set(filter_result.accepted) - set(documents_to_process)
    logger.info(
        f"found {len(existing_results)} existing results for {classifier_spec}, "
        f"skipping {len(skipped_stems)} of {len(filter_result.accepted)} documents"
    )

    return (documents_to_process, skipped_stems, len(existing_results))


async def get_existing_inference_results(
    config: Config,
    classifier_spec: ClassifierSpec,
    s3_client: S3Client,
) -> dict[DocumentStem, datetime]:
    """Get document stems that have inference results for a classifier."""
    logger = get_logger()

    # Build the S3 prefix for this classifier spec's results
    prefix = os.path.join(
        config.inference_document_target_prefix,
        classifier_spec.wikibase_id,
        classifier_spec.classifier_id,
    )

    logger.debug(
        f"checking for existing results at s3://{config.cache_bucket}/{prefix}"
    )

    # Use paginator for efficient bulk listing
    paginator = s3_client.get_paginator("list_objects_v2")
    page_iterator = paginator.paginate(
        Bucket=config.cache_bucket,  # pyright: ignore[reportArgumentType]
        Prefix=prefix,
    )

    existing_inference_results_stems: dict[DocumentStem, datetime] = dict()
    async for page in page_iterator:
        if "Contents" in page:
            for obj in page["Contents"]:  # pyright: ignore[reportUnknownVariableType]
                key: str = obj["Key"]  # pyright: ignore[reportUnknownVariableType,reportTypedDictNotRequiredAccess]
                last_modified: datetime = obj["LastModified"]  # pyright: ignore[reportUnknownVariableType,reportTypedDictNotRequiredAccess]

                filename = Path(key).stem
                existing_inference_results_stems[DocumentStem(filename)] = last_modified

    logger.debug(
        f"found {len(existing_inference_results_stems)} existing results for {classifier_spec}"
    )

    return existing_inference_results_stems


async def get_document_ids_from_file(
    s3_uri: S3Uri, config: Config
) -> list[DocumentImportId]:
    """Retrieve DocumentImportId's for from an s3 file."""
    session = get_async_session(
        region_name=config.bucket_region,
        aws_env=config.aws_env,
    )
    async with session.client("s3") as s3_client:
        try:
            s3_file = await download_s3_file(config, s3_uri.key, s3_client)
            data = s3_file.content
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code")
            if error_code == "NoSuchKey":
                raise FileNotFoundError(f"File not found: {s3_uri}")
            if extra_context := parse_client_error_details(e):
                e.add_note(f"{extra_context}, key: {s3_uri.key}")
            raise

    if not data:
        raise ValueError(f"No document IDs found in file: {s3_uri}")

    document_ids: list[DocumentImportId] = [
        DocumentImportId(doc_id) for doc_id in json.loads(data)
    ]

    if not document_ids:
        raise ValueError(f"No document IDs found in file: {s3_uri}")

    return document_ids


async def determine_file_stems(
    config: Config,
    requested_document_ids: Optional[Sequence[DocumentImportId]],
    current_bucket_file_stems: list[DocumentStem],
    document_ids_s3_uri: S3Uri | None = None,
) -> list[DocumentStem]:
    """
    Function for identifying the file stems to process.

    File stems refer to the file name without the extension. Often, this is the same as
    the document id, but not always as we have translated documents.

    Compares the requested_document_ids to what actually exists in the bucket.
    If a document id has been requested but does not exist this will
    raise a `ValueError`. If no document ids were requested, this will
    instead return the `current_bucket_file_stems`.

    For requested document ids we identify whether there are any translated files that
    should also be processed by identifying their file stems as well.
    """

    if requested_document_ids and document_ids_s3_uri:
        raise ValueError(
            "`document_ids` and `document_ids_s3_path` are mutually exclusive. "
            "Please provide either document_ids or document_ids_s3_path, but not both."
        )

    if document_ids_s3_uri is not None:
        document_ids = await get_document_ids_from_file(
            s3_uri=document_ids_s3_uri,
            config=config,
        )
        document_stems = await get_file_stems_for_document_ids(
            document_ids=document_ids,
            s3_prefix_document_stems=current_bucket_file_stems,
        )
    elif requested_document_ids is None:
        document_stems = filter_non_english_language_file_stems(
            file_stems=current_bucket_file_stems
        )
    elif requested_document_ids:
        document_stems = await get_file_stems_for_document_ids(
            document_ids=list(requested_document_ids),
            s3_prefix_document_stems=current_bucket_file_stems,
        )
    else:
        raise ValueError("No document IDs provided or found!")

    missing_from_bucket = list(set(document_stems) - set(current_bucket_file_stems))
    if len(missing_from_bucket) > 0:
        raise ValueError(
            f"Requested document_ids not found in bucket: {missing_from_bucket}"
        )

    return document_stems


@retry(
    stop=stop_after_attempt(2),
    retry=retry_if_exception_type(AuthenticationError),
    reraise=True,
)
async def load_classifier_from_model_registry(
    run: Run, config: Config, classifier_spec: ClassifierSpec
) -> Classifier:
    """
    Load a classifier into memory from the model registry.

    Only works with models which have been promoted. For models that have not, use
    the function in knowledge_graph/classifier/classifier.py.
    """
    async with concurrency("load_classifier", occupy=5):
        artifact_id = f"{config.wandb_model_registry}/{classifier_spec.wikibase_id}:{classifier_spec.wandb_registry_version}"
        downloaded_model_path = run.use_model(artifact_id)
        classifier = Classifier.load(downloaded_model_path)
    return classifier


def parse_client_error_details(e: ClientError) -> Optional[str]:
    """
    Return extra context for AWS `ClientError`s.

    Intended to be extendable for specific Errors, and to get extra details not
    normally covered by just raising the error.
    """
    error = e.response.get("Error", {})
    code = error.get("Code")
    if code == "RequestTimeTooSkewed":
        request_time = error.get("RequestTime")
        server_time = error.get("ServerTime")
        if request_time and server_time:
            skew = datetime.fromisoformat(server_time) - datetime.fromisoformat(
                request_time
            )
            return f"Request-Server time discrepancy: {' & '.join(e.args)} - {skew.seconds=}"


async def download_s3_file(config: Config, key: str, s3_client: S3Client) -> S3Download:
    """Retrieve an S3 file from the pipeline cache"""
    try:
        response = await s3_client.get_object(
            Bucket=config.cache_bucket,  # pyright: ignore[reportArgumentType]
            Key=key,
        )
    except ClientError as e:
        if extra_context := parse_client_error_details(e):
            e.add_note(f"{extra_context}, key: {key}")
        raise

    body = await response["Body"].read()
    return S3Download(
        content=body.decode("utf-8"),
        etag=response["ETag"].strip('"'),
        last_modified=response["LastModified"],
    )


def generate_document_source_key(config: Config, document_stem: DocumentStem) -> S3Uri:
    return S3Uri(
        bucket=config.cache_bucket,  # pyright: ignore[reportArgumentType]
        key=os.path.join(
            config.inference_document_source_prefix,
            f"{document_stem}.json",
        ),
    )


def document_passages(
    document: BaseParserOutputV2,
) -> Generator[tuple[str, str, int], None, None]:
    """Yield non-blocked text blocks as `(text, id, idx)` tuples."""
    text_blocks = document.get_text_blocks()

    for text_block in text_blocks:
        if text_block.type not in BLOCKED_BLOCK_TYPES:  # pyright: ignore[reportAttributeAccessIssue]
            yield text_block.to_string(), text_block.id, text_block.idx  # pyright: ignore[reportAttributeAccessIssue]


class SingleDocumentInferenceResult(BaseModel):
    """Labelled passages from inference on a single document."""

    document: Optional[ParserOutput]
    labelled_passages: Sequence[LabelledPassage]
    document_stem: DocumentStem
    document_etag: Optional[str]
    document_last_modified: Optional[datetime]
    classifier_spec: ClassifierSpec
    noop: bool = False  # Flag nothing was done / needs doing
    n_passages: int = 0


def generate_s3_uri_output(
    config: Config,
    inference: SingleDocumentInferenceResult,
) -> S3Uri:
    return S3Uri(
        bucket=config.cache_bucket,  # pyright: ignore[reportArgumentType]
        key=os.path.join(
            config.inference_document_target_prefix,
            inference.classifier_spec.wikibase_id,
            inference.classifier_spec.classifier_id,
            f"{inference.document_stem}.json",
        ),
    )


async def labels_to_s3(
    config: Config,
    inference: SingleDocumentInferenceResult,
    s3_client: S3Client,
) -> SingleDocumentInferenceResult:
    logger = get_logger()
    s3_uri = generate_s3_uri_output(config, inference)

    logger.info(f"Storing labels for document {inference.document_stem} at {s3_uri}")

    jsonl = serialise_pydantic_list_as_jsonl(inference.labelled_passages)
    body = BytesIO(jsonl.encode("utf-8"))

    response = await s3_client.put_object(
        Bucket=s3_uri.bucket,
        Key=s3_uri.key,
        Body=body,
        ContentType="application/json",
    )

    if response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 200:
        return inference
    else:
        raise ValueError(
            f"Error storing {inference.document_stem} for "
            f"{inference.classifier_spec.wikibase_id}:{inference.classifier_spec.classifier_id}: {response}"
        )


def _validate_spans(spans: list[Span]) -> None:
    """
    Validate that spans have required timestamps and labellers.

    :param list[Span] spans: The spans to validate.
    :raises ValueError: If any span has missing timestamps, missing labellers,
        or mismatched timestamp/labeller lengths.
    """
    if spans_missing_timestamps := [span for span in spans if not span.timestamps]:
        span_ids = ",".join(str(span.id) for span in spans_missing_timestamps)
        raise ValueError(
            f"Found {len(spans_missing_timestamps)} span(s) with missing timestamps. "
            f"Span IDs: {span_ids}"
        )

    if spans_missing_labellers := [span for span in spans if not span.labellers]:
        span_ids = ",".join(str(span.id) for span in spans_missing_labellers)
        raise ValueError(
            f"Found {len(spans_missing_labellers)} span(s) with missing labellers. "
            f"Span IDs: {span_ids}"
        )

    if spans_mismatched_lengths := [
        span for span in spans if len(span.timestamps) != len(span.labellers)
    ]:
        mismatched_info = ",".join(
            f"{span.id} (timestamps: {len(span.timestamps)}, labellers: {len(span.labellers)})"
            for span in spans_mismatched_lengths
        )
        raise ValueError(
            f"Found {len(spans_mismatched_lengths)} span(s) with mismatched timestamp/labeller lengths. "
            f"Details: {mismatched_info}"
        )


def _get_labelled_passage_from_prediction(
    classifier: Classifier,
    spans: list[Span],
    block_id: str,
    block_idx: Optional[int],
    text: str,
    classifier_spec: ClassifierSpec,
    document_etag: str,
    document_last_modified: datetime,
) -> LabelledPassage:
    """Creates the LabelledPassage from the list of spans output by the classifier"""
    # If there were no inference results, don't include the concept
    if not spans:
        metadata = {}
    else:
        # Remove the labelled passages from the concept to reduce the
        # size of the metadata.
        concept_no_labelled_passages = classifier.concept.model_copy(
            update={"labelled_passages": []}
        )

        concept = concept_no_labelled_passages.model_dump()

        metadata = {
            "idx": block_idx,
            "concept": concept,
            "classifier_spec": classifier_spec.model_dump(),
            "etag": document_etag,
            "document_last_updated": document_last_modified.isoformat(),
        }

    return LabelledPassage(
        id=block_id,
        text=text,
        spans=spans,
        metadata=metadata,
    )


def is_noop_document(document: ParserOutput) -> bool:
    """
    Determine whether a document can run through inference.

    This is a check on the text to ensure it is valid. If text is not valid then
    True will be returned to indicate that no operation should occur on the document.
    """
    if not document.languages and document.pdf_data is None:  # No valid text
        return True

    if document.languages != ["en"]:  # Non valid language
        return True

    return False


async def load_document(
    config: Config,
    document_result: SingleDocumentInferenceResult,
    s3_client: S3Client,
) -> SingleDocumentInferenceResult:
    """Download and opens a parser output based on a document ID."""
    file_key = generate_document_source_key(
        config=config,
        document_stem=document_result.document_stem,
    ).key
    s3_file = await download_s3_file(config=config, key=file_key, s3_client=s3_client)

    document = BaseParserOutputV2.model_validate_json(s3_file.content)

    if is_noop_document(document):
        document_result.noop = True

    document_result.document = document
    document_result.document_etag = s3_file.etag
    document_result.document_last_modified = s3_file.last_modified
    return document_result


async def run_classifier_inference_on_document(
    result: SingleDocumentInferenceResult,
    classifier: Classifier,
) -> SingleDocumentInferenceResult:
    """Run the classifier inference flow on a document."""
    logger = get_logger()
    assert result.document  # For typing, we already check this properly earlier
    assert result.document_last_modified  # For typing
    assert result.document_etag  # For typing

    document = cast(BaseParserOutputV2, result.document)
    passages = list(document_passages(document))

    result.n_passages = len(passages)
    all_text = [text for text, _, _ in passages]
    all_spans: list[list[Span]] = classifier.predict(
        all_text, batch_size=CLASSIFIER_PREDICT_BATCH_SIZE
    )
    if random.random() < 0.1:
        logger.info(f"Completed inference on {result.document_stem}")
    result.labelled_passages = []

    for spans, (text, block_id, block_idx) in zip(all_spans, passages):
        if spans:
            _validate_spans(spans)
            labelled_passage = _get_labelled_passage_from_prediction(
                classifier,
                spans,
                block_id,
                block_idx,
                text,
                result.classifier_spec,
                result.document_etag,
                result.document_last_modified,
            )
            result.labelled_passages.append(labelled_passage)

    # Unload the document now that we're done with it
    result.document = None
    return result


async def create_inference_on_batch_summary_artifact(
    classifier_spec: ClassifierSpec,
    successes: Sequence[SingleDocumentInferenceResult],
    failures: Sequence[tuple[DocumentStem, Exception]],
    unknown_failures: Sequence[BaseException],
    flow_run_name: str | None,
    config: Config,
    energy: EnergyReport | None = None,
):
    """Create an artifact with a summary about a batch inference run."""

    total_documents = len(successes) + len(failures) + len(unknown_failures)
    successful_documents = len(successes)
    failed_documents = len(failures)
    unknown_failures_count = len(unknown_failures)

    overview_description = f"""# Batch Inference Summary

## Overview
- **Flow Run**: {flow_run_name or "Unknown"}
- **Classifier**: {classifier_spec}
- **Total documents processed**: {total_documents}
- **Successful documents**: {successful_documents}
- **Failed documents**: {failed_documents}
- **Unknown failures**: {unknown_failures_count}
"""
    if energy is not None:
        overview_description += f"""
## Energy (classifier step)
- **Total**: {energy.total_kwh:.6f} kWh, {energy.total_kgco2e:.6f} kgCO2e, {energy.total_water_l:.6f} L water
- **Local compute**: {energy.local_kwh:.6f} kWh over {energy.duration_s:.1f}s
- **LLM**: {energy.llm_kwh:.6f} kWh from {energy.llm_requests} requests
"""
        if energy.llm_requests_not_estimated:
            overview_description += f"- **LLM requests not estimated**: {energy.llm_requests_not_estimated}\n"

    document_details = (
        [
            {
                "Document stem": single_document_inference_result.document_stem,
                "Status": "✓",
                "Exception": "N/A",
            }
            for single_document_inference_result in successes
        ]
        + [
            {
                "Document stem": document_stem,
                "Status": "✗",
                "Exception": str(exc),
            }
            for document_stem, exc in failures
        ]
        + [
            {
                "Document stem": "Unknown",
                "Status": "✗",
                "Exception": str(exc),
            }
            for exc in unknown_failures
        ]
    )

    if not flow_run_name:
        flow_run_name = f"unknown-{generate_slug(2)}"

    sanitised_flow_run_name = sanitise_artifact_key_component(flow_run_name)

    await acreate_table_artifact(
        key=f"batch-inference-{config.aws_env.value}-{sanitised_flow_run_name}",
        table=document_details,
        description=overview_description,
    )


def process_single_document_inference(
    results: list[
        tuple[DocumentStem, Exception | SingleDocumentInferenceResult] | BaseException
    ],
) -> tuple[
    list[SingleDocumentInferenceResult],
    list[tuple[DocumentStem, Exception]],
    list[BaseException],
]:
    """Turn raw single document results into successes & failures"""
    logger = get_logger()
    successes: list[SingleDocumentInferenceResult] = []
    failures: list[tuple[DocumentStem, Exception]] = []
    # We really don't expect these, since there's a try/catch handler
    # in `return_with_id`. It is technically possible though, for
    # there to be what I'm calling here an _unknown_ failure.
    unknown_failures: list[BaseException] = []
    for result in results:
        if isinstance(result, BaseException):
            unknown_failures.append(result)
        else:
            document_stem, value = result
            if isinstance(value, Exception):
                logger.error(f"Failed to process document {document_stem}: {value}")
                failures.append((document_stem, value))
            else:
                successes.append(value)
    return successes, failures, unknown_failures


def is_total_batch_failure(
    success_count: int,
    runnable_count: int,
    failures_count: int,
) -> bool:
    """A check to see if no documents passed the batch."""
    return success_count == 0 and (runnable_count > 0 or failures_count > 0)


def _current_flow_run() -> FlowRun | None:
    """The Prefect flow run this code is running in, if any"""
    # https://docs.prefect.io/v3/concepts/runtime-context#access-the-run-context-directly
    try:
        run_context = get_run_context()
    except MissingContextError:
        return None
    if isinstance(run_context, FlowRunContext) and run_context.flow_run is not None:
        return run_context.flow_run
    return None


async def write_inference_energy_record(
    config: Config,
    inference_group: str | None,
    classifier_spec: ClassifierSpec,
    energy: EnergyReport,
    n_documents: int,
    n_passages: int,
) -> None:
    """
    Write one batch attempt's energy use to S3, for the parent flow to sum.

    :param inference_group: The parent inference run. If None (a batch run on its
        own), nothing is written.
    """
    if inference_group is None:
        return

    logger = get_logger()
    try:
        flow_run = _current_flow_run()
        flow_run_id = str(flow_run.id) if flow_run else f"local-{generate_slug(2)}"
        # Prefect's attempt number
        attempt = flow_run.run_count if flow_run else 1

        record = {
            "inference_group": inference_group,
            "classifier_spec": str(classifier_spec),
            "classifier_spec_json": classifier_spec.model_dump(mode="json"),
            "wikibase_id": str(classifier_spec.wikibase_id),
            "flow_run_id": flow_run_id,
            "attempt": attempt,
            "n_documents": n_documents,
            "n_passages": n_passages,
            "energy": energy.to_dict(),
        }
        key = f"{INFERENCE_ENERGY_PREFIX}{inference_group}/{flow_run_id}-{attempt}.json"

        session = get_async_session(
            region_name=config.bucket_region,
            aws_env=config.aws_env,
        )
        async with session.client("s3") as s3_client:
            await s3_client.put_object(
                Bucket=config.cache_bucket_str,
                Key=key,
                Body=json.dumps(record).encode("utf-8"),
                ContentType="application/json",
            )
        logger.info(f"Stored energy record at s3://{config.cache_bucket_str}/{key}")
    except Exception as e:
        logger.warning(f"Failed to store energy record for {classifier_spec}: {e}")


async def read_inference_energy_records(
    config: Config, inference_group: str
) -> list[dict]:
    """
    Read all energy records for a given inference group from S3. Unreadable records are logged and skipped

    :param inference_group: The parent inference run.
    :return: A list of energy records.
    """
    logger = get_logger()

    session = get_async_session(
        region_name=config.bucket_region,
        aws_env=config.aws_env,
    )
    async with session.client("s3") as s3_client:
        page_iterator = await get_bucket_paginator(
            config, f"{INFERENCE_ENERGY_PREFIX}{inference_group}/", s3_client
        )
        # Get all keys for the energy records in the inference group
        keys: list[str] = []
        async for page in page_iterator:
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])  # pyright: ignore[reportTypedDictNotRequiredAccess]
        logger.info(f"Found {len(keys)} energy records for {inference_group}")

        async def _read(key: str) -> dict:
            obj = await s3_client.get_object(Bucket=config.cache_bucket_str, Key=key)
            return json.loads(await obj["Body"].read())  # pyright: ignore[reportUnknownVariableType]

        semaphore = asyncio.Semaphore(config.s3_concurrency_limit)

        results = await asyncio.gather(
            *(
                wait_for_semaphore(semaphore, return_with(key, _read(key)))
                for key in keys
            ),
            return_exceptions=True,
        )

        # Process results, logging and omitting any failures
        records: list[dict] = []
        for result in results:
            if isinstance(result, BaseException):
                logger.warning(f"Failed to read energy record: {result}")
                continue
            key, record = result
            if isinstance(record, Exception):
                logger.warning(f"Failed to read energy record for {key}: {record}")
                continue
            records.append(record)

    logger.info(f"Read {len(records)}/{len(keys)} energy records")
    return records


@dataclass
class ClassifierEnergy:
    """
    Summed energy for one classifier across all batch attempts in an inference run.

    Counts documents per attempt so if a batch is retried they are counted twice.
    """

    report: EnergyReport = field(default_factory=EnergyReport)
    n_documents: int = 0
    n_passages: int = 0
    n_attempts: int = 0


def sum_energy_by_classifier(records: list[dict]) -> dict[str, ClassifierEnergy]:
    """
    Sum energy records by classifier spec string.

    Totals include all batch attempts.
    """

    logger = get_logger()
    classifier_energies: dict[str, ClassifierEnergy] = {}
    for record in records:
        spec = record.get("classifier_spec")
        if not spec:
            logger.warning(
                f"Energy record missing classifier_spec (flow run {record.get('flow_run_id')}), skipping"
            )
            continue
        classifier_energy = classifier_energies.setdefault(spec, ClassifierEnergy())
        classifier_energy.report = classifier_energy.report + EnergyReport.from_dict(
            record.get("energy", {})
        )
        classifier_energy.n_documents += record.get("n_documents", 0)
        classifier_energy.n_passages += record.get("n_passages", 0)
        classifier_energy.n_attempts += 1
    return classifier_energies


def log_classifier_energy_to_wandb(
    config: Config,
    inference_group: str,
    classifier_specs: Sequence[ClassifierSpec],
    classifier_energies: dict[str, ClassifierEnergy],
    batches_dispatched: dict[ClassifierSpec, int],
) -> None:
    """
    Log energy usage for each classifier in an inference run to wandb.

    :param classifier_energies: A dict mapping classifier spec strings to ClassifierEnergy objects.
    :param batches_dispatched: A dict mapping classifier specs to the number of batches dispatched for that classifier.
    """
    logger = get_logger()
    if config.wandb_api_key is None:
        logger.warning("WandB API key not set, skipping energy logging to WandB")
        return
    wandb.login(key=config.wandb_api_key.get_secret_value())  # pyright: ignore[reportAttributeAccessIssue]
    for spec in classifier_specs:
        n_batches = batches_dispatched.get(spec, 0)
        if n_batches == 0:
            # All documents were cached, so nothing ran
            logger.info(f"No batches dispatched for {spec}, skipping energy logging")
            continue
        classifier_energy = classifier_energies.get(str(spec), ClassifierEnergy())
        try:
            run = wandb.init(  # pyright: ignore[reportAttributeAccessIssue]
                entity=config.wandb_entity,
                project=spec.wikibase_id,
                job_type="concept_inference_energy",
                group=inference_group,
                config={
                    "classifier_spec": str(spec),
                    "inference_group": inference_group,
                },
            )
            classifier_energy.report.log(
                run, phase="inference", n_passages=classifier_energy.n_passages
            )
            run.summary.update(
                {
                    "n_documents": classifier_energy.n_documents,
                    "n_passages": classifier_energy.n_passages,
                    "n_batches_dispatched": n_batches,
                    "n_batch_attempts_reported": classifier_energy.n_attempts,
                }
            )
            run.finish()
        except Exception as e:
            logger.warning(f"Failed to log inference energy for {spec} to W&B: {e}")


async def roll_up_inference_energy(
    config: Config,
    inference_group: str,
    classifier_specs: Sequence[ClassifierSpec],
    batches_dispatched: dict[ClassifierSpec, int],
) -> EnergyReport | None:
    """
    Sum an inference run's energy records and log them to Prefect and WandB.

    Returns the total or None if the roll-up failed so inference can continue without it.
    """
    logger = get_logger()
    try:
        records = await read_inference_energy_records(config, inference_group)
        classifier_energies = sum_energy_by_classifier(records)
        energy_total = sum(
            (c.report for c in classifier_energies.values()), EnergyReport()
        )
        energy_total.log(None, phase="inference_total")
        log_classifier_energy_to_wandb(
            config,
            inference_group,
            classifier_specs,
            classifier_energies,
            batches_dispatched,
        )
        return energy_total
    except Exception as e:
        logger.warning(f"Failed to roll up inference energy: {e}")
        return None


async def _inference_batch_of_documents(
    batch: list[DocumentStem],
    config_json: JsonDict,
    classifier_spec_json: JsonDict,
    inference_group: str | None = None,
) -> BatchInferenceResult | Fault:
    """
    Run classifier inference on a batch of documents.

    This reflects the unit of work that should be run in one of many
    parallelised Docker containers.

    :param inference_group: Identifies the parent inference run, shared by all its
        batches. None when a batch is run on its own.
    """
    logger = get_logger()

    config_json["local_classifier_dir"] = Path(config_json["local_classifier_dir"])
    config = Config(**config_json)
    wandb_api_key = SecretStr(
        get_aws_ssm_param("WANDB_API_KEY", aws_env=config.aws_env)
    )
    classifier_spec = ClassifierSpec(**classifier_spec_json)

    # Load classifier
    wandb.login(key=wandb_api_key.get_secret_value())  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]
    run = wandb.init(  # pyright: ignore[reportAttributeAccessIssue]
        entity=config.wandb_entity,
        job_type="concept_inference",
        group=inference_group,
        config={
            "classifier_spec": str(classifier_spec),
            "n_documents": len(batch),
        },
    )
    logger.info(f"Loading classifier {classifier_spec}")
    classifier = await load_classifier_from_model_registry(run, config, classifier_spec)
    if not classifier.concept.wikibase_id:
        raise ValueError(
            "Invalid classifier requested, associated concept has no wikibase_id"
        )

    # Prepare empty single result objects
    documents_results: list[SingleDocumentInferenceResult] = []
    for document_stem in batch:
        documents_results.append(
            SingleDocumentInferenceResult(
                document=None,
                labelled_passages=[],
                document_etag=None,
                document_last_modified=None,
                document_stem=document_stem,
                classifier_spec=classifier_spec,
            )
        )

    # Load documents for the batch
    boto_config = AioConfig(
        max_pool_connections=(
            config.s3_concurrency_limit * 2  # add buffer on top of semaphore limit
        ),
        read_timeout=config.s3_read_timeout,
    )
    semaphore = asyncio.Semaphore(config.s3_concurrency_limit)
    session = get_async_session(
        region_name=config.bucket_region,
        aws_env=config.aws_env,
    )
    async with session.client("s3", config=boto_config) as s3_client:
        tasks = [
            wait_for_semaphore(
                semaphore,
                return_with(
                    document_result.document_stem,
                    load_document(config, document_result, s3_client),
                ),
            )
            for document_result in documents_results
        ]
        loads_results: list[
            tuple[DocumentStem, Exception | SingleDocumentInferenceResult]
            | BaseException
        ] = await asyncio.gather(*tasks, return_exceptions=True)

    (
        loads_successes,
        loads_failures,
        loads_unknown_failures,
    ) = process_single_document_inference(loads_results)

    # Validate all documents are loaded or handled, and separate noops
    runnable: list[SingleDocumentInferenceResult] = []
    noops: list[SingleDocumentInferenceResult] = []
    for load_result in loads_successes:
        if not load_result.document:
            raise ValueError(
                f"Document load failed with an unhandled exception {load_result.document_stem}"
            )
        if load_result.noop:
            noops.append(load_result)
        else:
            runnable.append(load_result)

    if noops:
        logger.info(f"Skipping inference for {len(noops)} noop document(s)")

    # Run Inference
    tasks = [
        wait_for_semaphore(
            semaphore,
            return_with(
                load_result.document_stem,
                run_classifier_inference_on_document(
                    result=load_result,
                    classifier=classifier,
                ),
            ),
        )
        for load_result in runnable
    ]
    with track_compute_energy_usage() as inference_energy:
        inferences_results: list[
            tuple[DocumentStem, Exception | SingleDocumentInferenceResult]
            | BaseException
        ] = await asyncio.gather(*tasks, return_exceptions=True)
    (
        inferences_successes,
        inferences_failures,
        inferences_unknown_failures,
    ) = process_single_document_inference(inferences_results)

    # Count every passage the classifier was run on for energy tracking purposes
    n_passages = sum(r.n_passages for r in runnable)
    try:
        inference_energy.log(run, phase="inference", n_passages=n_passages)
    except Exception as e:
        logger.warning(f"Failed to log inference energy to W&B: {e}")
    await write_inference_energy_record(
        config,
        inference_group,
        classifier_spec,
        inference_energy,
        len(batch),
        n_passages,
    )

    # Store labelled passages in s3
    session = get_async_session(
        region_name=config.bucket_region,
        aws_env=config.aws_env,
    )
    async with session.client("s3") as s3_client:
        tasks = [
            wait_for_semaphore(
                semaphore,
                return_with(
                    inference.document_stem,
                    labels_to_s3(config, inference, s3_client),
                ),
            )
            for inference in inferences_successes
        ]
        store_labels_results: list[
            tuple[DocumentStem, Exception | SingleDocumentInferenceResult]
            | BaseException
        ] = await asyncio.gather(*tasks, return_exceptions=True)

    (
        store_labels_successes,
        store_labels_failures,
        store_labels_unknown_failures,
    ) = process_single_document_inference(store_labels_results)

    #
    # Failures are possibly reduced at each step.
    all_successes = store_labels_successes
    # Combine the multiple places that have reports
    all_failures = loads_failures + inferences_failures + store_labels_failures
    all_unknown_failures = (
        loads_unknown_failures
        + inferences_unknown_failures
        + store_labels_unknown_failures
    )

    flow_run = _current_flow_run()
    flow_run_name = str(flow_run.name) if flow_run else None

    await create_inference_on_batch_summary_artifact(
        classifier_spec,
        all_successes,
        all_failures,
        all_unknown_failures,
        flow_run_name,
        config,
        energy=inference_energy,
    )
    # Let the artifact be uploaded
    run.finish()

    batch_inference_result = BatchInferenceResult(
        batch_document_stems=batch,
        successful_document_stems=[i.document_stem for i in store_labels_successes],
        skipped_document_stems=[n.document_stem for n in noops],
        failed_document_stems=[stem for stem, _ in all_failures],
        classifier_spec=classifier_spec,
        failed=is_total_batch_failure(
            success_count=len(store_labels_successes),
            runnable_count=len(runnable),
            failures_count=len(all_failures),
        ),
    )

    if batch_inference_result.failed:
        message = "Failed to run inference on all documents in the batch."
        raise Fault(
            msg=message,
            loggable_data={},
            data=batch_inference_result,
        )
    return batch_inference_result


# The default serialiser is cloudpickle, which can handle basic Pydantic types.
# Should the complexity of the returned objects become more complex
# then a custom serialiser should be considered.


@flow(
    result_storage=S3_BLOCK_RESULTS_CACHE,
    retries=INFERENCE_BATCH_RETRIES,
    retry_delay_seconds=INFERENCE_BATCH_RETRY_DELAY_S,
)
async def inference_batch_of_documents_cpu(
    batch: list[DocumentStem],
    config_json: JsonDict,
    classifier_spec_json: JsonDict,
    inference_group: str | None = None,
) -> BatchInferenceResult | Fault:
    return await _inference_batch_of_documents(
        batch,
        config_json,
        classifier_spec_json,
        inference_group,
    )


@flow(
    result_storage=S3_BLOCK_RESULTS_CACHE,
    retries=INFERENCE_BATCH_RETRIES,
    retry_delay_seconds=INFERENCE_BATCH_RETRY_DELAY_S,
    timeout_seconds=int(timedelta(hours=24).total_seconds()),
)
async def inference_batch_of_documents_gpu(
    batch: list[DocumentStem],
    config_json: JsonDict,
    classifier_spec_json: JsonDict,
    inference_group: str | None = None,
) -> BatchInferenceResult | Fault:
    return await _inference_batch_of_documents(
        batch,
        config_json,
        classifier_spec_json,
        inference_group,
    )


def is_a_sabin_placeholder(stem: DocumentStem):
    """
    Returns True if document matches the naming convention of a Sabin Placeholder document

    Sabin Placeholder Document stems have dummy files which can not be processed at Inference time
    See https://linear.app/climate-policy-radar/issue/APP-391/spike-getting-families-with-no-documents-into-vespa
    """

    return stem.lower().startswith("sabin") and stem.lower().endswith("placeholder")


def filter_document_batch(
    file_stems: Sequence[DocumentStem], spec: ClassifierSpec
) -> FilterResult:
    """
    Filter documents by rules.

    Given a sequence of DocumentStems, applies filtering rules to
    return a FilterResult contain the lists of accepted and removed
    DocumentStems according to both the ClassifierSpec rules and the
    Sabin placeholder filter rules.

    Filters out DocumentStems according to the Classifier Spec rules
    to prevent them from being submitted for Inference. Filters out
    Sabin placeholder DocumentStems, to prevent them from being
    submitted for Inference. The Sabin placeholder Document stems have
    dummy files which can not be processed at Inference time
    """

    removed_file_stems = []
    accepted_file_stems = []
    for stem in file_stems:
        if is_a_sabin_placeholder(stem):
            removed_file_stems.append(stem)
        elif should_skip_doc(stem, spec):
            removed_file_stems.append(stem)
        else:
            accepted_file_stems.append(stem)
    return FilterResult(removed=removed_file_stems, accepted=accepted_file_stems)


class Metadata(BaseModel):
    """Lineage information for this inference run."""

    flow_run: FlowRun
    run_output_identifier: RunOutputIdentifier
    classifier_specs: list[ClassifierSpec]
    config: Config


async def store_metadata(
    config: Config,
    classifier_specs: list[ClassifierSpec],
    run_output_identifier: RunOutputIdentifier,
) -> None:
    logger = get_logger()

    run_context = get_run_context()
    if isinstance(run_context, TaskRunContext):
        raise ValueError("expected flow run context but got task run context")

    if run_context.flow_run is None:
        raise ValueError("run context is missing flow run")

    metadata = Metadata(
        flow_run=run_context.flow_run,
        run_output_identifier=run_output_identifier,
        classifier_specs=classifier_specs,
        config=config,
    )

    metadata_json = metadata.model_dump_json()

    logger.debug(f"writing metadata: {metadata_json}")

    s3_uri = S3Uri(
        bucket=config.cache_bucket_str,
        key=os.path.join(
            config.inference_document_target_prefix,
            run_output_identifier,
            METADATA_FILE_NAME,
        ),
    )

    session = get_async_session(
        region_name=config.bucket_region,
        aws_env=config.aws_env,
    )
    async with session.client("s3") as s3_client:
        response: PutObjectOutputTypeDef = await s3_client.put_object(
            Bucket=s3_uri.bucket,
            Key=s3_uri.key,
            Body=metadata_json,
            ContentType="application/json",
        )

        status_code = response["ResponseMetadata"]["HTTPStatusCode"]
        if status_code != 200:
            raise ValueError(
                f"failed to store metadata to S3. Status code: {status_code}"
            )

    logger.debug(f"wrote metadata to {s3_uri}")


async def store_inference_result(
    config: Config,
    successful_document_stems: set[DocumentStem],
    run_output_identifier: RunOutputIdentifier,
) -> None:
    """Store the inference result to S3 for later use."""
    logger = get_logger()

    run_context = get_run_context()
    if isinstance(run_context, TaskRunContext):
        raise ValueError("expected flow run context but got task run context")

    if run_context.flow_run is None:
        raise ValueError("run context is missing flow run")

    if run_context.flow_run.start_time is None:
        raise ValueError("flow run didn't have a start time")

    result_data = {
        "successful_document_stems": list(successful_document_stems),
    }

    result_json = json.dumps(result_data)

    logger.debug(f"writing inference result: {len(result_json)} bytes")

    s3_uri = build_inference_result_s3_uri(
        cache_bucket_str=config.cache_bucket_str,
        inference_document_target_prefix=config.inference_document_target_prefix,
        run_output_identifier=run_output_identifier,
    )

    session = get_async_session(
        region_name=config.bucket_region,
        aws_env=config.aws_env,
    )
    async with session.client("s3") as s3_client:
        response: PutObjectOutputTypeDef = await s3_client.put_object(
            Bucket=s3_uri.bucket,
            Key=s3_uri.key,
            Body=result_json,
            ContentType="application/json",
        )

        status_code = response["ResponseMetadata"]["HTTPStatusCode"]
        if status_code != 200:
            raise ValueError(
                f"Failed to store inference result to S3. Status code: {status_code}"
            )

    logger.debug(f"wrote inference result to {s3_uri}")


@overload
async def inference(
    classifier_specs: Sequence[ClassifierSpec] | None = None,
    document_ids: Sequence[DocumentImportId] | None = None,
    document_ids_s3_path: str | None = None,
    inference_document_source_prefix: str | None = None,
    inference_document_target_prefix: str | None = None,
    config: Config | None = None,
    batch_size: int = INFERENCE_BATCH_SIZE_DEFAULT,
    classifier_cpu_concurrency_limit: PositiveInt = CLASSIFIER_CPU_CONCURRENCY_LIMIT,
    classifier_gpu_concurrency_limit: PositiveInt = CLASSIFIER_GPU_CONCURRENCY_LIMIT,
    skip_existing_inference_results: bool = True,
    return_pointer: Literal[False] = False,
) -> set[DocumentStem] | Fault: ...


@overload
async def inference(
    classifier_specs: Sequence[ClassifierSpec] | None = None,
    document_ids: Sequence[DocumentImportId] | None = None,
    document_ids_s3_path: str | None = None,
    inference_document_source_prefix: str | None = None,
    inference_document_target_prefix: str | None = None,
    config: Config | None = None,
    batch_size: int = INFERENCE_BATCH_SIZE_DEFAULT,
    classifier_cpu_concurrency_limit: PositiveInt = CLASSIFIER_CPU_CONCURRENCY_LIMIT,
    classifier_gpu_concurrency_limit: PositiveInt = CLASSIFIER_GPU_CONCURRENCY_LIMIT,
    skip_existing_inference_results: bool = True,
    return_pointer: Literal[True] = ...,
) -> RunOutputIdentifier | Fault: ...


@flow(
    on_failure=[SlackNotify.message],
    on_crashed=[SlackNotify.message],
)
async def inference(
    classifier_specs: Sequence[ClassifierSpec] | None = None,
    document_ids: Sequence[DocumentImportId] | None = None,
    document_ids_s3_path: str | None = None,
    inference_document_source_prefix: str | None = None,
    inference_document_target_prefix: str | None = None,
    config: Config | None = None,
    batch_size: int = INFERENCE_BATCH_SIZE_DEFAULT,
    classifier_cpu_concurrency_limit: PositiveInt = CLASSIFIER_CPU_CONCURRENCY_LIMIT,
    classifier_gpu_concurrency_limit: PositiveInt = CLASSIFIER_GPU_CONCURRENCY_LIMIT,
    skip_existing_inference_results: bool = True,
    return_pointer: bool = False,
) -> set[DocumentStem] | RunOutputIdentifier | Fault:
    """
    Flow to run inference on documents within a bucket prefix.

    Default behaviour is to run on everything, pass document_ids to
    limit to specific files.

    Iterates: classifiers > documents > passages. Loading output into S3

    params:
    - document_ids: List of document ids to run inference on
    - document_ids_s3_path: S3 path string (e.g., "s3://bucket/key") to a file
        containing document IDs (one per line). Mutually exclusive with document_ids
        parameter.
    - inference_document_source_prefix: Optional source prefix override for reading
        input documents.
    - inference_document_target_prefix: Optional target prefix override for writing
        inference results.
    - classifier_spec: List of classifier names and aliases (alias tag
      for the version) to run inference with
    - config: A Config object, uses the default if not given. Usually
      there is no need to change this outside of local dev
    - skip_existing_inference_results: Skip documents that already have
      inference results in S3. Set to False to force re-processing.
    - return_pointer: Either return a pointer to the results, a run
      output identifier, or the return the results themselves
      directly. Since there can be a large amount of document IDs, the
      direct results may be too big to pass, if running in Prefect.
      Instead, you can load the results in the next place, via the
      pointer.
    """
    logger = get_logger()
    if not config:
        config = await Config.create()

    if inference_document_source_prefix is not None:
        config.inference_document_source_prefix = validate_s3_prefix(
            inference_document_source_prefix
        )
    if inference_document_target_prefix is not None:
        config.inference_document_target_prefix = validate_s3_prefix(
            inference_document_target_prefix
        )
    logger.info(f"Running with config: {config}")

    run_output_identifier = build_run_output_identifier()

    logger.info(f"using run output identifier `{run_output_identifier}`")

    document_ids_s3_uri: S3Uri | None = (
        S3Uri.from_s3_path(document_ids_s3_path) if document_ids_s3_path else None
    )

    text_extraction_dates = await list_bucket_file_stems(config=config)
    validated_file_stems = await determine_file_stems(
        config=config,
        requested_document_ids=document_ids,
        document_ids_s3_uri=document_ids_s3_uri,
        current_bucket_file_stems=list(text_extraction_dates),
    )

    if classifier_specs is None:
        classifier_specs = load_classifier_specs(config.aws_env)

    disallow_latest_alias(classifier_specs)

    try:
        if config.cache_bucket:
            await store_metadata(
                config=config,
                classifier_specs=list(classifier_specs),
                run_output_identifier=run_output_identifier,
            )
    except Exception as e:
        logger.error(f"Failed to store metadata: {e}")

    logger.info(
        f"Running with {len(validated_file_stems)} documents and "
        f"{len(classifier_specs)} classifiers"
    )

    # Shared by all batches of this run, so their energy records can be found
    # together. The id suffix keeps it unique, as Prefect's run names repeat.
    flow_run = _current_flow_run()
    inference_group = (
        f"{flow_run.name}-{str(flow_run.id)[:8]}"
        if flow_run
        else f"local-{generate_slug(2)}"
    )

    def parameters(
        classifier_spec: ClassifierSpec,
        document_batch: Sequence[DocumentStem],
    ) -> dict[str, Any]:
        return {
            "batch": document_batch,
            "config_json": config.to_json(),
            "classifier_spec_json": classifier_spec.model_dump(),
            "inference_group": inference_group,
        }

    # Prepare document batches based on classifier specs
    requested_document_stems: set[DocumentStem] = set()
    cpu_batches: list[ParameterisedFlow] = []
    gpu_batches: list[ParameterisedFlow] = []
    batches_dispatched: dict[ClassifierSpec, int] = {}
    removal_details: dict[ClassifierSpec, int] = {}
    skipped_by_cache: dict[ClassifierSpec, set[DocumentStem]] = {}
    existing_results_count: dict[ClassifierSpec, int] = {}
    accepted_documents_count: dict[ClassifierSpec, int] = {}

    async def documents_to_process_for(
        classifier_spec: ClassifierSpec,
        filter_result: FilterResult,
        s3_client: S3Client,
    ) -> tuple[Sequence[DocumentStem], set[DocumentStem], int]:
        if not skip_existing_inference_results:
            return filter_result.accepted, set(), 0
        return await filter_existing_inference_results(
            config=config,
            classifier_spec=classifier_spec,
            filter_result=filter_result,
            text_extraction_dates=text_extraction_dates,
            s3_client=s3_client,
        )

    filter_results = [
        filter_document_batch(validated_file_stems, classifier_spec)
        for classifier_spec in classifier_specs
    ]
    semaphore = asyncio.Semaphore(EXISTING_RESULTS_CONCURRENCY_LIMIT)
    session = get_async_session(
        region_name=config.bucket_region,
        aws_env=config.aws_env,
    )
    boto_config = AioConfig(max_pool_connections=EXISTING_RESULTS_CONCURRENCY_LIMIT * 2)
    async with session.client("s3", config=boto_config) as s3_client:
        documents_to_process_results = await asyncio.gather(
            *[
                wait_for_semaphore(
                    semaphore,
                    documents_to_process_for(classifier_spec, filter_result, s3_client),
                )
                for classifier_spec, filter_result in zip(
                    classifier_specs, filter_results
                )
            ]
        )

    for classifier_spec, filter_result, (
        documents_to_process,
        skipped_stems,
        existing_count,
    ) in zip(classifier_specs, filter_results, documents_to_process_results):
        accepted_documents_count[classifier_spec] = len(filter_result.accepted)
        skipped_by_cache[classifier_spec] = skipped_stems
        existing_results_count[classifier_spec] = existing_count

        # Track all documents we were asked to process (including skipped ones)
        requested_document_stems.update(documents_to_process)
        requested_document_stems.update(skipped_by_cache[classifier_spec])
        removal_details[classifier_spec] = len(filter_result.removed)
        batches_dispatched[classifier_spec] = 0
        for document_batch in iterate_batch(documents_to_process, batch_size):
            batches_dispatched[classifier_spec] += 1
            params = parameters(classifier_spec, document_batch)
            if (
                classifier_spec.compute_environment
                and classifier_spec.compute_environment.gpu
            ):
                gpu_batches.append(
                    ParameterisedFlow(
                        fn=inference_batch_of_documents_gpu, params=params
                    )
                )
            else:
                cpu_batches.append(
                    ParameterisedFlow(
                        fn=inference_batch_of_documents_cpu, params=params
                    )
                )

    await create_dont_run_on_docs_summary_artifact(
        config=config,
        removal_details=removal_details,
        skipped_by_cache=skipped_by_cache,
        existing_results_count=existing_results_count,
        accepted_documents_count=accepted_documents_count,
    )

    parameterised_batches = [*cpu_batches, *gpu_batches]

    all_raw_successes: list[BatchInferenceResult] = []
    all_raw_failures: list[BaseException | FlowRun] = []

    with Profiler(
        printer=print,
        name="running classifier inference with map_as_sub_flow",
    ):
        coros = []
        if cpu_batches:
            coros.append(
                map_as_sub_flow(
                    aws_env=config.aws_env,
                    counter=classifier_cpu_concurrency_limit,
                    parameterised_batches=cpu_batches,
                    unwrap_result=True,
                )
            )
        if gpu_batches:
            coros.append(
                map_as_sub_flow(
                    aws_env=config.aws_env,
                    counter=classifier_gpu_concurrency_limit,
                    parameterised_batches=gpu_batches,
                    unwrap_result=True,
                )
            )

        results = await asyncio.gather(*coros)
        for raw_successes, raw_failures in results:
            all_raw_successes.extend(raw_successes)
            all_raw_failures.extend(raw_failures)

    energy_total = await roll_up_inference_energy(
        config, inference_group, classifier_specs, batches_dispatched
    )
    # The type of response when running as a sub deployment is:
    #   <class 'inference.BatchInferenceResult'>
    all_successes = [
        BatchInferenceResult(**result.model_dump()) for result in all_raw_successes
    ]

    successful_classifier_specs = []
    failed_classifier_specs = []
    success_specs = [str(result.classifier_spec) for result in all_successes]
    for spec in classifier_specs:
        if str(spec) in success_specs:
            successful_classifier_specs.append(spec)
        else:
            failed_classifier_specs.append(spec)

    (successful_document_stems, failed_document_stems, all_noop_documents) = (
        gather_document_stems(
            parameterised_batches=parameterised_batches,
            requested_document_stems=requested_document_stems,
            batch_inference_results=all_successes,
        )
    )

    # Add skipped documents to successful stems, as they have
    # inference results already computed.
    all_skipped_stems = set().union(*skipped_by_cache.values())
    successful_document_stems.update(all_skipped_stems)

    inference_run_failed: bool = did_inference_fail(
        batch_inference_results=all_successes,
        requested_document_stems=requested_document_stems,
        successful_document_stems=successful_document_stems,
        noop_document_stems=all_noop_documents,
    )

    await create_inference_summary_artifact(
        config=config,
        requested_document_stems=list(requested_document_stems),
        successful_documents=successful_document_stems,
        failed_documents=failed_document_stems,
        noop_documents=all_noop_documents,
        classifier_specs=list(classifier_specs),
        successful_classifier_specs=successful_classifier_specs,
        failed_classifier_specs=failed_classifier_specs,
        removal_details=removal_details,
        skipped_by_cache=skipped_by_cache,
        run_output_identifier=run_output_identifier,
        energy_total=energy_total,
    )

    try:
        if config.cache_bucket:
            await store_inference_result(
                config=config,
                successful_document_stems=successful_document_stems,
                run_output_identifier=run_output_identifier,
            )
    except Exception as e:
        logger.error(f"Failed to store inference result: {e}")

    if inference_run_failed:
        raise Fault(
            msg="Some inference batches had failures.",
            loggable_data={
                "failed_classifiers_count": len(failed_classifier_specs),
                "successful_batches": len(all_raw_successes),
                "failed_batches": len(all_raw_failures),
            },
            data={
                "successful_document_stems": successful_document_stems,
                "run_output_identifier": run_output_identifier,
            },
        )

    if return_pointer:
        return run_output_identifier
    else:
        return successful_document_stems


async def create_dont_run_on_docs_summary_artifact(
    config: Config,
    removal_details: dict[ClassifierSpec, int],
    skipped_by_cache: dict[ClassifierSpec, set[DocumentStem]],
    existing_results_count: dict[ClassifierSpec, int],
    accepted_documents_count: dict[ClassifierSpec, int],
) -> None:
    """Create an artifact with a summary about the inference run."""

    description = "# Document removals and cache skips per classifier"
    table = [
        {
            "Wikibase ID": spec.wikibase_id,
            "Classifier ID": spec.classifier_id,
            "Dont Run Ons": [s.value for s in (spec.dont_run_on or [])],
            "Removals": count,
            "Accepted": accepted_documents_count.get(spec, 0),
            "Existing Results": existing_results_count.get(spec, 0),
            "Skipped": len(skipped_by_cache.get(spec, set())),
        }
        for spec, count in removal_details.items()
    ]
    await acreate_table_artifact(
        key=f"removal-details-{config.aws_env.value}-{generate_slug(2)}",
        table=table,
        description=description,
    )


async def create_inference_summary_artifact(
    config: Config,
    requested_document_stems: list[DocumentStem],
    successful_documents: set[DocumentStem],
    failed_documents: set[DocumentStem],
    noop_documents: set[DocumentStem],
    classifier_specs: list[ClassifierSpec],
    successful_classifier_specs: list[ClassifierSpec],
    failed_classifier_specs: list[ClassifierSpec],
    removal_details: dict[ClassifierSpec, int],
    skipped_by_cache: dict[ClassifierSpec, set[DocumentStem]],
    run_output_identifier: RunOutputIdentifier,
    energy_total: EnergyReport | None = None,
) -> None:
    """Create an artifact with a summary about the inference run."""

    total_skipped_by_cache = sum(len(stems) for stems in skipped_by_cache.values())
    total_noop = len(noop_documents)
    total_documents_to_process = len(requested_document_stems)

    # Format the overview information as a string for the description
    overview_description = f"""# Classifier Inference Summary

## Overview
- **Environment**: {config.aws_env.value}
- **Total documents to process**: {total_documents_to_process}
- **Total documents skipped (cached)**: {total_skipped_by_cache}
- **Total documents skipped (noop)**: {total_noop}
- **Total successful documents**: {len(successful_documents)}
- **Total failed documents**: {len(failed_documents)}
- **Total classifiers**: {len(classifier_specs)}
- **Successful classifiers**: {len(successful_classifier_specs)}
- **Failed classifiers**: {len(failed_classifier_specs)}
- **Classifiers with removals**: {len(removal_details)}
- **Run output identifier**: {run_output_identifier}
"""
    if energy_total is not None:
        overview_description += f"""
## Total inference run energy
- **Total**: {energy_total.total_kwh:.4f} kWh, {energy_total.total_kgco2e:.4f} kgCO2e, {energy_total.total_water_l:.3f} L water
- **Local compute**: {energy_total.local_kwh:.4f} kWh over {energy_total.duration_s:.0f}s
- **LLM**: {energy_total.llm_kwh:.4f} kWh from {energy_total.llm_requests} requests
"""
    # Create classifier details table
    classifier_details = [
        {
            "Classifier": str(spec),
            "Filtered Out": removal_details[spec],
            "Cached (Skipped)": len(skipped_by_cache.get(spec, set())),
            "Status": "✓",
        }
        for spec in successful_classifier_specs
    ] + [
        {
            "Classifier": spec.wikibase_id,
            "Filtered Out": removal_details[spec],
            "Cached (Skipped)": len(skipped_by_cache.get(spec, set())),
            "Status": "✗",
        }
        for spec in failed_classifier_specs
    ]

    await acreate_table_artifact(
        key=f"classifier-inference-{config.aws_env.value}-{generate_slug(2)}",
        table=classifier_details,
        description=overview_description,
    )
