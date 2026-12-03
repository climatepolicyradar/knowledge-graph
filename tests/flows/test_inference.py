import json
import os
import random
import string
import tempfile
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from botocore.client import ClientError
from prefect.client.schemas.objects import FlowRun
from prefect.context import FlowRunContext
from prefect.states import Completed, Running
from pydantic import ValidationError

from flows.classifier_specs.spec_interface import ClassifierSpec, DontRunOnEnum
from flows.inference import (
    INFERENCE_BATCH_RETRIES,
    INFERENCE_ENERGY_PREFIX,
    BatchInferenceResult,
    ClassifierEnergy,
    FilterResult,
    Metadata,
    ParameterisedFlow,
    SingleDocumentInferenceResult,
    _get_labelled_passage_from_prediction,
    _inference_batch_of_documents,
    _validate_spans,
    determine_file_stems,
    did_inference_fail,
    document_passages,
    filter_document_batch,
    filter_existing_inference_results,
    gather_document_stems,
    get_existing_inference_results,
    inference,
    inference_batch_of_documents_cpu,
    is_noop_document,
    is_total_batch_failure,
    list_bucket_file_stems,
    load_classifier_from_model_registry,
    load_document,
    log_classifier_energy_to_wandb,
    parse_client_error_details,
    process_single_document_inference,
    read_inference_energy_records,
    roll_up_inference_energy,
    run_classifier_inference_on_document,
    store_inference_result,
    store_metadata,
    sum_energy_by_classifier,
    write_inference_energy_record,
)
from flows.models import (
    BaseParserOutputV2,
    BlockType,
    PDFDataV2,
)
from flows.utils import (
    DocumentImportId,
    DocumentStem,
    Fault,
    JsonDict,
)
from knowledge_graph.energy import EnergyReport
from knowledge_graph.identifiers import ClassifierID, ConceptID, Identifier, WikibaseID
from knowledge_graph.labelled_passage import LabelledPassage
from knowledge_graph.span import Span
from knowledge_graph.utils import (
    deserialise_pydantic_list_from_jsonl,
    deserialise_pydantic_list_with_fallback,
    serialise_pydantic_list_as_jsonl,
)

# Returned by the stubbed tracker, so tests can assert exact values
FAKE_ENERGY = EnergyReport(local_kwh=0.001, local_kgco2e=0.0005, duration_s=2.0)


@pytest.fixture(autouse=True)
def stub_compute_energy_usage(monkeypatch):
    """Replace CodeCarbon, which is slow and may call out over HTTP"""

    @contextmanager
    def _fake_tracker():
        yield FAKE_ENERGY

    monkeypatch.setattr("flows.inference.track_compute_energy_usage", _fake_tracker)


@pytest.fixture
def mock_deployment():
    """A `run_deployment` mock wrapper that lets result state be customised."""

    class MockDeployment:
        def __init__(self, state, name="test-flow-run"):
            """Mock run deployment, a state per call"""
            self.state = state
            self.name = name
            self._mock_patch = None

        async def mock_awaitable(self, *args, **kwargs):
            """
            Generate FlowRun with next state from the iterator.

            If self.state is callable it is invoked with the same args/kwargs
            so callers can return different states per call.
            """
            flow_id = uuid.uuid4()
            flow_name = f"{self.name}-{str(flow_id)[:8]}"
            state = self.state(*args, **kwargs) if callable(self.state) else self.state
            return FlowRun(flow_id=flow_id, name=flow_name, state=state)

        def __enter__(self):
            self._mock_patch = patch("flows.utils.run_deployment")
            mock_instance = self._mock_patch.__enter__()
            mock_instance.side_effect = self.mock_awaitable
            return mock_instance

        def __exit__(self, exc_type, exc_val, exc_tb):
            return self._mock_patch.__exit__(exc_type, exc_val, exc_tb)

    return MockDeployment


async def helper_list_labels_in_bucket(test_config, bucket_name, async_s3_client):
    # Find out what is now in the spans bucket

    response = await async_s3_client.list_objects_v2(
        Bucket=bucket_name, Prefix=test_config.inference_document_target_prefix
    )
    labels = [c.get("Key") for c in response.get("Contents", [])]
    return labels


@pytest.mark.asyncio
async def test_list_bucket_file_stems(test_config, mock_async_bucket_documents):
    expected_ids = [Path(d).stem for d in mock_async_bucket_documents]
    got = await list_bucket_file_stems(test_config)
    assert sorted(expected_ids) == sorted(got)
    assert all(isinstance(d, datetime) for d in got.values())


@pytest.mark.parametrize(
    ("doc_ids", "bucket_ids", "expected"),
    [
        (
            ["AF.document.002MMUCR.n0000"],
            [
                "AF.document.002MMUCR.n0000",
                "AF.document.AFRDG00038.n0000",
                "CCLW.document.i00001313.n0000",
            ],
            ["AF.document.002MMUCR.n0000"],
        ),
        (None, ["AF.document.002MMUCR.n0000"], ["AF.document.002MMUCR.n0000"]),
    ],
)
@pytest.mark.asyncio
async def test_determine_file_stems(
    mock_bucket_new_and_updated_documents_json,
    test_config,
    doc_ids,
    bucket_ids,
    expected,
):
    got = await determine_file_stems(
        config=test_config,
        requested_document_ids=doc_ids,
        current_bucket_file_stems=bucket_ids,
    )
    assert got == expected


@pytest.mark.asyncio
async def test_determine_file_stems__error(
    mock_bucket_new_and_updated_documents_json, test_config
):
    with pytest.raises(ValueError):
        _ = await determine_file_stems(
            config=test_config,
            requested_document_ids=[
                DocumentImportId("AF.document.002MMUCR.n0000"),
                DocumentImportId("AF.document.AFRDG00038.n00002"),
            ],
            current_bucket_file_stems=[
                DocumentStem("CCLW.document.i00001313.n0000"),
                DocumentStem("AF.document.002MMUCR.n0000"),
            ],
        )


@pytest.mark.asyncio
async def test_inference_with_document_ids_s3_path(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_async_bucket,
    mock_async_bucket_multiple_sources,
    mock_deployment,
    mock_s3_async_client,
):
    """Test inference flow with document_ids_s3_path parameter."""
    input_doc_ids = [
        DocumentImportId(Path(doc).stem) for doc in mock_async_bucket_multiple_sources
    ]
    gef_doc_id, cpr_doc_id, sabin_doc_id = input_doc_ids

    spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="bvaw9xxm",
        wandb_registry_version="v13",
    )

    s3_key: str = "test-document-ids.txt"
    s3_path: str = f"s3://{test_config.cache_bucket}/" + s3_key

    file_content: str = json.dumps(input_doc_ids)
    await mock_s3_async_client.put_object(
        Bucket=test_config.cache_bucket,
        Key=s3_key,
        Body=file_content.encode("utf-8"),
    )

    batch_stems = [
        DocumentStem(str(doc_id)) for doc_id in [gef_doc_id, cpr_doc_id, sabin_doc_id]
    ]
    state = Completed(
        data=BatchInferenceResult(
            batch_document_stems=batch_stems,
            successful_document_stems=batch_stems,
            classifier_spec=spec,
            failed=False,
        ),
    )
    with mock_deployment(state) as mock_inference_run_deployment:
        # Run the inference flow with document_ids_s3_path
        result = await inference(
            classifier_specs=[spec],
            document_ids_s3_path=s3_path,
            config=test_config,
        )

        assert isinstance(result, set)
        assert len(result) > 0
        assert mock_inference_run_deployment.called


@pytest.mark.asyncio
async def test_inference_with_document_ids_s3_path_and_document_ids_error(
    test_config,
    mock_async_bucket,
    mock_s3_async_client,
):
    """
    Test that providing both document_ids and document_ids_s3_path raises an error.

    Users must pick one input method - either provide document_ids directly or
    provide a file path containing document IDs, but not both.
    """
    input_doc_ids = [
        DocumentImportId("AF.document.002MMUCR.n0000"),
        DocumentImportId("AF.document.AFRDG00038.n00002"),
    ]

    s3_key: str = "test-document-ids.txt"
    s3_path: str = f"s3://{test_config.cache_bucket}/" + s3_key

    file_content: str = json.dumps(input_doc_ids)
    await mock_s3_async_client.put_object(
        Bucket=test_config.cache_bucket,
        Key=s3_key,
        Body=file_content.encode("utf-8"),
    )

    spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="bvaw9xxm",
        wandb_registry_version="v13",
    )

    # Verify that providing both parameters raises a ValueError
    with pytest.raises(
        ValueError,
        match="`document_ids` and `document_ids_s3_path` are mutually exclusive.",
    ) as exc_info:
        await inference(
            classifier_specs=[spec],
            document_ids=input_doc_ids,
            document_ids_s3_path=s3_path,
            config=test_config,
        )

    # Verify the error message is clear about the conflict
    error_message = str(exc_info.value).lower()
    assert "document" in error_message or "mutually" in error_message


@pytest.mark.asyncio
async def test_inference_with_document_ids_s3_path_file_not_found(
    mock_s3_async_client, mock_async_bucket, test_config
):
    """Test that providing a non-existent S3 file raises an error."""
    spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="bvaw9xxm",
        wandb_registry_version="v13",
    )

    non_existent_s3_key: str = "non-existent-file.txt"
    non_existent_s3_path: str = (
        f"s3://{test_config.cache_bucket}/" + non_existent_s3_key
    )

    with pytest.raises(
        (FileNotFoundError),
        match="File not found: s3://test_bucket/non-existent-file.txt",
    ):
        await inference(
            classifier_specs=[spec],
            document_ids_s3_path=non_existent_s3_path,
            config=test_config,
        )


@pytest.mark.asyncio
async def test_inference_with_document_ids_s3_path_empty_file(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_async_bucket,
    mock_deployment,
    mock_s3_async_client,
):
    """Test inference with an empty document ID file."""
    spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="bvaw9xxm",
        wandb_registry_version="v13",
    )

    s3_key: str = "empty-document-ids.txt"
    s3_path: str = f"s3://{test_config.cache_bucket}/" + s3_key

    await mock_s3_async_client.put_object(
        Bucket=test_config.cache_bucket,
        Key=s3_key,
        Body="".encode("utf-8"),
    )

    with pytest.raises(
        (ValueError),
        match="No document IDs found in file: s3://test_bucket/empty-document-ids.txt",
    ):
        await inference(
            classifier_specs=[spec],
            document_ids_s3_path=s3_path,
            config=test_config,
        )


@pytest.mark.asyncio
async def test_load_classifier__existing_classifier(
    mock_wandb, test_config, mock_classifiers_dir, local_classifier_id
):
    wikibase_id, classifier_id, wandb_registry_version = local_classifier_id
    _, mock_run, mock_artifact = mock_wandb
    spec = ClassifierSpec(
        wikibase_id=wikibase_id,
        classifier_id=classifier_id,  # no longer used but required for validation
        wandb_registry_version=wandb_registry_version,
    )
    classifier = await load_classifier_from_model_registry(
        mock_run,
        test_config,
        spec,
    )

    assert wikibase_id == classifier.concept.wikibase_id
    assert classifier.id == classifier_id


_BASE_DOC_KWARGS = dict(
    document_id="test",
)
_STUB_PDF_DATA = PDFDataV2(page_metadata=[], md5sum="", text_blocks=[])


@pytest.mark.parametrize(
    "doc_overrides, expected_result",
    [
        pytest.param(
            dict(
                languages=["en"],
                document_content_type="application/pdf",
                pdf_data=_STUB_PDF_DATA,
            ),
            False,
            id="english_pdf_valid",
        ),
        pytest.param(
            dict(languages=[]),
            True,
            id="no_languages_no_data",
        ),
        pytest.param(
            dict(
                languages=["fr"],
                document_content_type="application/pdf",
                pdf_data=_STUB_PDF_DATA,
            ),
            True,
            id="non_english",
        ),
    ],
)
def test_is_noop_document(doc_overrides: dict, expected_result: bool):
    doc = BaseParserOutputV2(**(_BASE_DOC_KWARGS | doc_overrides))
    assert expected_result == is_noop_document(doc)


@pytest.mark.asyncio
async def test_load_document(
    test_config, mock_async_bucket_documents, mock_s3_async_client
):
    valid_doc, invalid_doc = mock_async_bucket_documents

    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q123"),
        classifier_id=ClassifierID("testabcd"),
        wandb_registry_version="v1",
    )

    # Noop doc
    invalid_document_stem = Path(invalid_doc).stem
    invalid_document_result = SingleDocumentInferenceResult(
        document_stem=DocumentStem(invalid_document_stem),
        document=None,
        labelled_passages=[],
        document_etag="abbaabba",
        document_last_modified=datetime(2025, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
        classifier_spec=classifier_spec,
    )
    result = await load_document(
        test_config,
        document_result=invalid_document_result,
        s3_client=mock_s3_async_client,
    )
    assert result.noop

    # Valid Doc
    valid_document_stem = Path(valid_doc).stem
    valid_document_result = SingleDocumentInferenceResult(
        document_stem=DocumentStem(valid_document_stem),
        document=None,
        labelled_passages=[],
        document_etag="abbaabba",
        document_last_modified=datetime(2025, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
        classifier_spec=classifier_spec,
    )
    result = await load_document(
        test_config,
        document_result=valid_document_result,
        s3_client=mock_s3_async_client,
    )
    assert isinstance(result.document, BaseParserOutputV2)


_HTML_DOCUMENT = {
    "document_id": "HTML.document.0.1",
    "document_content_type": "text/html",
    "languages": ["en"],
    "html_data": {
        "has_valid_text": True,
        "text_blocks": [
            {
                "text": ["Some valid English text"],
                "text_block_id": "b0",
                "type": "Text",
                "type_confidence": 0.5,
            }
        ],
    },
    "pdf_data": None,
}


def test_parser_output_v2_rejects_html_data():
    with pytest.raises(ValidationError, match="html_data isn't supported"):
        BaseParserOutputV2.model_validate(_HTML_DOCUMENT)


@pytest.mark.asyncio
async def test_load_document__html_document_is_rejected(
    test_config, mock_async_bucket, mock_s3_async_client
):
    """An English HTML document fails at load, rather than mid-extraction."""
    document_stem = DocumentStem(_HTML_DOCUMENT["document_id"])
    await mock_s3_async_client.put_object(
        Bucket=mock_async_bucket,
        Key=os.path.join(
            test_config.inference_document_source_prefix, f"{document_stem}.json"
        ),
        Body=BytesIO(json.dumps(_HTML_DOCUMENT).encode("utf-8")),
        ContentType="application/json",
    )
    document_result = SingleDocumentInferenceResult(
        document_stem=document_stem,
        document=None,
        labelled_passages=[],
        document_etag=None,
        document_last_modified=None,
        classifier_spec=ClassifierSpec(
            wikibase_id=WikibaseID("Q123"),
            classifier_id=ClassifierID("testabcd"),
            wandb_registry_version="v1",
        ),
    )

    with pytest.raises(ValidationError, match="html_data isn't supported"):
        await load_document(
            test_config,
            document_result=document_result,
            s3_client=mock_s3_async_client,
        )


def test_document_passages__blocked_types(parser_output_pdf):
    # Add a page number block that should be filtered out
    page_number_block = parser_output_pdf.pdf_data.text_blocks[0].model_copy(
        update={
            "text": "Page 1",
            "id": "page_1",
            "idx": 2,
            "type": BlockType.PAGE_NUMBER,
        }
    )
    parser_output_pdf.pdf_data.text_blocks.append(page_number_block)

    # Get all passages
    results = list(document_passages(parser_output_pdf))

    # Should only get the non-page-number block
    assert len(results) == 1
    assert results[0] == ("test pdf text", "2", 1)
    # Verify the page number block was filtered out
    assert not any(block_id == "page_1" for _, block_id, _ in results)


def test_document_passages__invalid_content_type(parser_output):
    # When the content type is none, empty list
    parser_output.document_content_type = None
    result = [i for i in document_passages(parser_output)]
    assert result == []


def test_document_passages__pdf(parser_output_pdf):
    pdf_result = document_passages(parser_output_pdf).__next__()
    assert pdf_result == ("test pdf text", "2", 1)


@pytest.mark.asyncio
async def test_inference_with_dont_run_on_filter(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_async_bucket,
    mock_async_bucket_multiple_sources,
    mock_deployment,
):
    input_doc_ids = [
        DocumentImportId(Path(doc).stem) for doc in mock_async_bucket_multiple_sources
    ]
    gef_doc_id, cpr_doc_id, sabin_doc_id = input_doc_ids

    spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="bvaw9xxm",
        wandb_registry_version="v13",
        dont_run_on=["cpr", "sabin"],
    )

    state = Completed(
        data=BatchInferenceResult(
            batch_document_stems=[gef_doc_id],
            successful_document_stems=[gef_doc_id],
            classifier_spec=spec,
            failed=False,
        ),
    )
    with mock_deployment(state) as mock_inference_run_deployment:
        from prefect.client.orchestration import get_client

        # Clean Up Prior Artifacts
        async with get_client() as client:
            artifacts = await client.read_artifacts()
            for artifact in artifacts:
                try:
                    await client.delete_artifact(artifact.id)
                except Exception:
                    pass

        # run the inference flow
        _ = await inference(
            classifier_specs=[spec],
            document_ids=input_doc_ids,
            config=test_config,
        )

        mock_inference_run_deployment.call_args.kwargs["parameters"]["batch"] == [
            gef_doc_id
        ]

        async with get_client() as client:
            artifacts = await client.read_artifacts()
            removal_artifacts = [
                a for a in artifacts if a.key and "removal-details-sandbox" in a.key
            ]

        assert len(removal_artifacts) == 1
        summary_artifact = removal_artifacts[0]
        assert summary_artifact and summary_artifact.description
        assert json.loads(summary_artifact.data) == [
            {
                "Wikibase ID": spec.wikibase_id,
                "Classifier ID": spec.classifier_id,
                "Dont Run Ons": ["cpr", "sabin"],
                "Removals": 2,
                "Accepted": 1,
                "Existing Results": 0,
                "Skipped": 0,
            }
        ]


@pytest.mark.asyncio
async def test_inference_with_gpu_enabled(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_async_bucket,
    mock_async_bucket_multiple_sources,
    mock_deployment,
):
    input_doc_ids = [
        DocumentImportId(Path(doc).stem) for doc in mock_async_bucket_multiple_sources
    ]
    output_doc_ids = [DocumentStem(doc) for doc in input_doc_ids]

    spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="bvaw9xxm",
        wandb_registry_version="v13",
        compute_environment=ClassifierSpec.ComputeEnvironment(gpu=True),
    )

    state = Completed(
        data=BatchInferenceResult(
            batch_document_stems=output_doc_ids,
            successful_document_stems=output_doc_ids,
            classifier_spec=spec,
            failed=False,
        ),
    )
    with mock_deployment(state) as mock_inference_run_deployment:
        # run the inference flow
        _ = await inference(
            classifier_specs=[spec],
            document_ids=input_doc_ids,
            config=test_config,
        )
        called_deployment = mock_inference_run_deployment.call_args.kwargs["name"]

    assert called_deployment == (
        "inference-batch-of-documents-gpu/kg-inference-batch-of-documents-gpu-sandbox"
    )


@pytest.mark.asyncio
async def test_inference_flow_returns_successful_batch_inference_result_with_docs(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_async_bucket_documents,
    mock_deployment,
):
    """Test inference flow when creating batches of inference results"""
    input_doc_ids = [
        DocumentImportId(Path(doc_file).stem)
        for doc_file in mock_async_bucket_documents
    ]

    expected_classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="bvaw9xxm",
        wandb_registry_version="v13",
    )

    state = Completed(
        data=BatchInferenceResult(
            batch_document_stems=list(input_doc_ids),
            successful_document_stems=list(input_doc_ids),
            classifier_spec=expected_classifier_spec,
            failed=False,
        )
    )

    with mock_deployment(state) as mock_inference_run_deployment:
        inference_result = await inference(
            classifier_specs=[expected_classifier_spec],
            document_ids=input_doc_ids,
            config=test_config,
        )

        mock_inference_run_deployment.assert_called_once()
        call_params = mock_inference_run_deployment.call_args.kwargs["parameters"]
        assert "config_json" in call_params
        assert "wandb_api_key" not in call_params["config_json"]

        assert type(inference_result) is set

        assert inference_result == set(input_doc_ids)


@pytest.mark.asyncio
async def test_run_classifier_inference_on_document(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    parser_output_pdf,
    snapshot,
):
    # Setup
    _, mock_run, _ = mock_wandb
    test_config.local_classifier_dir = mock_classifiers_dir

    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id=ClassifierID.generate("Q788", "v5"),
        wandb_registry_version="v5",
    )

    # Load classifier
    classifier = await load_classifier_from_model_registry(
        mock_run,
        test_config,
        classifier_spec,
    )
    document_stem = DocumentStem("PDF.document.0.1")
    document = parser_output_pdf
    document.document_id = document_stem
    document.pdf_data.text_blocks[
        0
    ].text = "Ministry of fishing, overfishing, seafood harvest and fisheries."
    store_result = SingleDocumentInferenceResult(
        document_stem=document_stem,
        labelled_passages=[],
        document_etag="abbaabba",
        document_last_modified=datetime(2025, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
        document=document,
        classifier_spec=classifier_spec,
    )

    result = await run_classifier_inference_on_document(
        result=store_result,
        classifier=classifier,
    )
    assert result.labelled_passages == snapshot
    assert result.labelled_passages[0].metadata["idx"] == 1


@pytest.mark.asyncio
async def test_run_classifier_inference_on_document__mocked_classifier():
    classifier = MagicMock()
    classifier.predict.return_value = [
        [
            Span(
                text="ADAPTATION FUND\nPROJECT PROPOSAL TO THE ADAPTATION FUND",
                start_index=0,
                end_index=15,
                labellers=["test_labeller"],
                timestamps=[datetime(2025, 1, 15, 10, 30, tzinfo=timezone.utc)],
            )
        ]
    ]

    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id=ClassifierID("6vxrmcuf"),
        wandb_registry_version="v7",
    )
    document_data = json.loads(
        (
            Path(__file__).parent
            / "fixtures"
            / "embeddings_input_v2"
            / "AF.chunked.1.1.json"
        ).read_text()
    )
    document = BaseParserOutputV2.model_validate(document_data)
    store_result = SingleDocumentInferenceResult(
        document_stem=DocumentStem("AF.chunked.1.1"),
        labelled_passages=[],
        document_etag="abbaabba",
        document_last_modified=datetime(2025, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
        document=document,
        classifier_spec=classifier_spec,
    )

    result = await run_classifier_inference_on_document(
        result=store_result,
        classifier=classifier,
    )

    assert classifier.predict.call_count == 1
    assert document.pdf_data is not None
    assert set(classifier.predict.call_args.args[0]) == set(
        [
            "PART I: FISHING PROJECT INFORMATION",
            "ADAPTATION FUND\nPROJECT PROPOSAL TO THE ADAPTATION FUND",
        ]
    )
    assert len(result.labelled_passages) == 1
    assert result.labelled_passages[0].id == document.pdf_data.text_blocks[0].id
    assert result.document_last_modified
    assert result.document_etag


@pytest.mark.asyncio
async def test_run_classifier_inference_on_document_passage_without_spans():
    """A passage the classifier finds nothing in is not stored."""
    document = BaseParserOutputV2.model_validate_json(
        (
            Path(__file__).parent
            / "fixtures"
            / "embeddings_input_v2"
            / "AF.chunked.1.1.json"
        ).read_text()
    )
    labelled_text = "ADAPTATION FUND\nPROJECT PROPOSAL TO THE ADAPTATION FUND"

    # The first passage gets a span, the second doesn't
    classifier = MagicMock()
    classifier.predict.return_value = [
        [
            Span(
                text=labelled_text,
                start_index=0,
                end_index=4,
                labellers=["test_labeller"],
                timestamps=[datetime(2025, 1, 15, 10, 30, tzinfo=timezone.utc)],
            )
        ],
        [],
    ]

    store_result = SingleDocumentInferenceResult(
        document_stem=DocumentStem("CCLW.executive.0.1"),
        labelled_passages=[],
        document_etag="abbaabba",
        document_last_modified=datetime(2025, 1, 15, 10, 30, tzinfo=timezone.utc),
        document=document,
        classifier_spec=ClassifierSpec(
            wikibase_id=WikibaseID("Q788"),
            classifier_id=ClassifierID("6vxrmcuf"),
            wandb_registry_version="v7",
        ),
    )

    result = await run_classifier_inference_on_document(
        result=store_result,
        classifier=classifier,
    )

    assert [len(p.spans) for p in result.labelled_passages] == [1]


@pytest.mark.asyncio
async def test_inference_batch_of_documents_cpu(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_s3_async_client,
    mock_async_bucket_documents,
    mock_prefect_s3_block,
    snapshot,
):
    """Test successful batch processing of documents."""
    mock_wandb_init, mock_run, _ = mock_wandb
    test_config.local_classifier_dir = mock_classifiers_dir

    # Prepare test data - use only the PDF document which has languages field
    batch = [
        DocumentStem(Path(mock_async_bucket_documents[0]).stem)
    ]  # PDF.document.0.1 has languages
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="6vxrmcuf",
        wandb_registry_version="v7",
    )
    config_json = JsonDict(
        {
            "cache_bucket": test_config.cache_bucket,
            "wandb_model_registry": test_config.wandb_model_registry,
            "wandb_entity": test_config.wandb_entity,
            "aws_env": test_config.aws_env.value,
            "local_classifier_dir": str(test_config.local_classifier_dir),
        }
    )

    # Should not raise any exceptions for successful processing
    inference_batch_of_documents_cpu.flow_run_name = (
        "test-inference-batch-of-documents-cpu"
    )
    with patch(
        "flows.inference.get_aws_ssm_param", return_value="retrieved-wandb-api-key"
    ) as mock_get_aws_ssm_param:
        result_state = await inference_batch_of_documents_cpu(
            batch=batch,
            config_json=config_json,
            classifier_spec_json=JsonDict(classifier_spec.model_dump()),
            return_state=True,
        )

    result = await result_state.result()
    assert isinstance(result, BatchInferenceResult)
    assert result.batch_document_stems == batch
    assert result.successful_document_stems == batch
    assert result.classifier_spec == classifier_spec
    assert not result.failed

    # Verify W&B was initialized
    mock_wandb_init.assert_called_once_with(
        entity=test_config.wandb_entity,
        job_type="concept_inference",
        group=None,
        config={"classifier_spec": str(classifier_spec), "n_documents": len(batch)},
    )
    mock_get_aws_ssm_param.assert_called_once_with(
        "WANDB_API_KEY", aws_env=test_config.aws_env
    )

    # Verify that a batch inference artifact was created
    from prefect.client.orchestration import get_client

    async with get_client() as client:
        artifacts = await client.read_artifacts()
        batch_artifacts = [a for a in artifacts if a.key and "batch-inference" in a.key]
        assert len(batch_artifacts) > 0, (
            "Expected at least one batch-inference artifact to be created"
        )

        # Sort artifacts by creation time and get the most recent one (this test's artifact)
        batch_artifacts.sort(key=lambda x: x.created, reverse=True)
        artifact = batch_artifacts[0]  # Most recently created

        assert artifact.description is not None, "Artifact should have a description"
        assert hasattr(artifact, "data"), "Artifact should have data"
        assert snapshot == (artifact.data, artifact.description)

    # Verify that inference outputs were stored in S3 using async s3 client
    expected_key = f"{test_config.inference_document_target_prefix}{classifier_spec.wikibase_id}/{classifier_spec.classifier_id}/{batch[0]}.json"

    # Check that the S3 object exists
    response = await mock_s3_async_client.head_object(
        Bucket=test_config.cache_bucket, Key=expected_key
    )
    assert response["ContentLength"] > 0, (
        f"Expected S3 object {expected_key} to have content"
    )

    # Verify the content of the stored labels
    response = await mock_s3_async_client.get_object(
        Bucket=test_config.cache_bucket, Key=expected_key
    )
    jsonl_content = await response["Body"].read()
    jsonl_content_decoded = jsonl_content.decode("utf-8")

    # Parse JSONL format - each line is a JSON object
    lines = [
        line.strip()
        for line in jsonl_content_decoded.strip().split("\n")
        if line.strip()
    ]

    # Verify we have at least one label for successful processing
    assert len(lines) > 0, "Expected at least one labelled passage"

    # Verify each line is valid JSON
    for line in lines:
        json.loads(line)  # This will raise if invalid JSON


@pytest.mark.asyncio
async def test_inference_batch_of_documents_cpu__prefix_overrides(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_s3_async_client,
    mock_async_bucket_documents_v2,
    mock_prefect_s3_block,
):
    """Test that overridden source/target prefixes are read from and written to."""
    mock_wandb_init, mock_run, _ = mock_wandb
    test_config.local_classifier_dir = mock_classifiers_dir

    batch = [DocumentStem(Path(mock_async_bucket_documents_v2[0]).stem)]
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="6vxrmcuf",
        wandb_registry_version="v7",
    )
    config_json = JsonDict(
        {
            "cache_bucket": test_config.cache_bucket,
            "wandb_model_registry": test_config.wandb_model_registry,
            "wandb_entity": test_config.wandb_entity,
            "aws_env": test_config.aws_env.value,
            "local_classifier_dir": str(test_config.local_classifier_dir),
            "inference_document_source_prefix": "embeddings_input_v2/",
            "inference_document_target_prefix": "labelled_passages_v2/",
        }
    )

    # Should not raise any exceptions for successful processing
    inference_batch_of_documents_cpu.flow_run_name = (
        "test-inference-batch-of-documents-cpu-prefix-overrides"
    )
    with patch(
        "flows.inference.get_aws_ssm_param", return_value="retrieved-wandb-api-key"
    ):
        result_state = await inference_batch_of_documents_cpu(
            batch=batch,
            config_json=config_json,
            classifier_spec_json=JsonDict(classifier_spec.model_dump()),
            return_state=True,
        )

    result = await result_state.result()
    assert isinstance(result, BatchInferenceResult)
    assert not result.failed
    assert result.successful_document_stems == batch

    expected_key = (
        f"labelled_passages_v2/{classifier_spec.wikibase_id}/"
        + f"{classifier_spec.classifier_id}/{batch[0]}.json"
    )
    response = await mock_s3_async_client.head_object(
        Bucket=test_config.cache_bucket, Key=expected_key
    )
    assert response["ContentLength"] > 0

    response = await mock_s3_async_client.get_object(
        Bucket=test_config.cache_bucket, Key=expected_key
    )
    jsonl_content = await response["Body"].read()
    lines = [
        line.strip()
        for line in jsonl_content.decode("utf-8").split("\n")
        if line.strip()
    ]
    assert len(lines) == 1
    line = json.loads(lines[0])
    assert line["metadata"]["idx"] == 1
    assert line["metadata"]["etag"] == "da800315167ba5cd08d5cc2e6e06a0be"
    assert line["metadata"]["document_last_updated"] is not None


@pytest.mark.asyncio
async def test_inference_batch_of_documents_cpu_with_failures(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_async_bucket,
    mock_s3_async_client,
    snapshot,
    mock_prefect_s3_block,
):
    """Test batch processing with some document failures."""
    mock_wandb_init, mock_run, _ = mock_wandb
    test_config.local_classifier_dir = mock_classifiers_dir

    # Use non-existent document IDs to trigger failures
    batch = [DocumentStem("NonExistent.doc.1"), DocumentStem("AnotherMissing.doc.2")]
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="aaaa2222",
        wandb_registry_version="v8",
    )
    config_json = JsonDict(
        {
            "cache_bucket": test_config.cache_bucket,
            "wandb_model_registry": test_config.wandb_model_registry,
            "wandb_entity": test_config.wandb_entity,
            "aws_env": test_config.aws_env.value,
            "local_classifier_dir": str(test_config.local_classifier_dir),
        }
    )

    with patch(
        "flows.inference.get_aws_ssm_param", return_value="retrieved-wandb-api-key"
    ) as mock_get_aws_ssm_param:
        with pytest.raises(Fault) as exc_info:
            inference_batch_of_documents_cpu.flow_run_name = (
                "test-inference-batch-of-documents-cpu-with-failures"
            )
            inference_batch_of_documents_cpu.retry_delay_seconds = 0
            _ = await inference_batch_of_documents_cpu(
                batch=batch,
                config_json=config_json,
                classifier_spec_json=JsonDict(classifier_spec.model_dump()),
            )

    assert (
        exc_info.value.msg == "Failed to run inference on all documents in the batch."
    )
    assert isinstance(exc_info.value.data, BatchInferenceResult)
    # Initial attempt + configured retries
    assert mock_get_aws_ssm_param.call_count == (1 + INFERENCE_BATCH_RETRIES)
    mock_get_aws_ssm_param.assert_called_with(
        "WANDB_API_KEY", aws_env=test_config.aws_env
    )

    # Even with failures, an artifact should be created to track the failures
    from prefect.client.orchestration import get_client

    async with get_client() as client:
        artifacts = await client.read_artifacts()
        batch_artifacts = [a for a in artifacts if a.key and "batch-inference" in a.key]
        assert len(batch_artifacts) > 0, (
            "Expected artifact to be created even with failures"
        )

        # Sort artifacts by creation time and get the most recent one (this test's artifact)
        batch_artifacts.sort(key=lambda x: x.created, reverse=True)
        artifact = batch_artifacts[0]  # Most recently created

        assert artifact.description is not None, (
            "Failure artifact should have a description"
        )

        # Verify failure artifact data using snapshot
        assert snapshot == (artifact.data, artifact.description)

    # For failed documents, no S3 files should be created since the documents don't exist
    # The failure happens before store_labels is called
    # using async s3 client to check

    # Check that no labels were stored for the non-existent documents
    for doc_stem in batch:
        expected_key = f"{test_config.inference_document_target_prefix}{classifier_spec.wikibase_id}/{classifier_spec.wandb_registry_version}/{doc_stem}.json"
        with pytest.raises(ClientError) as exc_info:
            await mock_s3_async_client.head_object(
                Bucket=test_config.cache_bucket, Key=expected_key
            )
        assert exc_info.value.response["Error"]["Code"] == "404"


@pytest.mark.asyncio
async def test_inference_batch_of_documents_cpu_empty_batch(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_async_bucket,
    snapshot,
    mock_prefect_s3_block,
):
    """Test batch processing with empty batch."""
    mock_wandb_init, mock_run, _ = mock_wandb
    test_config.local_classifier_dir = mock_classifiers_dir

    batch: list[DocumentStem] = []
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="aaaa2222",
        wandb_registry_version="v12",
    )
    config_json = JsonDict(
        {
            "cache_bucket": test_config.cache_bucket,
            "wandb_model_registry": test_config.wandb_model_registry,
            "wandb_entity": test_config.wandb_entity,
            "aws_env": test_config.aws_env.value,
            "local_classifier_dir": str(test_config.local_classifier_dir),
        }
    )

    # Should complete successfully with empty batch
    inference_batch_of_documents_cpu.flow_run_name = (
        "test-inference-batch-of-documents-cpu-empty-batch"
    )
    with patch(
        "flows.inference.get_aws_ssm_param", return_value="retrieved-wandb-api-key"
    ) as mock_get_aws_ssm_param:
        _ = await inference_batch_of_documents_cpu(
            batch=batch,
            config_json=config_json,
            classifier_spec_json=JsonDict(classifier_spec.model_dump()),
        )

    # Verify W&B was still initialized
    mock_wandb_init.assert_called_once()
    mock_get_aws_ssm_param.assert_called_once_with(
        "WANDB_API_KEY", aws_env=test_config.aws_env
    )

    # Verify artifact creation even for empty batch
    from prefect.client.orchestration import get_client

    async with get_client() as client:
        artifacts = await client.read_artifacts()
        batch_artifacts = [a for a in artifacts if a.key and "batch-inference" in a.key]
        assert len(batch_artifacts) > 0, (
            "Expected artifact to be created even for empty batch"
        )

        # Sort artifacts by creation time and get the most recent one (this test's artifact)
        batch_artifacts.sort(key=lambda x: x.created, reverse=True)
        artifact = batch_artifacts[0]  # Most recently created

        # Verify empty batch artifact data using snapshot
        assert snapshot == (artifact.data, artifact.description)

    # For empty batch, no S3 files should be created since there are no documents to process
    # Since batch is empty, we don't need to check any specific files - there should be none created


@pytest.mark.asyncio
async def test__inference_batch_of_documents(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_async_bucket_documents,
    mock_prefect_s3_block,
):
    """Test the inner _inference_batch_of_documents function with mocked flow context."""
    mock_wandb_init, mock_run, _ = mock_wandb
    test_config.local_classifier_dir = mock_classifiers_dir

    # Prepare test data - use only the PDF document which has languages field
    batch = [
        DocumentStem(Path(mock_async_bucket_documents[0]).stem)
    ]  # PDF.document.0.1 has languages
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="aaaa2222",
        wandb_registry_version="v7",
    )
    config_json = JsonDict(
        {
            "cache_bucket": test_config.cache_bucket,
            "wandb_model_registry": test_config.wandb_model_registry,
            "wandb_entity": test_config.wandb_entity,
            "aws_env": test_config.aws_env.value,
            "local_classifier_dir": str(test_config.local_classifier_dir),
        }
    )

    # Still needed since there's an inner function that uses this.
    mock_flow_run = MagicMock()
    mock_flow_run.name = "test-flow-run"
    mock_context = MagicMock(spec=FlowRunContext)
    mock_context.flow_run = mock_flow_run

    with (
        patch("flows.inference.get_run_context", return_value=mock_context),
        patch(
            "flows.inference.get_aws_ssm_param", return_value="retrieved-wandb-api-key"
        ),
    ):
        # Should not raise any exceptions for successful processing
        result = await _inference_batch_of_documents(
            batch=batch,
            config_json=config_json,
            classifier_spec_json=JsonDict(classifier_spec.model_dump()),
        )

    assert isinstance(result, BatchInferenceResult)
    assert result.batch_document_stems == batch
    assert result.successful_document_stems == batch
    assert result.classifier_spec == classifier_spec
    assert result.failed is False, "All documents succeeded, so failed should be False"
    assert result.failed_document_stems == []
    assert len(result.batch_document_stems) == 1

    # Verify W&B was initialized
    mock_wandb_init.assert_called_once_with(
        entity=test_config.wandb_entity,
        job_type="concept_inference",
        group=None,
        config={"classifier_spec": str(classifier_spec), "n_documents": len(batch)},
    )

    # Test partial success
    batch = [
        DocumentStem(Path(mock_async_bucket_documents[0]).stem),  # Real document
        DocumentStem("NonExistent.doc.1"),  # Will fail
    ]

    with (
        patch("flows.inference.get_run_context", return_value=mock_context),
        patch(
            "flows.inference.get_aws_ssm_param", return_value="retrieved-wandb-api-key"
        ) as mock_get_aws_ssm_param,
    ):
        result_partial = await _inference_batch_of_documents(
            batch=batch,
            config_json=config_json,
            classifier_spec_json=JsonDict(classifier_spec.model_dump()),
        )

        assert isinstance(result_partial, BatchInferenceResult)
        assert result_partial.batch_document_stems == batch
        assert len(result_partial.successful_document_stems) == 1
        assert result_partial.failed is False  # Not failed because some succeeded
        assert len(result_partial.failed_document_stems) > 0
    mock_get_aws_ssm_param.assert_called_once_with(
        "WANDB_API_KEY", aws_env=test_config.aws_env
    )


def test_batch_inference_result_failed_property():
    """Test BatchInferenceResult.failed property."""
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="aaaa2222",
        wandb_registry_version="v7",
    )

    doc1 = DocumentStem("TEST.doc.1.1")
    doc2 = DocumentStem("TEST.doc.1.2")

    # Empty batch - not failed
    result_empty = BatchInferenceResult(
        batch_document_stems=[],
        successful_document_stems=[],
        classifier_spec=classifier_spec,
        failed=False,
    )
    assert result_empty.failed is False

    # All successful - not failed
    result_all_success = BatchInferenceResult(
        batch_document_stems=[doc1, doc2],
        successful_document_stems=[doc1, doc2],
        classifier_spec=classifier_spec,
        failed=False,
    )
    assert result_all_success.failed is False

    # Partial success - not failed (some succeeded)
    result_partial = BatchInferenceResult(
        batch_document_stems=[doc1, doc2],
        successful_document_stems=[doc1],
        failed_document_stems=[doc2],
        classifier_spec=classifier_spec,
        failed=False,
    )
    assert result_partial.failed is False

    # All failed - is failed
    result_all_failed = BatchInferenceResult(
        batch_document_stems=[doc1, doc2],
        successful_document_stems=[],
        failed_document_stems=[doc1, doc2],
        classifier_spec=classifier_spec,
        failed=True,
    )
    assert result_all_failed.failed is True

    # All noops - not failed
    result_all_noops = BatchInferenceResult(
        batch_document_stems=[doc1, doc2],
        successful_document_stems=[],
        skipped_document_stems=[doc1, doc2],
        classifier_spec=classifier_spec,
        failed=False,
    )
    assert result_all_noops.failed is False


@pytest.mark.parametrize(
    "success_count, runnable_count, failures_count, expected",
    [
        (0, 0, 0, False),  # all noops / empty batch
        (0, 3, 0, True),  # all runnable docs failed at inference/storage
        (0, 0, 3, True),  # all docs failed to load
        (0, 2, 1, True),  # mix of runnable and load failures, none succeeded
        (1, 3, 0, False),  # partial success
        (3, 3, 0, False),  # all succeeded
    ],
)
def test_is_total_batch_failure(
    success_count, runnable_count, failures_count, expected
):
    assert (
        is_total_batch_failure(success_count, runnable_count, failures_count)
        is expected
    )


def test_batch_inference_result_fields():
    """Test BatchInferenceResult stores all outcome fields correctly."""
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="aaaa2222",
        wandb_registry_version="v7",
    )

    doc1 = DocumentStem("TEST.doc.1.1")
    doc2 = DocumentStem("TEST.doc.1.2")
    doc3 = DocumentStem("TEST.doc.1.3")

    result = BatchInferenceResult(
        batch_document_stems=[doc1, doc2, doc3],
        successful_document_stems=[doc1],
        skipped_document_stems=[doc2],
        failed_document_stems=[doc3],
        classifier_spec=classifier_spec,
        failed=False,
    )
    assert result.successful_document_stems == [doc1]
    assert result.skipped_document_stems == [doc2]
    assert result.failed_document_stems == [doc3]
    assert len(result.batch_document_stems) == 3
    assert not result.failed


def test_jsonl_serialization_roundtrip():
    """Test that JSONL serialization and deserialization works correctly."""
    test_passages = [
        LabelledPassage(
            id="passage1",
            text="This is the first test passage",
            spans=[
                Span(
                    text="This is the first test passage",
                    start_index=17,
                    end_index=21,
                    concept_id="Q123",
                    labellers=["test_labeller"],
                    timestamps=["2023-01-01T00:00:00"],
                    id="span1",
                    labelled_text="test",
                )
            ],
            metadata={"source": "test"},
        ),
        LabelledPassage(
            id="passage2",
            text="This is the second test passage",
            spans=[],
            metadata={"source": "test"},
        ),
    ]

    with tempfile.NamedTemporaryFile(mode="w+", suffix=".jsonl", delete=False) as f:
        try:
            jsonl_string = serialise_pydantic_list_as_jsonl(test_passages)
            serialized_data = BytesIO(jsonl_string.encode("utf-8"))
            f.write(serialized_data.read().decode("utf-8"))
            f.flush()

            with open(f.name, "r") as read_file:
                content = read_file.read()

            deserialized_passages = deserialise_pydantic_list_from_jsonl(
                content, LabelledPassage
            )

            assert deserialized_passages == test_passages
        finally:
            # Clean up
            os.unlink(f.name)


def test_original_format_fallback():
    """Test that the original serialization format can be deserialized correctly."""
    # Create test data
    test_passages = [
        LabelledPassage(
            id="passage1",
            text="This is the first test passage",
            spans=[
                Span(
                    text="This is the first test passage",
                    start_index=17,
                    end_index=21,
                    concept_id="Q123",
                    labellers=["test_labeller"],
                    timestamps=["2023-01-01T00:00:00"],
                    id="span1",
                    labelled_text="test",
                )
            ],
            metadata={"source": "test"},
        ),
        LabelledPassage(
            id="passage2",
            text="This is the second test passage",
            spans=[],
            metadata={"source": "test"},
        ),
    ]

    def original_serialise_labels(labels: list[LabelledPassage]) -> BytesIO:
        data = [label.model_dump_json() for label in labels]
        return BytesIO(json.dumps(data).encode("utf-8"))

    with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as f:
        try:
            serialized_data = original_serialise_labels(test_passages)
            f.write(serialized_data.read().decode("utf-8"))
            f.flush()

            with open(f.name, "r") as read_file:
                content = read_file.read()

            # This should trigger the fallback logic automatically
            deserialized_passages = deserialise_pydantic_list_with_fallback(
                content, LabelledPassage
            )

            assert deserialized_passages == test_passages
        finally:
            # Clean up
            os.unlink(f.name)


def test_document_passages(
    parser_output_pdf,
    parser_output_html_converted_to_pdf,
) -> None:
    """Test that the document_passages function works correctly."""

    passages = list(document_passages(parser_output_pdf))
    assert parser_output_pdf.pdf_data is not None
    assert len(passages) == len(parser_output_pdf.pdf_data.text_blocks)

    passages = list(document_passages(parser_output_html_converted_to_pdf))
    assert parser_output_html_converted_to_pdf.pdf_data is not None
    assert len(passages) == len(
        parser_output_html_converted_to_pdf.pdf_data.text_blocks
    )


@pytest.mark.parametrize(
    ("dont_run_on", "removed"),
    [
        (None, ["Sabin.document.2524.placeholder"]),
        ([], ["Sabin.document.2524.placeholder"]),
        (
            ["gef"],
            ["GEF.document.787.n0000.json", "Sabin.document.2524.placeholder"],
        ),
        (
            ["cpr", "sabin"],
            [
                "Sabin.document.9869.10352.json",
                "CPR.document.i00003835.n0000.json",
                "Sabin.document.2524.placeholder",
            ],
        ),
        (
            DontRunOnEnum.__members__.keys(),
            [
                "GCF.document.FP181_24530.13164.json",
                "CCLW.document.i00000300.n0000.json",
                "GEF.document.787.n0000.json",
                "AF.document.AFRDG00005.n0000.json",
                "CIF.document.XCTFMB030A.n0000_translated_en.json",
                "OEP.document.i00000231.n0000.json",
                "Sabin.document.9869.10352.json",
                "CPR.document.i00003835.n0000.json",
                "Sabin.document.2524.placeholder",
                "UNCDB.document.1.1",
                "UNCDB.document.2.2.json",
            ],
        ),
    ],
)
def test_filter_document_batch(dont_run_on, removed):
    file_stems = [
        "GCF.document.FP181_24530.13164.json",
        "CCLW.document.i00000300.n0000.json",
        "GEF.document.787.n0000.json",
        "AF.document.AFRDG00005.n0000.json",
        "CIF.document.XCTFMB030A.n0000_translated_en.json",
        "OEP.document.i00000231.n0000.json",
        "Sabin.document.9869.10352.json",
        "CPR.document.i00003835.n0000.json",
        "Sabin.document.2524.placeholder",
        "UNCDB.document.1.1",
        "UNCDB.document.2.2.json",
    ]
    accepted = [f for f in file_stems if f not in removed]

    filter_result = filter_document_batch(
        file_stems=file_stems,
        spec=ClassifierSpec(
            wikibase_id=WikibaseID("Q788"),
            classifier_id="bvaw9xxm",
            wandb_registry_version="v13",
            dont_run_on=dont_run_on,
        ),
    )
    assert filter_result.removed == removed
    assert filter_result.accepted == accepted


def test_log_client_error():
    error = ClientError(
        error_response={  # pyright: ignore
            "Error": {
                "Code": "RequestTimeTooSkewed",
                "Message": "The difference between the request time and the current time is too large.",
                "RequestTime": "20250922T154936Z",
                "ServerTime": "2025-09-22T16:09:37Z",
                "MaxAllowedSkewMilliseconds": "900000",
            },
        },
        operation_name="GetObject",
    )

    extra_context = parse_client_error_details(error)
    assert extra_context
    assert "Request-Server time discrepancy" in extra_context
    assert "skew.seconds=1201" in extra_context


def test_validate_spans_missing_timestamps():
    spans = [
        Span(
            text="test text",
            start_index=0,
            end_index=4,
            labellers=["test_labeller"],
            timestamps=[],
        )
    ]
    with pytest.raises(ValueError, match="Found 1 span\\(s\\) with missing timestamps"):
        _validate_spans(spans)


def test_validate_spans_missing_labellers():
    mock_span = MagicMock(spec=Span)
    mock_span.timestamps = [datetime.now()]
    mock_span.labellers = []
    with pytest.raises(ValueError, match="Found 1 span\\(s\\) with missing labellers"):
        _validate_spans([mock_span])


def test_validate_spans_mismatched_lengths():
    mock_span = MagicMock(spec=Span)
    mock_span.timestamps = [datetime.now()]
    mock_span.labellers = ["labeller1", "labeller2"]
    with pytest.raises(
        ValueError,
        match="Found 1 span\\(s\\) with mismatched timestamp/labeller lengths",
    ):
        _validate_spans([mock_span])


def test_validate_spans_valid():
    spans = [
        Span(
            text="test text",
            start_index=0,
            end_index=4,
            labellers=["labeller1"],
            timestamps=[datetime.now()],
        )
    ]
    _validate_spans(spans)  # Should not raise


@pytest.mark.asyncio
async def test_store_metadata(
    test_config,
    mock_async_bucket,
    mock_s3_async_client,
    snapshot,
):
    """Test that store_metadata correctly builds S3 URI and stores metadata."""
    mock_tags = ["tag:value1", "sha:abc123", "branch:main"]
    mock_run_output_id = "2025-01-15T10:30-test-flow-run"

    # Create a real FlowRun object with proper data
    flow_run = FlowRun(
        id=uuid.UUID("0199bef8-7e41-7afc-9b4c-d3abd406be84"),
        flow_id=uuid.UUID("b213352f-3214-48e3-8f5d-ec19959cb28e"),
        name="test-flow-run",
        state=Running(),
        tags=mock_tags,
    )

    mock_context = MagicMock(spec=FlowRunContext)
    mock_context.flow_run = flow_run

    classifier_specs = [
        ClassifierSpec(
            concept_id=ConceptID("xyz78abc"),
            wikibase_id=WikibaseID("Q788"),
            classifier_id="abcd2345",
            wandb_registry_version="v1",
        )
    ]

    # Mock only the Prefect context, let moto handle S3
    with (
        patch("flows.inference.get_run_context", return_value=mock_context),
        patch(
            "flows.inference.build_run_output_identifier",
            return_value=mock_run_output_id,
        ),
    ):
        await store_metadata(
            config=test_config,
            classifier_specs=classifier_specs,
            run_output_identifier=mock_run_output_id,
        )

    expected_key = os.path.join(
        test_config.inference_document_target_prefix,
        mock_run_output_id,
        "metadata.json",
    )

    response = await mock_s3_async_client.head_object(
        Bucket=test_config.cache_bucket, Key=expected_key
    )
    assert response["ContentLength"] > 0, (
        f"Expected S3 object {expected_key} to have content"
    )

    response = await mock_s3_async_client.get_object(
        Bucket=test_config.cache_bucket, Key=expected_key
    )
    metadata_content = await response["Body"].read()
    metadata_dict = json.loads(metadata_content.decode("utf-8"))

    metadata = Metadata.model_validate(metadata_dict)
    assert metadata == snapshot


@pytest.mark.asyncio
async def test_store_inference_result(
    test_config,
    mock_async_bucket,
    mock_s3_async_client,
    snapshot,
):
    """Test that store_inference_result correctly builds S3 URI and stores results."""
    mock_run_output_id = "2025-01-15T10:30-test-flow-run"
    start_time = datetime(2025, 1, 15, 10, 30, 0, tzinfo=timezone.utc)

    # Create a real FlowRun object with proper data
    flow_run = FlowRun(
        id=uuid.UUID("0199bef8-7e41-7afc-9b4c-d3abd406be84"),
        flow_id=uuid.UUID("b213352f-3214-48e3-8f5d-ec19959cb28e"),
        name="test-flow-run",
        start_time=start_time,
        state=Running(),
    )

    mock_context = MagicMock(spec=FlowRunContext)
    mock_context.flow_run = flow_run

    # Mock only the Prefect context, let moto handle S3
    with (
        patch("flows.inference.get_run_context", return_value=mock_context),
        patch(
            "flows.inference.build_run_output_identifier",
            return_value=mock_run_output_id,
        ),
    ):
        await store_inference_result(
            config=test_config,
            successful_document_stems=set([DocumentStem("TEST.DOC.1.1")]),
            run_output_identifier=mock_run_output_id,
        )

    expected_key = os.path.join(
        test_config.inference_document_target_prefix,
        mock_run_output_id,
        "results.json",
    )

    response = await mock_s3_async_client.head_object(
        Bucket=test_config.cache_bucket, Key=expected_key
    )
    assert response["ContentLength"] > 0, (
        f"Expected S3 object {expected_key} to have content"
    )

    response = await mock_s3_async_client.get_object(
        Bucket=test_config.cache_bucket, Key=expected_key
    )
    result_content = await response["Body"].read()
    result_dict = json.loads(result_content.decode("utf-8"))

    assert result_dict == snapshot


def test_did_inference_fail() -> None:
    """Test the did_inference_fail function."""

    q100_classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q100"),
        classifier_id=ClassifierID("aaaa2222"),
        wandb_registry_version="v1",
    )
    q101_classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q101"),
        classifier_id=ClassifierID("bbbb2222"),
        wandb_registry_version="v1",
    )

    # No batch results or requested documents
    batch_inference_results: list[BatchInferenceResult] = []
    requested_document_stems: set[DocumentStem] = set()
    successful_document_stems: set[DocumentStem] = set()

    inference_run_failed: bool = did_inference_fail(
        batch_inference_results=batch_inference_results,
        requested_document_stems=requested_document_stems,
        successful_document_stems=successful_document_stems,
    )
    assert inference_run_failed is True

    # No batch results but documents were requested
    batch_inference_results = []
    requested_document_stems = {DocumentStem("TEST.executive.1.1")}
    successful_document_stems = set()

    inference_run_failed = did_inference_fail(
        batch_inference_results=batch_inference_results,
        requested_document_stems=requested_document_stems,
        successful_document_stems=successful_document_stems,
    )
    assert inference_run_failed is True

    # No successes in any batches
    batch_inference_results = [
        BatchInferenceResult(
            batch_document_stems=[DocumentStem("TEST.executive.1.1")],
            successful_document_stems=[],
            classifier_spec=q100_classifier_spec,
            failed=True,
        ),
        BatchInferenceResult(
            batch_document_stems=[DocumentStem("TEST.executive.1.1")],
            successful_document_stems=[],
            classifier_spec=q101_classifier_spec,
            failed=True,
        ),
    ]
    requested_document_stems = {DocumentStem("TEST.executive.1.1")}
    successful_document_stems = set()

    inference_run_failed = did_inference_fail(
        batch_inference_results=batch_inference_results,
        requested_document_stems=requested_document_stems,
        successful_document_stems=successful_document_stems,
    )
    assert inference_run_failed is True

    # Success in only some batches
    batch_inference_results = [
        BatchInferenceResult(
            batch_document_stems=[DocumentStem("TEST.executive.1.1")],
            successful_document_stems=[DocumentStem("TEST.executive.1.1")],
            classifier_spec=q100_classifier_spec,
            failed=False,
        ),
        BatchInferenceResult(
            batch_document_stems=[DocumentStem("TEST.executive.1.1")],
            successful_document_stems=[],  # No success
            classifier_spec=q100_classifier_spec,
            failed=True,
        ),
    ]
    requested_document_stems = {DocumentStem("TEST.executive.1.1")}
    successful_document_stems = set()

    inference_run_failed = did_inference_fail(
        batch_inference_results=batch_inference_results,
        requested_document_stems=requested_document_stems,
        successful_document_stems=successful_document_stems,
    )
    assert inference_run_failed is True

    # Only some documents successful in all batches
    batch_inference_results = [
        BatchInferenceResult(
            batch_document_stems=[
                DocumentStem("TEST.executive.1.1"),
                DocumentStem("TEST.executive.1.2"),
            ],
            successful_document_stems=[
                DocumentStem("TEST.executive.1.1"),
                DocumentStem("TEST.executive.1.2"),
            ],
            classifier_spec=q100_classifier_spec,
            failed=False,
        ),
        BatchInferenceResult(
            batch_document_stems=[
                DocumentStem("TEST.executive.1.1"),
                DocumentStem("TEST.executive.1.2"),
            ],
            successful_document_stems=[
                DocumentStem("TEST.executive.1.1")
            ],  # No success for TEST.executive.1.2
            classifier_spec=q101_classifier_spec,
            failed=False,
        ),
    ]
    requested_document_stems = {
        DocumentStem("TEST.executive.1.1"),
        DocumentStem("TEST.executive.1.2"),
    }
    successful_document_stems = {DocumentStem("TEST.executive.1.1")}

    inference_run_failed = did_inference_fail(
        batch_inference_results=batch_inference_results,
        requested_document_stems=requested_document_stems,
        successful_document_stems=successful_document_stems,
    )
    assert inference_run_failed is True

    # Success across all batches
    batch_inference_results = [
        BatchInferenceResult(
            batch_document_stems=[DocumentStem("TEST.executive.1.1")],
            successful_document_stems=[DocumentStem("TEST.executive.1.1")],
            classifier_spec=q100_classifier_spec,
            failed=False,
        ),
        BatchInferenceResult(
            batch_document_stems=[DocumentStem("TEST.executive.1.1")],
            successful_document_stems=[DocumentStem("TEST.executive.1.1")],
            classifier_spec=q100_classifier_spec,
            failed=False,
        ),
    ]
    requested_document_stems = {DocumentStem("TEST.executive.1.1")}
    successful_document_stems = {DocumentStem("TEST.executive.1.1")}

    inference_run_failed = did_inference_fail(
        batch_inference_results=batch_inference_results,
        requested_document_stems=requested_document_stems,
        successful_document_stems=successful_document_stems,
    )
    assert inference_run_failed is False


def test_gather_document_stems() -> None:
    """Test the gather_document_stems function."""

    # Setup: 5 documents, 2 classifiers, 2 batches
    requested_document_stems = [
        DocumentStem("TEST.executive.1.1"),
        DocumentStem("TEST.executive.2.2"),
        DocumentStem("TEST.executive.3.3"),
        DocumentStem("TEST.executive.4.4"),
        DocumentStem("TEST.executive.5.5"),
    ]

    q100_classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q100"),
        classifier_id="aaaa2222",
        wandb_registry_version="v1",
    )

    q101_classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q101"),
        classifier_id="bbbb3333",
        wandb_registry_version="v1",
    )

    parameterised_batches = [
        ParameterisedFlow(
            fn=inference_batch_of_documents_cpu,
            params={
                "batch": requested_document_stems,
                "config_json": {},
                "classifier_spec_json": q100_classifier_spec.model_dump(),
            },
        ),
        ParameterisedFlow(
            fn=inference_batch_of_documents_cpu,
            params={
                "batch": requested_document_stems,
                "config_json": {},
                "classifier_spec_json": q101_classifier_spec.model_dump(),
            },
        ),
    ]

    # No results from any batches
    successful_document_stems, failed_document_stems, noop_stems = (
        gather_document_stems(
            parameterised_batches=parameterised_batches,
            requested_document_stems=set(requested_document_stems),
            batch_inference_results=[],  # No results
        )
    )
    assert successful_document_stems == set(), "No results should return an empty set"
    assert failed_document_stems == set(requested_document_stems)
    assert noop_stems == set()

    # No documents successful for any batches
    all_failed_batch_1 = BatchInferenceResult(
        batch_document_stems=requested_document_stems,
        successful_document_stems=[],
        failed_document_stems=requested_document_stems,
        classifier_spec=q100_classifier_spec,
        failed=True,
    )
    all_failed_batch_2 = BatchInferenceResult(
        batch_document_stems=requested_document_stems,
        successful_document_stems=[],
        failed_document_stems=requested_document_stems,
        classifier_spec=q101_classifier_spec,
        failed=True,
    )
    successful_document_stems, failed_document_stems, noop_stems = (
        gather_document_stems(
            parameterised_batches=parameterised_batches,
            requested_document_stems=set(requested_document_stems),
            batch_inference_results=[all_failed_batch_1, all_failed_batch_2],
        )
    )
    assert successful_document_stems == set(), (
        "All failures should return no successful documents"
    )
    assert len(failed_document_stems) == len(requested_document_stems)
    assert noop_stems == set()

    # Only some batch results — q100 has no result (crashed), q101 succeeded
    q101_batch_success = BatchInferenceResult(
        batch_document_stems=requested_document_stems,
        successful_document_stems=requested_document_stems,
        classifier_spec=q101_classifier_spec,
        failed=False,
    )
    successful_document_stems, failed_document_stems, noop_stems = (
        gather_document_stems(
            parameterised_batches=parameterised_batches,
            requested_document_stems=set(requested_document_stems),
            batch_inference_results=[q101_batch_success],  # No results for q100
        )
    )
    assert successful_document_stems == set(), (
        "Missing batch results should count as failures"
    )
    assert len(failed_document_stems) == len(requested_document_stems)
    assert noop_stems == set()

    # Not all documents successful for all batches
    q100_batch_success = BatchInferenceResult(
        batch_document_stems=requested_document_stems,
        successful_document_stems=requested_document_stems,
        classifier_spec=q100_classifier_spec,
        failed=False,
    )
    q101_batch_partial_success = BatchInferenceResult(
        batch_document_stems=requested_document_stems,
        successful_document_stems=requested_document_stems[1:],
        failed_document_stems=requested_document_stems[:1],
        classifier_spec=q101_classifier_spec,
        failed=False,
    )
    successful_document_stems, failed_document_stems, noop_stems = (
        gather_document_stems(
            parameterised_batches=parameterised_batches,
            requested_document_stems=set(requested_document_stems),
            batch_inference_results=[q100_batch_success, q101_batch_partial_success],
        )
    )
    assert successful_document_stems == set(requested_document_stems[1:]), (
        "Only documents that succeeded for all classifiers should be marked as successful"
    )
    assert failed_document_stems == set(requested_document_stems[:1])
    assert noop_stems == set()

    # All documents successful for all batches
    q100_batch_success = BatchInferenceResult(
        batch_document_stems=requested_document_stems,
        successful_document_stems=requested_document_stems,
        classifier_spec=q100_classifier_spec,
        failed=False,
    )
    successful_document_stems, failed_document_stems, noop_stems = (
        gather_document_stems(
            parameterised_batches=parameterised_batches,
            requested_document_stems=set(requested_document_stems),
            batch_inference_results=[q100_batch_success, q101_batch_success],
        )
    )
    assert successful_document_stems == set(requested_document_stems), (
        "Only documents that succeeded for all classifiers should be marked as successful"
    )
    assert failed_document_stems == set()
    assert noop_stems == set()

    # Some documents are noops, rest succeed
    noop_doc = requested_document_stems[0]
    runnable_docs = requested_document_stems[1:]
    q100_batch_with_noops = BatchInferenceResult(
        batch_document_stems=requested_document_stems,
        successful_document_stems=runnable_docs,
        skipped_document_stems=[noop_doc],
        classifier_spec=q100_classifier_spec,
        failed=False,
    )
    q101_batch_with_noops = BatchInferenceResult(
        batch_document_stems=requested_document_stems,
        successful_document_stems=runnable_docs,
        skipped_document_stems=[noop_doc],
        classifier_spec=q101_classifier_spec,
        failed=False,
    )
    successful_document_stems, failed_document_stems, noop_stems = (
        gather_document_stems(
            parameterised_batches=parameterised_batches,
            requested_document_stems=set(requested_document_stems),
            batch_inference_results=[q100_batch_with_noops, q101_batch_with_noops],
        )
    )
    assert successful_document_stems == set(runnable_docs), (
        "Noop documents should not appear in successful stems"
    )
    assert failed_document_stems == set()
    assert noop_stems == {noop_doc}


def test_process_single_document_inference():
    doc_stem = DocumentStem("test_doc")
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q123"),
        classifier_id=ClassifierID("testabcd"),
        wandb_registry_version="v1",
    )
    success_result = SingleDocumentInferenceResult(
        document=None,
        labelled_passages=[],
        document_etag="abbaabba",
        document_last_modified=datetime(2025, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
        document_stem=doc_stem,
        classifier_spec=classifier_spec,
    )

    results: list[
        tuple[DocumentStem, Exception | SingleDocumentInferenceResult] | BaseException
    ] = [
        (doc_stem, success_result),  # success
        (doc_stem, ValueError("test error")),  # failure
        RuntimeError("unknown error"),  # unknown failure
    ]

    successes, failures, unknown_failures = process_single_document_inference(results)
    assert (len(successes), len(failures), len(unknown_failures)) == (1, 1, 1)


@pytest.mark.asyncio
async def test_filter_existing_inference_results_no_existing_results(
    mock_async_bucket,
    mock_s3_async_client,
    test_config,
) -> None:
    """
    Test that documents are processed when no inference results exist.

    When a document has no existing inference results, it should be marked
    for processing regardless of the source document's timestamp.
    """
    document_stem = DocumentStem("CCLW.executive.1.1")
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q123"),
        classifier_id=ClassifierID("testabcd"),
        wandb_registry_version="v1",
    )
    source_key = f"{test_config.inference_document_source_prefix}{document_stem}.json"

    # Create source document
    await mock_s3_async_client.put_object(
        Bucket=test_config.cache_bucket,
        Key=source_key,
        Body=b'{"test": "data"}',
    )

    result = await filter_existing_inference_results(
        config=test_config,
        classifier_spec=classifier_spec,
        filter_result=FilterResult(accepted=[document_stem], removed=[]),
        text_extraction_dates=await list_bucket_file_stems(test_config),
        s3_client=mock_s3_async_client,
    )

    assert result == ([document_stem], set(), 0)


@pytest.mark.asyncio
async def test_filter_existing_inference_results_up_to_date(
    mock_async_bucket,
    mock_s3_async_client,
    test_config,
) -> None:
    """
    Test that documents are skipped when inference results are up-to-date.

    When inference results exist and are newer than the source document,
    the document should be skipped from processing.
    """
    document_stem = DocumentStem("CCLW.executive.1.1")
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q123"),
        classifier_id=ClassifierID("testabcd"),
        wandb_registry_version="v1",
    )
    source_key = f"{test_config.inference_document_source_prefix}{document_stem}.json"
    result_key = (
        f"{test_config.inference_document_target_prefix}{classifier_spec.wikibase_id}/"
        f"{classifier_spec.classifier_id}/{document_stem}.json"
    )

    # Create source document first
    await mock_s3_async_client.put_object(
        Bucket=test_config.cache_bucket,
        Key=source_key,
        Body=b'{"test": "data"}',
    )

    # Create inference result after source (result is newer, so up-to-date)
    await mock_s3_async_client.put_object(
        Bucket=test_config.cache_bucket,
        Key=result_key,
        Body=b'{"test": "data"}',
    )

    result = await filter_existing_inference_results(
        config=test_config,
        classifier_spec=classifier_spec,
        filter_result=FilterResult(accepted=[document_stem], removed=[]),
        text_extraction_dates=await list_bucket_file_stems(test_config),
        s3_client=mock_s3_async_client,
    )

    assert result == ([], {document_stem}, 1)


@pytest.mark.asyncio
async def test_filter_existing_inference_results_out_of_date(
    mock_async_bucket,
    mock_s3_async_client,
    test_config,
) -> None:
    """
    Test that documents are reprocessed when inference results are out-of-date.

    When the source document is newer than existing inference results,
    the document should be marked for reprocessing.
    """
    document_stem = DocumentStem("CCLW.executive.1.1")
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q123"),
        classifier_id=ClassifierID("testabcd"),
        wandb_registry_version="v1",
    )
    source_key = f"{test_config.inference_document_source_prefix}{document_stem}.json"
    result_key = (
        f"{test_config.inference_document_target_prefix}{classifier_spec.wikibase_id}/"
        f"{classifier_spec.classifier_id}/{document_stem}.json"
    )

    # Create inference result first (older)
    await mock_s3_async_client.put_object(
        Bucket=test_config.cache_bucket,
        Key=result_key,
        Body=b'{"test": "data"}',
    )

    # Wait to ensure timestamp difference, then create source document (newer)
    time.sleep(2)
    await mock_s3_async_client.put_object(
        Bucket=test_config.cache_bucket,
        Key=source_key,
        Body=b'{"test": "data"}',
    )

    result = await filter_existing_inference_results(
        config=test_config,
        classifier_spec=classifier_spec,
        filter_result=FilterResult(accepted=[document_stem], removed=[]),
        text_extraction_dates=await list_bucket_file_stems(test_config),
        s3_client=mock_s3_async_client,
    )

    assert result == ([document_stem], set(), 1)


@pytest.mark.asyncio
async def test_filter_existing_inference_results_missing_source_date(
    mock_async_bucket,
    mock_s3_async_client,
    test_config,
) -> None:
    """Test that documents are reprocessed when the source date is unknown."""
    document_stem = DocumentStem("CCLW.executive.1.1")
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q123"),
        classifier_id=ClassifierID("testabcd"),
        wandb_registry_version="v1",
    )
    result_key = (
        f"{test_config.inference_document_target_prefix}{classifier_spec.wikibase_id}/"
        f"{classifier_spec.classifier_id}/{document_stem}.json"
    )

    await mock_s3_async_client.put_object(
        Bucket=test_config.cache_bucket,
        Key=result_key,
        Body=b'{"test": "data"}',
    )

    result = await filter_existing_inference_results(
        config=test_config,
        classifier_spec=classifier_spec,
        filter_result=FilterResult(accepted=[document_stem], removed=[]),
        text_extraction_dates={},
        s3_client=mock_s3_async_client,
    )

    assert result == ([document_stem], set(), 1)


@pytest.mark.asyncio
async def test_get_existing_inference_results_empty(
    test_config,
    mock_async_bucket,
    mock_s3_async_client,
):
    # A randomly generated, brand new classifier spec.
    classifier_id = Identifier.generate(
        "".join(
            random.choices(
                string.ascii_letters + string.digits,
                k=16,
            )
        )
    )

    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q999"),
        classifier_id=classifier_id,
        wandb_registry_version="v1",
    )

    existing = await get_existing_inference_results(
        config=test_config,
        classifier_spec=classifier_spec,
        s3_client=mock_s3_async_client,
    )

    assert existing == dict()


@pytest.mark.asyncio
async def test_get_existing_inference_results_with_results(
    test_config,
    mock_async_bucket,
    mock_s3_async_client,
):
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="testabcd",
        wandb_registry_version="v1",
    )

    # Create some fake result files in S3
    documents = [
        DocumentStem("TEST.doc.1.1"),
        DocumentStem("TEST.doc.2.2"),
        DocumentStem("TEST.doc.3.3"),
    ]

    for doc in documents:
        key = f"{test_config.inference_document_target_prefix}{classifier_spec.wikibase_id}/{classifier_spec.classifier_id}/{doc}.json"
        await mock_s3_async_client.put_object(
            Bucket=test_config.cache_bucket,
            Key=key,
            Body=b'{"test": "data"}',
        )

    existing = await get_existing_inference_results(
        config=test_config,
        classifier_spec=classifier_spec,
        s3_client=mock_s3_async_client,
    )

    assert set(existing.keys()) == set(documents)
    assert all([isinstance(i, datetime) for i in existing.values()])


@pytest.mark.asyncio
async def test_get_existing_inference_results_different_classifiers(
    test_config, mock_async_bucket, mock_s3_async_client
):
    classifier_spec_1 = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="aaaabbbb",
        wandb_registry_version="v1",
    )
    classifier_spec_2 = ClassifierSpec(
        wikibase_id=WikibaseID("Q789"),
        classifier_id="ccccdddd",
        wandb_registry_version="v1",
    )

    # Create results for classifier 1
    doc1 = DocumentStem("TEST.doc.1.1")
    key1 = f"{test_config.inference_document_target_prefix}{classifier_spec_1.wikibase_id}/{classifier_spec_1.classifier_id}/{doc1}.json"
    await mock_s3_async_client.put_object(
        Bucket=test_config.cache_bucket,
        Key=key1,
        Body=b'{"test": "data"}',
    )

    # Create results for classifier 2
    doc2 = DocumentStem("TEST.doc.2.2")
    key2 = f"{test_config.inference_document_target_prefix}{classifier_spec_2.wikibase_id}/{classifier_spec_2.classifier_id}/{doc2}.json"
    await mock_s3_async_client.put_object(
        Bucket=test_config.cache_bucket,
        Key=key2,
        Body=b'{"test": "data"}',
    )

    # Check that each classifier only sees its own results
    existing_1 = await get_existing_inference_results(
        config=test_config,
        classifier_spec=classifier_spec_1,
        s3_client=mock_s3_async_client,
    )
    existing_2 = await get_existing_inference_results(
        config=test_config,
        classifier_spec=classifier_spec_2,
        s3_client=mock_s3_async_client,
    )

    assert set(existing_1.keys()) == {doc1}
    assert set(existing_2.keys()) == {doc2}


@pytest.mark.asyncio
async def test_inference_with_caching_enabled(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_async_bucket_documents,
    mock_s3_async_client,
    mock_deployment,
):
    input_doc_ids = [
        DocumentImportId(Path(doc_file).stem)
        for doc_file in mock_async_bucket_documents
    ]

    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="abcd2345",
        wandb_registry_version="v1",
    )

    # First, pre-populate S3 with results for the first document only
    doc_with_cache = input_doc_ids[0]
    key = f"{test_config.inference_document_target_prefix}{classifier_spec.wikibase_id}/{classifier_spec.classifier_id}/{doc_with_cache}.json"
    await mock_s3_async_client.put_object(
        Bucket=test_config.cache_bucket,
        Key=key,
        Body=b'{"test": "cached_data"}',
    )

    # Mock deployment to only expect the document without cache
    doc_without_cache = input_doc_ids[1]
    state = Completed(
        data=BatchInferenceResult(
            batch_document_stems=[doc_without_cache],
            successful_document_stems=[doc_without_cache],
            classifier_spec=classifier_spec,
            failed=False,
        )
    )

    with mock_deployment(state) as mock_inference_run_deployment:
        _ = await inference(
            classifier_specs=[classifier_spec],
            document_ids=input_doc_ids,
            config=test_config,
            skip_existing_inference_results=True,
        )

        # Verify only the un-cached document was processed
        mock_inference_run_deployment.assert_called_once()
        call_params = mock_inference_run_deployment.call_args.kwargs["parameters"]
        assert call_params["batch"] == [doc_without_cache]

        # Verify the artifact shows 1 skipped document
        from prefect.client.orchestration import get_client

        async with get_client() as client:
            artifacts = await client.read_artifacts()
            removal_artifacts = [
                a for a in artifacts if a.key and "removal-details-sandbox" in a.key
            ]

        assert len(removal_artifacts) > 0, (
            "Expected at least one removal-details artifact to be created"
        )

        # Sort artifacts by creation time and get the most recent one (this test's artifact)
        removal_artifacts.sort(key=lambda x: x.created, reverse=True)
        summary_artifact = removal_artifacts[0]  # Most recently created
        assert summary_artifact and summary_artifact.description
        artifact_data = json.loads(summary_artifact.data)
        assert len(artifact_data) == 1
        assert artifact_data[0]["Skipped"] == 1
        assert artifact_data[0]["Existing Results"] == 1
        assert artifact_data[0]["Accepted"] == 2


@pytest.mark.asyncio
async def test_inference_with_caching_disabled(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_async_bucket_documents,
    mock_s3_async_client,
    mock_deployment,
):
    input_doc_ids = [
        DocumentImportId(Path(doc_file).stem)
        for doc_file in mock_async_bucket_documents
    ]

    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="efgh6789",
        wandb_registry_version="v1",
    )

    # Pre-populate S3 with results for all documents
    for doc_id in input_doc_ids:
        key = f"{test_config.inference_document_target_prefix}{classifier_spec.wikibase_id}/{classifier_spec.classifier_id}/{doc_id}.json"
        await mock_s3_async_client.put_object(
            Bucket=test_config.cache_bucket,
            Key=key,
            Body=b'{"test": "cached_data"}',
        )

    # Mock deployment to expect all documents
    state = Completed(
        data=BatchInferenceResult(
            batch_document_stems=list(input_doc_ids),
            successful_document_stems=list(input_doc_ids),
            classifier_spec=classifier_spec,
            failed=False,
        )
    )

    with mock_deployment(state) as mock_inference_run_deployment:
        _ = await inference(
            classifier_specs=[classifier_spec],
            document_ids=input_doc_ids,
            config=test_config,
            skip_existing_inference_results=False,
        )

        # Verify all documents were processed despite existing results
        mock_inference_run_deployment.assert_called_once()
        call_params = mock_inference_run_deployment.call_args.kwargs["parameters"]
        assert set(call_params["batch"]) == set(input_doc_ids)

        # Verify the artifact shows 0 skipped documents
        from prefect.client.orchestration import get_client

        async with get_client() as client:
            artifacts = await client.read_artifacts()
            removal_artifacts = [
                a for a in artifacts if a.key and "removal-details-sandbox" in a.key
            ]

        assert len(removal_artifacts) > 0, (
            "Expected at least one removal-details artifact to be created"
        )

        # Sort artifacts by creation time and get the most recent one (this test's artifact)
        removal_artifacts.sort(key=lambda x: x.created, reverse=True)
        summary_artifact = removal_artifacts[0]  # Most recently created
        assert summary_artifact and summary_artifact.description
        artifact_data = json.loads(summary_artifact.data)
        assert len(artifact_data) == 1
        assert artifact_data[0]["Skipped"] == 0
        assert artifact_data[0]["Existing Results"] == 0
        assert artifact_data[0]["Accepted"] == 2


def test_get_labelled_passage_from_prediction_with_spans():
    """Test _get_labelled_passage_from_prediction returns correct metadata when spans exist."""
    from knowledge_graph.concept import Concept

    concept = Concept(
        preferred_label="Fishing",
        wikibase_id=WikibaseID("Q9081"),
        labelled_passages=[
            LabelledPassage(id="lp1", text="example", spans=[], metadata={})
        ],
    )
    classifier = MagicMock()
    classifier.concept = concept

    spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q9081"),
        classifier_id=ClassifierID.generate("Q9081", "v3"),
        wandb_registry_version="v3",
    )

    spans = [
        Span(
            text="I love fishing.",
            start_index=0,
            end_index=14,
            labellers=["test_labeller"],
            timestamps=[datetime.now(tz=timezone.utc)],
        )
    ]

    result = _get_labelled_passage_from_prediction(
        classifier=classifier,
        spans=spans,
        block_id="fish_block",
        block_idx=None,
        text="I love fishing. Aquaculture is the best.",
        classifier_spec=spec,
        document_etag="abbaabba",
        document_last_modified=datetime(2025, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
    )

    assert len(result.spans) > 0
    assert result.id == "fish_block"
    assert result.metadata != {}
    assert "classifier_spec" in result.metadata
    assert result.metadata["classifier_spec"] == spec.model_dump()
    # Labelled passages should be emptied in metadata
    expected_concept_metadata = concept.model_dump()
    expected_concept_metadata["labelled_passages"] = []
    assert result.metadata["concept"] == expected_concept_metadata
    # Check timestamps are valid
    for span in result.spans:
        assert isinstance(span.timestamps[0], datetime)


def test_get_labelled_passage_from_prediction_without_spans():
    """Test _get_labelled_passage_from_prediction returns empty metadata when no spans."""
    classifier = MagicMock()

    spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q9081"),
        classifier_id=ClassifierID.generate("Q9081", "v3"),
        wandb_registry_version="v3",
    )

    result = _get_labelled_passage_from_prediction(
        classifier=classifier,
        spans=[],
        block_id="fish_block",
        block_idx=None,
        text="Rockets are cool. We should build more rockets.",
        classifier_spec=spec,
        document_etag="abbaabba",
        document_last_modified=datetime(2025, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
    )

    assert len(result.spans) == 0
    assert result.id == "fish_block"
    # When there are no spans, metadata should be empty
    assert result.metadata == {}


@pytest.mark.asyncio
async def test_inference_with_mixed_cpu_and_gpu_specs(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_async_bucket_documents,
    mock_deployment,
):
    """Inference for both CPU and GPU are called & results combined."""

    cpu_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id=ClassifierID("cpucpu22"),
        wandb_registry_version="v13",
    )
    gpu_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q789"),
        classifier_id=ClassifierID("gpugpu22"),
        wandb_registry_version="v1",
        compute_environment=ClassifierSpec.ComputeEnvironment(gpu=True),
    )

    input_doc_ids = [
        DocumentImportId(Path(doc_file).stem)
        for doc_file in mock_async_bucket_documents
    ]
    doc_stems = [DocumentStem(d) for d in input_doc_ids]
    results_by_spec = {
        str(cpu_spec): BatchInferenceResult(
            batch_document_stems=doc_stems,
            successful_document_stems=doc_stems,
            classifier_spec=cpu_spec,
            failed=False,
        ),
        str(gpu_spec): BatchInferenceResult(
            batch_document_stems=doc_stems,
            successful_document_stems=doc_stems,
            classifier_spec=gpu_spec,
            failed=False,
        ),
    }

    def state_for_call(*args, **kwargs):
        spec_json = kwargs["parameters"]["classifier_spec_json"]
        spec = ClassifierSpec.model_validate(spec_json)
        return Completed(data=results_by_spec[str(spec)])

    with mock_deployment(state_for_call) as mock_rd:
        inference_result = await inference(
            classifier_specs=[cpu_spec, gpu_spec],
            document_ids=input_doc_ids,
            config=test_config,
        )

    assert mock_rd.call_count == 2
    called_names = {call.kwargs["name"] for call in mock_rd.call_args_list}
    assert (
        "inference-batch-of-documents-cpu/kg-inference-batch-of-documents-cpu-sandbox"
        in called_names
    )
    assert (
        "inference-batch-of-documents-gpu/kg-inference-batch-of-documents-gpu-sandbox"
        in called_names
    )

    assert inference_result == set(input_doc_ids)


def _energy_record(
    classifier_spec: str,
    local_kwh: float = 0.0,
    n_documents: int = 0,
    n_passages: int = 0,
    flow_run_id: str = "run-1",
    attempt: int = 1,
) -> dict:
    """An energy record shaped like the ones write_inference_energy_record stores"""
    return {
        "inference_group": "test-group",
        "classifier_spec": classifier_spec,
        "flow_run_id": flow_run_id,
        "attempt": attempt,
        "n_documents": n_documents,
        "n_passages": n_passages,
        "energy": EnergyReport(local_kwh=local_kwh).to_dict(),
    }


def test_sum_energy_by_classifier_sums_per_classifier_including_retries():
    records = [
        # Classifier A: one batch, retried
        _energy_record("Q1:aaaa2222:v1", 1.0, 10, 100, "run-a", attempt=1),
        _energy_record("Q1:aaaa2222:v1", 2.0, 10, 100, "run-a", attempt=2),
        _energy_record("Q2:bbbb3333:v1", 0.5, 5, 40, "run-b"),
    ]

    totals = sum_energy_by_classifier(records)

    assert set(totals) == {"Q1:aaaa2222:v1", "Q2:bbbb3333:v1"}

    a = totals["Q1:aaaa2222:v1"]
    assert a.report.local_kwh == pytest.approx(3.0)
    assert a.n_documents == 20
    assert a.n_passages == 200
    assert a.n_attempts == 2

    b = totals["Q2:bbbb3333:v1"]
    assert b.report.local_kwh == pytest.approx(0.5)
    assert b.n_documents == 5
    assert b.n_passages == 40
    assert b.n_attempts == 1


def test_sum_energy_by_classifier_with_no_records():
    assert sum_energy_by_classifier([]) == {}


def test_sum_energy_by_classifier_handles_incomplete_records():
    records = [
        # Skipped: no classifier_spec
        {"flow_run_id": "run-x", "energy": EnergyReport(local_kwh=9.0).to_dict()},
        # Counted as an attempt with zero usage
        {"classifier_spec": "Q1:aaaa2222:v1"},
    ]

    totals = sum_energy_by_classifier(records)

    assert set(totals) == {"Q1:aaaa2222:v1"}
    assert totals["Q1:aaaa2222:v1"] == ClassifierEnergy(n_attempts=1)


def _mock_flow_run_context(run_count: int = 1) -> MagicMock:
    """A Prefect run context for a batch flow run on its `run_count`th attempt"""
    flow_run = FlowRun(
        id=uuid.UUID("0199bef8-7e41-7afc-9b4c-d3abd406be84"),
        flow_id=uuid.UUID("b213352f-3214-48e3-8f5d-ec19959cb28e"),
        name="test-batch-flow-run",
        state=Running(),
        run_count=run_count,
    )
    mock_context = MagicMock(spec=FlowRunContext)
    mock_context.flow_run = flow_run
    return mock_context


@pytest.mark.asyncio
async def test_write_inference_energy_record(
    test_config, mock_async_bucket, mock_s3_async_client
):
    classifier_spec = ClassifierSpec(
        concept_id=ConceptID("xyz78abc"),
        wikibase_id=WikibaseID("Q788"),
        classifier_id="abcd2345",
        wandb_registry_version="v1",
    )

    # A retry
    with patch(
        "flows.inference.get_run_context",
        return_value=_mock_flow_run_context(run_count=2),
    ):
        await write_inference_energy_record(
            config=test_config,
            inference_group="test-group",
            classifier_spec=classifier_spec,
            energy=FAKE_ENERGY,
            n_documents=3,
            n_passages=42,
        )

    key = (
        f"{INFERENCE_ENERGY_PREFIX}test-group/"
        "0199bef8-7e41-7afc-9b4c-d3abd406be84-2.json"
    )
    response = await mock_s3_async_client.get_object(Bucket=mock_async_bucket, Key=key)
    record = json.loads(await response["Body"].read())

    assert record["inference_group"] == "test-group"
    assert record["classifier_spec"] == str(classifier_spec)
    assert record["wikibase_id"] == "Q788"
    assert record["flow_run_id"] == "0199bef8-7e41-7afc-9b4c-d3abd406be84"
    assert record["attempt"] == 2
    assert record["n_documents"] == 3
    assert record["n_passages"] == 42
    assert EnergyReport.from_dict(record["energy"]) == FAKE_ENERGY


@pytest.mark.asyncio
async def test_write_inference_energy_record_skips_without_inference_group(
    test_config, mock_async_bucket, mock_s3_async_client
):
    classifier_spec = ClassifierSpec(
        concept_id=ConceptID("xyz78abc"),
        wikibase_id=WikibaseID("Q788"),
        classifier_id="abcd2345",
        wandb_registry_version="v1",
    )

    await write_inference_energy_record(
        config=test_config,
        inference_group=None,
        classifier_spec=classifier_spec,
        energy=FAKE_ENERGY,
        n_documents=3,
        n_passages=42,
    )

    response = await mock_s3_async_client.list_objects_v2(
        Bucket=mock_async_bucket, Prefix=INFERENCE_ENERGY_PREFIX
    )
    assert "Contents" not in response


@pytest.mark.asyncio
async def test_read_inference_energy_records(
    test_config, mock_async_bucket, mock_s3_async_client
):
    async def put(key: str, body: str) -> None:
        await mock_s3_async_client.put_object(
            Bucket=mock_async_bucket, Key=f"{INFERENCE_ENERGY_PREFIX}{key}", Body=body
        )

    record_1 = _energy_record("Q1:aaaa2222:v1", 1.0, flow_run_id="run-1")
    record_2 = _energy_record("Q1:aaaa2222:v1", 2.0, flow_run_id="run-1", attempt=2)
    await put("test-group/run-1-1.json", json.dumps(record_1))
    await put("test-group/run-1-2.json", json.dumps(record_2))
    # Unreadable, so skipped
    await put("test-group/run-2-1.json", "not json")
    # Same prefix but a different group, so excluded
    await put("test-group-2/run-3-1.json", json.dumps(_energy_record("Q1:aaaa2222:v1")))

    records = await read_inference_energy_records(test_config, "test-group")

    assert sorted(records, key=lambda r: r["attempt"]) == [record_1, record_2]


@pytest.mark.asyncio
async def test_read_inference_energy_records_with_none_written(
    test_config, mock_async_bucket
):
    assert await read_inference_energy_records(test_config, "test-group") == []


def _energy_classifier_specs() -> list[ClassifierSpec]:
    return [
        ClassifierSpec(
            concept_id=ConceptID("aaaa2222"),
            wikibase_id=WikibaseID(f"Q{i}"),
            classifier_id=classifier_id,
            wandb_registry_version="v1",
        )
        for i, classifier_id in [(1, "aaaa2222"), (2, "bbbb3333"), (3, "cccc4444")]
    ]


def _summary_of(run: MagicMock) -> dict:
    """Merge everything written to a mocked W&B run's summary"""
    summary: dict = {}
    for call in run.summary.update.call_args_list:
        summary.update(call.args[0])
    return summary


def test_log_classifier_energy_to_wandb(test_config):
    spec_1, spec_2, spec_3 = _energy_classifier_specs()
    classifier_energies = {
        str(spec_1): ClassifierEnergy(
            report=FAKE_ENERGY, n_documents=20, n_passages=200, n_attempts=3
        ),
        # spec_3 has no records, e.g. its container was killed
    }
    batches_dispatched = {spec_1: 2, spec_2: 0, spec_3: 1}

    with patch("flows.inference.wandb") as mock_wandb:
        run_1, run_3 = MagicMock(), MagicMock()
        mock_wandb.init.side_effect = [run_1, run_3]

        log_classifier_energy_to_wandb(
            config=test_config,
            inference_group="test-group",
            classifier_specs=[spec_1, spec_2, spec_3],
            classifier_energies=classifier_energies,
            batches_dispatched=batches_dispatched,
        )

    mock_wandb.login.assert_called_once_with(
        key=test_config.wandb_api_key.get_secret_value()
    )
    # spec_2 had no batches (all cached), so has no run
    assert mock_wandb.init.call_count == 2
    assert [c.kwargs["project"] for c in mock_wandb.init.call_args_list] == [
        "Q1",
        "Q3",
    ]
    for init_call in mock_wandb.init.call_args_list:
        assert init_call.kwargs["entity"] == test_config.wandb_entity
        assert init_call.kwargs["job_type"] == "concept_inference_energy"
        assert init_call.kwargs["group"] == "test-group"

    summary_1 = _summary_of(run_1)
    assert summary_1["energy/inference/local_kwh"] == FAKE_ENERGY.local_kwh
    assert summary_1["energy/inference/total_kwh_per_passage"] == pytest.approx(
        FAKE_ENERGY.total_kwh / 200
    )
    assert summary_1["n_documents"] == 20
    assert summary_1["n_passages"] == 200
    assert summary_1["n_batches_dispatched"] == 2
    assert summary_1["n_batch_attempts_reported"] == 3

    # No records, so zero energy is logged
    summary_3 = _summary_of(run_3)
    assert summary_3["energy/inference/total_kwh"] == 0
    assert summary_3["n_batches_dispatched"] == 1
    assert summary_3["n_batch_attempts_reported"] == 0

    run_1.finish.assert_called_once()
    run_3.finish.assert_called_once()


def test_log_classifier_energy_to_wandb_without_api_key(test_config):
    spec_1, _, _ = _energy_classifier_specs()
    test_config.wandb_api_key = None

    with patch("flows.inference.wandb") as mock_wandb:
        log_classifier_energy_to_wandb(
            config=test_config,
            inference_group="test-group",
            classifier_specs=[spec_1],
            classifier_energies={},
            batches_dispatched={spec_1: 1},
        )

    mock_wandb.login.assert_not_called()
    mock_wandb.init.assert_not_called()


def test_log_classifier_energy_to_wandb_continues_after_a_failure(test_config):
    spec_1, _, spec_3 = _energy_classifier_specs()

    with patch("flows.inference.wandb") as mock_wandb:
        run_3 = MagicMock()
        mock_wandb.init.side_effect = [Exception("W&B is down"), run_3]

        log_classifier_energy_to_wandb(
            config=test_config,
            inference_group="test-group",
            classifier_specs=[spec_1, spec_3],
            classifier_energies={},
            batches_dispatched={spec_1: 1, spec_3: 1},
        )

    assert mock_wandb.init.call_count == 2
    run_3.finish.assert_called_once()


@pytest.mark.asyncio
async def test_roll_up_inference_energy(test_config):
    spec_1, _, spec_3 = _energy_classifier_specs()
    records = [
        _energy_record(str(spec_1), 1.0, flow_run_id="run-1"),
        _energy_record(str(spec_1), 2.0, flow_run_id="run-1", attempt=2),
        _energy_record(str(spec_3), 0.5, flow_run_id="run-2"),
    ]
    batches_dispatched = {spec_1: 1, spec_3: 1}

    with (
        patch(
            "flows.inference.read_inference_energy_records",
            new=AsyncMock(return_value=records),
        ) as mock_read,
        patch("flows.inference.log_classifier_energy_to_wandb") as mock_log_to_wandb,
    ):
        energy_total = await roll_up_inference_energy(
            config=test_config,
            inference_group="test-group",
            classifier_specs=[spec_1, spec_3],
            batches_dispatched=batches_dispatched,
        )

    mock_read.assert_awaited_once_with(test_config, "test-group")

    assert energy_total is not None
    assert energy_total.local_kwh == pytest.approx(3.5)

    mock_log_to_wandb.assert_called_once()
    classifier_energies = mock_log_to_wandb.call_args.args[3]
    assert classifier_energies[str(spec_1)].report.local_kwh == pytest.approx(3.0)
    assert classifier_energies[str(spec_1)].n_attempts == 2
    assert classifier_energies[str(spec_3)].report.local_kwh == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_roll_up_inference_energy_returns_none_on_failure(test_config):
    """Energy bookkeeping must never fail the inference run"""
    spec_1, _, _ = _energy_classifier_specs()

    with (
        patch(
            "flows.inference.read_inference_energy_records",
            new=AsyncMock(side_effect=Exception("S3 is down")),
        ),
        patch("flows.inference.log_classifier_energy_to_wandb") as mock_log_to_wandb,
    ):
        energy_total = await roll_up_inference_energy(
            config=test_config,
            inference_group="test-group",
            classifier_specs=[spec_1],
            batches_dispatched={spec_1: 1},
        )

    assert energy_total is None
    mock_log_to_wandb.assert_not_called()


async def _read_energy_records_in_bucket(
    mock_s3_async_client, bucket: str, inference_group: str
) -> list[dict]:
    """A group's energy records, oldest attempt first"""
    response = await mock_s3_async_client.list_objects_v2(
        Bucket=bucket, Prefix=f"{INFERENCE_ENERGY_PREFIX}{inference_group}/"
    )
    records = []
    for obj in response.get("Contents", []):
        body = await mock_s3_async_client.get_object(Bucket=bucket, Key=obj["Key"])
        records.append(json.loads(await body["Body"].read()))
    return sorted(records, key=lambda r: r["attempt"])


@pytest.mark.asyncio
async def test_inference_batch_of_documents_cpu_tracks_energy(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_s3_async_client,
    mock_async_bucket_documents,
    mock_prefect_s3_block,
):
    mock_wandb_init, mock_run, _ = mock_wandb
    test_config.local_classifier_dir = mock_classifiers_dir

    batch = [DocumentStem(Path(mock_async_bucket_documents[0]).stem)]
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="6vxrmcuf",
        wandb_registry_version="v7",
    )
    config_json = JsonDict(
        {
            "cache_bucket": test_config.cache_bucket,
            "wandb_model_registry": test_config.wandb_model_registry,
            "wandb_entity": test_config.wandb_entity,
            "aws_env": test_config.aws_env.value,
            "local_classifier_dir": str(test_config.local_classifier_dir),
        }
    )

    inference_batch_of_documents_cpu.flow_run_name = "test-batch-tracks-energy"
    with patch(
        "flows.inference.get_aws_ssm_param", return_value="retrieved-wandb-api-key"
    ):
        result = await inference_batch_of_documents_cpu(
            batch=batch,
            config_json=config_json,
            classifier_spec_json=JsonDict(classifier_spec.model_dump()),
            inference_group="test-group",
        )

    assert isinstance(result, BatchInferenceResult)
    assert mock_wandb_init.call_args.kwargs["group"] == "test-group"

    summary = _summary_of(mock_run)
    assert summary["energy/inference/local_kwh"] == FAKE_ENERGY.local_kwh
    assert "energy/inference/total_kwh_per_passage" in summary
    mock_run.finish.assert_called_once()

    records = await _read_energy_records_in_bucket(
        mock_s3_async_client, test_config.cache_bucket, "test-group"
    )
    assert len(records) == 1
    record = records[0]
    assert record["classifier_spec"] == str(classifier_spec)
    assert record["attempt"] == 1
    assert record["n_documents"] == 1
    assert record["n_passages"] > 0
    assert EnergyReport.from_dict(record["energy"]) == FAKE_ENERGY


@pytest.mark.asyncio
async def test_inference_batch_of_documents_cpu_tracks_energy_of_failed_attempts(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_async_bucket,
    mock_s3_async_client,
    mock_prefect_s3_block,
):
    """Failed attempts still used energy, so each writes a record"""
    _, mock_run, _ = mock_wandb
    test_config.local_classifier_dir = mock_classifiers_dir

    # Non-existent documents, so every attempt fails
    batch = [DocumentStem("NonExistent.doc.1"), DocumentStem("AnotherMissing.doc.2")]
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="aaaa2222",
        wandb_registry_version="v8",
    )
    config_json = JsonDict(
        {
            "cache_bucket": test_config.cache_bucket,
            "wandb_model_registry": test_config.wandb_model_registry,
            "wandb_entity": test_config.wandb_entity,
            "aws_env": test_config.aws_env.value,
            "local_classifier_dir": str(test_config.local_classifier_dir),
        }
    )

    inference_batch_of_documents_cpu.flow_run_name = "test-batch-energy-failures"
    inference_batch_of_documents_cpu.retry_delay_seconds = 0
    with (
        patch(
            "flows.inference.get_aws_ssm_param",
            return_value="retrieved-wandb-api-key",
        ),
        pytest.raises(Fault),
    ):
        await inference_batch_of_documents_cpu(
            batch=batch,
            config_json=config_json,
            classifier_spec_json=JsonDict(classifier_spec.model_dump()),
            inference_group="test-group",
        )

    # One record per attempt
    records = await _read_energy_records_in_bucket(
        mock_s3_async_client, test_config.cache_bucket, "test-group"
    )
    assert [r["attempt"] for r in records] == list(
        range(1, 1 + INFERENCE_BATCH_RETRIES + 1)
    )
    for record in records:
        assert record["n_documents"] == 2
        assert record["n_passages"] == 0
        assert EnergyReport.from_dict(record["energy"]) == FAKE_ENERGY

    assert mock_run.finish.call_count == 1 + INFERENCE_BATCH_RETRIES


@pytest.mark.asyncio
async def test_inference_batch_of_documents_cpu_survives_energy_logging_failure(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_s3_async_client,
    mock_async_bucket_documents,
    mock_prefect_s3_block,
):
    """A W&B error while logging energy must not fail the batch"""
    _, mock_run, _ = mock_wandb
    mock_run.summary.update.side_effect = Exception("W&B is down")
    test_config.local_classifier_dir = mock_classifiers_dir

    batch = [DocumentStem(Path(mock_async_bucket_documents[0]).stem)]
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="6vxrmcuf",
        wandb_registry_version="v7",
    )
    config_json = JsonDict(
        {
            "cache_bucket": test_config.cache_bucket,
            "wandb_model_registry": test_config.wandb_model_registry,
            "wandb_entity": test_config.wandb_entity,
            "aws_env": test_config.aws_env.value,
            "local_classifier_dir": str(test_config.local_classifier_dir),
        }
    )

    inference_batch_of_documents_cpu.flow_run_name = "test-batch-energy-log-fails"
    with patch(
        "flows.inference.get_aws_ssm_param", return_value="retrieved-wandb-api-key"
    ):
        result = await inference_batch_of_documents_cpu(
            batch=batch,
            config_json=config_json,
            classifier_spec_json=JsonDict(classifier_spec.model_dump()),
            inference_group="test-group",
        )

    assert isinstance(result, BatchInferenceResult)
    assert not result.failed

    # The energy record and labels are still stored
    records = await _read_energy_records_in_bucket(
        mock_s3_async_client, test_config.cache_bucket, "test-group"
    )
    assert len(records) == 1
    labels_key = f"{test_config.inference_document_target_prefix}{classifier_spec.wikibase_id}/{classifier_spec.classifier_id}/{batch[0]}.json"
    response = await mock_s3_async_client.head_object(
        Bucket=test_config.cache_bucket, Key=labels_key
    )
    assert response["ContentLength"] > 0


@pytest.mark.asyncio
async def test_inference_batch_of_documents_cpu_counts_passages_of_failed_documents(
    test_config,
    mock_classifiers_dir,
    mock_wandb,
    mock_s3_async_client,
    mock_async_bucket_documents,
    mock_prefect_s3_block,
):
    """Documents that fail after prediction still count, as their energy was used"""
    test_config.local_classifier_dir = mock_classifiers_dir

    batch = [DocumentStem(Path(mock_async_bucket_documents[0]).stem)]
    classifier_spec = ClassifierSpec(
        wikibase_id=WikibaseID("Q788"),
        classifier_id="6vxrmcuf",
        wandb_registry_version="v7",
    )
    config_json = JsonDict(
        {
            "cache_bucket": test_config.cache_bucket,
            "wandb_model_registry": test_config.wandb_model_registry,
            "wandb_entity": test_config.wandb_entity,
            "aws_env": test_config.aws_env.value,
            "local_classifier_dir": str(test_config.local_classifier_dir),
        }
    )

    inference_batch_of_documents_cpu.flow_run_name = "test-batch-energy-failed-docs"
    inference_batch_of_documents_cpu.retry_delay_seconds = 0
    with (
        patch(
            "flows.inference.get_aws_ssm_param",
            return_value="retrieved-wandb-api-key",
        ),
        patch(
            "flows.inference._validate_spans",
            side_effect=ValueError("invalid spans"),
        ),
        pytest.raises(Fault),
    ):
        await inference_batch_of_documents_cpu(
            batch=batch,
            config_json=config_json,
            classifier_spec_json=JsonDict(classifier_spec.model_dump()),
            inference_group="test-group",
        )

    records = await _read_energy_records_in_bucket(
        mock_s3_async_client, test_config.cache_bucket, "test-group"
    )
    assert records
    assert all(r["n_passages"] > 0 for r in records)
