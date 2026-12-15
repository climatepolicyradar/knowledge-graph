import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from flows.classifier_specs.spec_interface import ClassifierSpec
from knowledge_graph.cloud import AwsEnv
from scripts.audit.do_classifier_specs_have_results import (
    BASE_PREFIX,
    Result,
    check_classifier_specs,
    check_single_spec,
    collect_file_names,
    write_result,
)

# the flows conftest wouldn't be in scope here (yet?) but it does have what we need
from tests.flows.conftest import *  # noqa: F403


def test_check_classifier_specs(mock_bucket, capsys):
    test_aws_env = AwsEnv("sandbox")
    check_classifier_specs(
        aws_env=test_aws_env,
        bucket_name=mock_bucket,
        max_workers=4,
        write_file_names=False,
    )
    stdout, stderr = capsys.readouterr()
    assert "to_process: " in stdout
    assert (
        f"Checking {test_aws_env} classifier specs in test_bucket/{BASE_PREFIX}"
        in stdout
    )
    assert stderr == ""


def test_check_single_spec(mock_s3_client, mock_bucket):
    spec = ClassifierSpec.model_validate(
        {
            "wikibase_id": "Q788",
            "classifier_id": "aaaa2222",
            "wandb_registry_version": "v4",
        }
    )
    key = os.path.join(BASE_PREFIX, "Q788", "aaaa2222", "CCLW.executive.1.1.json")
    mock_s3_client.put_object(Bucket=mock_bucket, Key=key, Body=b"[]")

    result = check_single_spec(bucket_name=mock_bucket, spec=spec)
    assert result.path_exists
    assert result.classifier_spec == str(spec)
    assert result.file_names == ["CCLW.executive.1.1.json"]


def test_check_single_spec_without_results(mock_bucket):
    spec = ClassifierSpec.model_validate(
        {
            "wikibase_id": "Q788",
            "classifier_id": "aaaa2222",
            "wandb_registry_version": "v4",
        }
    )
    result = check_single_spec(bucket_name=mock_bucket, spec=spec)
    assert not result.path_exists


def test_collect_file_names(
    mock_bucket,
    s3_prefix_labelled_passages,
    mock_bucket_labelled_passages,
    labelled_passage_fixture_ids,
):
    file_names = collect_file_names(
        bucket_name=mock_bucket, prefix=s3_prefix_labelled_passages
    )
    expected_file_names = [f"{doc_id}.json" for doc_id in labelled_passage_fixture_ids]
    assert set(file_names) == set(expected_file_names)


def test_write_result():
    test_file_name = "test-file-name"
    with TemporaryDirectory() as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        result = Result(
            path_exists=True,
            classifier_spec="test-classifier-spec",
            file_names=[test_file_name],
        )
        path = write_result(
            result=result,
            start_time="YYYY-MM-DD",
            parent_dir=temp_dir,
            aws_env=AwsEnv("sandbox"),
        )
        assert path.read_text() == json.dumps([test_file_name])
