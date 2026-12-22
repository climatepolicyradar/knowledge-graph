from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from slack_sdk.errors import SlackApiError

from flows.wikibase_export import SLACK_CHANNEL, wikibase_export
from knowledge_graph.cloud import AwsEnv
from knowledge_graph.operations.wikibase_export.rules import Issue
from knowledge_graph.operations.wikibase_export.snapshot import IncompleteCrawlError
from knowledge_graph.operations.wikibase_export.store import (
    PREFIX,
    read_current,
    read_reported_issues,
)
from knowledge_graph.wikibase import WikibaseAuth
from tests.operations.wikibase_export.helpers import (
    get_json,
    list_keys,
    temporary_bucket,
)

BUCKET = "test-wikibase-export-flow"

pytestmark = pytest.mark.no_xdist


@pytest.fixture
def auth(mock_wikibase_url: str) -> WikibaseAuth:
    return WikibaseAuth(
        username="test_user", password="test_password", url=mock_wikibase_url
    )


@pytest_asyncio.fixture
async def bucket(mock_s3_async_client):
    async with temporary_bucket(mock_s3_async_client, BUCKET) as name:
        yield name


@pytest.fixture(autouse=True)
def manifest_artifact():
    with patch("flows.wikibase_export.acreate_markdown_artifact", AsyncMock()) as mock:
        yield mock


@pytest.fixture(autouse=True)
def issues_artifact():
    with patch("flows.wikibase_export.acreate_table_artifact", AsyncMock()) as mock:
        yield mock


@pytest.fixture
def slack():
    client = AsyncMock()
    client.chat_postMessage.return_value = {"ok": True, "ts": "1"}
    with patch(
        "flows.wikibase_export.get_slack_client", AsyncMock(return_value=client)
    ):
        yield client


def one_issue(snapshot) -> list[Issue]:
    return [Issue(entity_id="Q10", message="m")]


ONE_ISSUE_REPORTED = [Issue(rule="one_issue", entity_id="Q10", message="m")]


async def snapshot_timestamps(s3, bucket: str) -> set[str]:
    keys = await list_keys(s3, bucket, f"{PREFIX}/snapshots/")
    return {key.split("/")[3] for key in keys}


@pytest.mark.asyncio
async def test_flow_writes_snapshot_and_pointer(
    MockedWikibaseSession, mock_s3_async_client, bucket, auth, slack
):
    await wikibase_export.fn(aws_env=AwsEnv.sandbox, wikibase_auth=auth, bucket=bucket)

    current = await read_current(mock_s3_async_client, bucket)
    assert current is not None
    manifest = await get_json(
        mock_s3_async_client,
        bucket,
        f"{PREFIX}/snapshots/{current.snapshot}/manifest.json",
    )
    assert manifest["counts"] == {"items": 10, "properties": 2, "redirects": 1}
    slack.chat_postMessage.assert_not_called()
    assert await read_reported_issues(mock_s3_async_client, bucket) is None


@pytest.mark.asyncio
async def test_flow_requires_bucket_outside_staging_and_production(
    MockedWikibaseSession,
):
    with pytest.raises(ValueError, match="no default bucket for sandbox"):
        await wikibase_export.fn(aws_env=AwsEnv.sandbox)


@pytest.mark.asyncio
async def test_flow_does_not_repost_unchanged_issues(
    MockedWikibaseSession,
    mock_s3_async_client,
    bucket,
    auth,
    slack,
):
    with patch("flows.wikibase_export.RULES", [one_issue]):
        await wikibase_export.fn(
            aws_env=AwsEnv.sandbox,
            wikibase_auth=auth,
            bucket=bucket,
            enable_slack_notifications=True,
        )

        # One summary, plus one thread reply for the one rule with issues
        summary, thread = slack.chat_postMessage.call_args_list
        assert summary.kwargs["channel"] == SLACK_CHANNEL == "alerts-concept-store"
        assert "1 new" in summary.kwargs["text"]
        assert thread.kwargs["thread_ts"] == "1"
        assert "Q10" in thread.kwargs["text"]

        # The same issue again, so nothing new to post
        await wikibase_export.fn(
            aws_env=AwsEnv.sandbox,
            wikibase_auth=auth,
            bucket=bucket,
            enable_slack_notifications=True,
        )
        assert slack.chat_postMessage.call_count == 2


@pytest.mark.asyncio
async def test_flow_reposts_after_failed_slack_post(
    MockedWikibaseSession,
    mock_s3_async_client,
    bucket,
    auth,
    slack,
    manifest_artifact,
    issues_artifact,
):
    slack.chat_postMessage.side_effect = SlackApiError(
        "channel_not_found", {"ok": False, "error": "channel_not_found"}
    )

    with patch("flows.wikibase_export.RULES", [one_issue]):
        with pytest.raises(SlackApiError):
            await wikibase_export.fn(
                aws_env=AwsEnv.sandbox,
                wikibase_auth=auth,
                bucket=bucket,
                enable_slack_notifications=True,
            )

        assert await read_reported_issues(mock_s3_async_client, bucket) is None
        assert await read_current(mock_s3_async_client, bucket) is not None
        manifest_artifact.assert_awaited_once()
        issues_artifact.assert_awaited_once()

        # Slack works again, so the next run posts the same issue
        slack.chat_postMessage.reset_mock(side_effect=True)
        await wikibase_export.fn(
            aws_env=AwsEnv.sandbox,
            wikibase_auth=auth,
            bucket=bucket,
            enable_slack_notifications=True,
        )

    assert slack.chat_postMessage.call_count == 2
    assert await read_reported_issues(mock_s3_async_client, bucket) == (
        ONE_ISSUE_REPORTED
    )


@pytest.mark.asyncio
async def test_flow_writes_but_holds_pointer_back_when_a_rule_raises(
    MockedWikibaseSession,
    mock_s3_async_client,
    bucket,
    auth,
    manifest_artifact,
    issues_artifact,
):
    def broken_rule(snapshot):
        raise ValueError("boom")

    with patch("flows.wikibase_export.RULES", [broken_rule]):
        with pytest.raises(RuntimeError, match="broken_rule"):
            await wikibase_export.fn(
                aws_env=AwsEnv.sandbox, wikibase_auth=auth, bucket=bucket
            )

    assert await read_current(mock_s3_async_client, bucket) is None
    (timestamp,) = await snapshot_timestamps(mock_s3_async_client, bucket)
    manifest = await get_json(
        mock_s3_async_client, bucket, f"{PREFIX}/snapshots/{timestamp}/manifest.json"
    )
    assert manifest["failed_rules"] == ["broken_rule"]
    manifest_artifact.assert_awaited_once()
    issues_artifact.assert_awaited_once()


@pytest.mark.asyncio
async def test_flow_writes_nothing_when_crawl_fails(
    MockedWikibaseSession, mock_s3_async_client, bucket, auth
):
    with patch(
        "flows.wikibase_export.crawl",
        AsyncMock(side_effect=IncompleteCrawlError("nothing listed")),
    ):
        with pytest.raises(IncompleteCrawlError):
            await wikibase_export.fn(
                aws_env=AwsEnv.sandbox, wikibase_auth=auth, bucket=bucket
            )

    assert await list_keys(mock_s3_async_client, bucket, PREFIX) == set()


@pytest.mark.asyncio
async def test_flow_shows_the_manifest_as_an_artifact(
    MockedWikibaseSession, mock_s3_async_client, bucket, auth, manifest_artifact
):
    await wikibase_export.fn(aws_env=AwsEnv.sandbox, wikibase_auth=auth, bucket=bucket)

    manifest_artifact.assert_awaited_once()
    artifact = manifest_artifact.await_args.kwargs
    assert artifact["key"] == "wikibase-export-manifest-sandbox"
    assert '"items": 10' in artifact["markdown"]
    assert bucket in artifact["description"]


@pytest.mark.asyncio
async def test_flow_does_not_report_when_a_rule_raises(
    MockedWikibaseSession,
    mock_s3_async_client,
    bucket,
    auth,
    slack,
):
    def broken_rule(snapshot):
        raise ValueError("boom")

    with patch("flows.wikibase_export.RULES", [one_issue]):
        await wikibase_export.fn(
            aws_env=AwsEnv.sandbox,
            wikibase_auth=auth,
            bucket=bucket,
            enable_slack_notifications=True,
        )
    assert slack.chat_postMessage.call_count == 2
    assert await read_reported_issues(mock_s3_async_client, bucket) == (
        ONE_ISSUE_REPORTED
    )

    # one_issue's rule now fails, which must not read as its issue being fixed
    with patch("flows.wikibase_export.RULES", [broken_rule]):
        with pytest.raises(RuntimeError, match="broken_rule"):
            await wikibase_export.fn(
                aws_env=AwsEnv.sandbox,
                wikibase_auth=auth,
                bucket=bucket,
                enable_slack_notifications=True,
            )

    assert slack.chat_postMessage.call_count == 2
    assert await read_reported_issues(mock_s3_async_client, bucket) == (
        ONE_ISSUE_REPORTED
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("bucket_name", [None, "cpr-cache", "cpr-staging-cache"])
async def test_flow_refuses_another_wikibase_in_a_default_bucket(
    MockedWikibaseSession, auth, bucket_name
):
    crawl = AsyncMock()

    with patch("flows.wikibase_export.crawl", crawl):
        with pytest.raises(ValueError, match="its own bucket"):
            await wikibase_export.fn(
                aws_env=AwsEnv.staging, wikibase_auth=auth, bucket=bucket_name
            )

    crawl.assert_not_called()


@pytest.mark.asyncio
async def test_flow_holds_pointer_back_on_an_error_issue(
    MockedWikibaseSession, mock_s3_async_client, bucket, auth
):
    def error_rule(snapshot) -> list[Issue]:
        return [Issue(severity="error", entity_id="Q10", message="m")]

    with patch("flows.wikibase_export.RULES", [error_rule]):
        await wikibase_export.fn(
            aws_env=AwsEnv.sandbox, wikibase_auth=auth, bucket=bucket
        )

    assert await read_current(mock_s3_async_client, bucket) is None
    (timestamp,) = await snapshot_timestamps(mock_s3_async_client, bucket)
    manifest = await get_json(
        mock_s3_async_client, bucket, f"{PREFIX}/snapshots/{timestamp}/manifest.json"
    )
    assert manifest["issues"]["by_severity"] == {"error": 1}


@pytest.mark.asyncio
async def test_flow_shows_the_issues_as_an_artifact(
    MockedWikibaseSession, mock_s3_async_client, bucket, auth, issues_artifact
):
    with patch("flows.wikibase_export.RULES", [one_issue]):
        await wikibase_export.fn(
            aws_env=AwsEnv.sandbox, wikibase_auth=auth, bucket=bucket
        )

    issues_artifact.assert_awaited_once()
    artifact = issues_artifact.await_args.kwargs
    assert artifact["key"] == "wikibase-export-issues-sandbox"
    assert artifact["table"] == [
        {"rule": "one_issue", "severity": "warning", "entity_id": "Q10", "message": "m"}
    ]
