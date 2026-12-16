from unittest.mock import patch

import pytest
from neo4j.exceptions import ServiceUnavailable

from knowledge_graph import graph_models


class FakeClock:
    """A clock which only moves forward when something sleeps."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self) -> float:
        """Return the fake time."""
        return self.now

    def sleep(self, seconds: float) -> None:
        """Move the fake time forward without waiting."""
        self.now += seconds
        # Stops the test from hanging if the wait has no deadline
        assert self.now < 10_000, "waited for Neo4j without ever giving up"


@pytest.fixture
def clock():
    fake_clock = FakeClock()
    with (
        patch.object(graph_models, "sleep", fake_clock.sleep),
        patch.object(graph_models, "monotonic", fake_clock.monotonic, create=True),
    ):
        yield fake_clock


def test_wait_until_neo4j_is_live__raises_when_neo4j_never_responds(clock):
    with patch.object(
        graph_models.db, "cypher_query", side_effect=ServiceUnavailable("down")
    ):
        with pytest.raises(ServiceUnavailable):
            graph_models.wait_until_neo4j_is_live()

    assert clock.now == pytest.approx(
        graph_models.NEO4J_CONNECTION_TIMEOUT_SECONDS, abs=1
    )


def test_wait_until_neo4j_is_live__returns_once_neo4j_responds(clock):
    with patch.object(
        graph_models.db,
        "cypher_query",
        side_effect=[ServiceUnavailable("down"), ServiceUnavailable("down"), ([], [])],
    ) as cypher_query:
        graph_models.wait_until_neo4j_is_live()

    assert cypher_query.call_count == 3
