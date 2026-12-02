import asyncio
import json
import logging
import os
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Final, NamedTuple

import dotenv
import html2text
import httpx
from httpx import HTTPError, HTTPStatusError, ReadTimeout, RequestError
from more_itertools import chunked
from pydantic import AnyHttpUrl, BaseModel, SecretStr, ValidationError
from tenacity import (
    AsyncRetrying,
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from knowledge_graph.async_bridge import async_to_sync
from knowledge_graph.concept import Concept
from knowledge_graph.exceptions import (
    ConceptNotFoundError,
    InvalidConceptError,
    RevisionNotFoundError,
)
from knowledge_graph.identifiers import ClassifierID, StatementRank, WikibaseID
from knowledge_graph.utils import get_logger

logger = get_logger(__name__)
dotenv.load_dotenv()


MAX_RETRIES = 5
RETRY_INITIAL_WAIT = 1.0
RETRY_MAX_WAIT = 60.0

# Aliases are bucketed by language tag, eg "licence" sits under "en-gb" not "en".
ALIAS_LANGUAGES: Final[tuple[str, ...]] = ("en", "en-gb", "en-us", "mul")

# SPARQL reports statement ranks as wikibase ontology URIs, rather than the
# lowercase strings used by the Wikibase API (and held by StatementRank).
SPARQL_RANK_TO_STATEMENT_RANK: Final[dict[str, StatementRank]] = {
    "PreferredRank": StatementRank.PREFERRED,
    "NormalRank": StatementRank.NORMAL,
    "DeprecatedRank": StatementRank.DEPRECATED,
}


class ConceptWithClassifiers(NamedTuple):
    """A concept's label and classifier statements, without the rest of the concept."""

    wikibase_id: WikibaseID
    preferred_label: str
    classifier_ids: list[tuple[StatementRank, ClassifierID]]


class WikibaseAuth(BaseModel):
    """For creating a WikibaseSession."""

    username: str
    password: SecretStr
    url: AnyHttpUrl


class WikibaseSession:
    """Async-first session for interacting with Wikibase, with sync proxy methods"""

    # Magic numbers
    DEFAULT_TIMEOUT = 60
    REDIRECT_REQUEST_TIMEOUT = 120
    DEFAULT_BATCH_SIZE = 50
    PAGE_REQUEST_SIZE = 500
    MAX_PAGE_REQUESTS = 2000  # Suitable up to 1M pages (500*2000)
    MAX_CONCURRENT_REQUESTS = 3  # Limit concurrent requests to avoid rate limiting
    REQUEST_DELAY_SECONDS = 0.5  # Small delay between requests to be gentle on server
    HELP_NAMESPACE = 12
    ITEM_NAMESPACE = 120
    ITEM_PREFIX = "Item:"
    PROPERTY_NAMESPACE = 122
    PROPERTY_PREFIX = "Property:"

    # Property IDs
    has_subconcept_property_id: Final[str] = os.getenv(
        "WIKIBASE_HAS_SUBCONCEPT_PROPERTY_ID", "P1"
    )
    subconcept_of_property_id: Final[str] = os.getenv(
        "WIKIBASE_SUBCONCEPT_OF_PROPERTY_ID", "P2"
    )
    related_concept_property_id: Final[str] = os.getenv(
        "WIKIBASE_RELATED_CONCEPT_PROPERTY_ID", "P3"
    )
    negative_labels_property_id: Final[str] = os.getenv(
        "WIKIBASE_NEGATIVE_LABELS_PROPERTY_ID", "P9"
    )
    definition_property_id: Final[str] = os.getenv(
        "WIKIBASE_DEFINITION_PROPERTY_ID", "P7"
    )
    negative_concept_property_id: Final[str] = os.getenv(
        "WIKIBASE_NEGATIVE_CONCEPT_PROPERTY_ID", "P11"
    )
    classifier_id_property_id: Final[str] = os.getenv(
        "WIKIBASE_CLASSIFIER_ID_PROPERTY_ID", "P20"
    )
    scope_note_property_id: Final[str] = os.getenv(
        "WIKIBASE_SCOPE_NOTE_PROPERTY_ID", "P21"
    )
    wikidata_id_property_id: Final[str] = os.getenv(
        "WIKIBASE_WIKIDATA_ID_PROPERTY_ID", "P13"
    )

    def __init__(
        self,
        username: str | None = None,
        password: str | None = None,
        url: str | None = None,
    ):
        """Initialize session - login happens on first use"""
        self.username = username or os.getenv("WIKIBASE_USERNAME")
        self.password = password or os.getenv("WIKIBASE_PASSWORD")
        base_url = url or os.getenv("WIKIBASE_URL")
        # Strip the trailing slash, since one is added below
        self.base_url = base_url.rstrip("/") if base_url else base_url
        self.api_url = f"{self.base_url}/w/api.php"

        self.sparql_url = f"{self.base_url}/query/sparql"
        self.sparql_entity_prefix = f"{self.base_url}/entity/"
        self.sparql_property_prefix = f"{self.base_url}/prop/direct/"
        # Only exposes best-rank statements
        self.sparql_prop_prefix = f"{self.base_url}/prop/"
        # Returns each statement's rank
        self.sparql_statement_prefix = f"{self.base_url}/prop/statement/"

        if not self.username or not self.password or not self.base_url:
            raise ValueError(
                "username, password and url must be set, either as arguments or "
                "the environment variables: WIKIBASE_USERNAME, WIKIBASE_PASSWORD, "
                "and WIKIBASE_URL"
            )

        # These will be initialized on first use
        self._client: httpx.AsyncClient | None = None
        self._csrf_token: str | None = None
        self._redirects: dict[WikibaseID, WikibaseID] | None = None
        self._semaphore: asyncio.Semaphore | None = None

    def __repr__(self) -> str:
        """Return a string representation of the Wikibase session"""
        return f"<WikibaseSession: {self.username} at {self.api_url}>"

    async def _get_client(self) -> httpx.AsyncClient:
        """Get the HTTP client, initializing session on first use"""
        logger = get_logger(__name__)
        if self._client is None:
            logger.debug("Initialising Wikibase HTTP client and session")
            self._client = httpx.AsyncClient(timeout=self.DEFAULT_TIMEOUT)
            try:
                await self._login()
                logger.debug("Wikibase login successful, fetching redirects")
                self._redirects = await self._get_all_redirects()
                logger.debug(
                    "Session initialized with %d redirects", len(self._redirects)
                )
            except Exception as e:
                logger.warning(
                    "Wikibase session initialisation failed, resetting client: %s", e
                )
                # Reset the client, since something went wrong in
                # initialisation.
                self._client = None
                raise

        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.MAX_CONCURRENT_REQUESTS)

        return self._client

    @retry(
        stop=stop_after_attempt(MAX_RETRIES),
        wait=wait_exponential_jitter(initial=RETRY_INITIAL_WAIT, max=RETRY_MAX_WAIT),
        retry=retry_if_exception_type((HTTPStatusError, ReadTimeout)),
    )
    async def _login(self):
        """Log in to Wikibase and get a CSRF token"""
        if not self._client:
            raise RuntimeError("Client not initialized")

        # Get login token
        login_token_response = await self._client.get(
            url=self.api_url,
            params={
                "action": "query",
                "meta": "tokens",
                "type": "login",
                "format": "json",
            },
        )
        login_token_response.raise_for_status()
        login_token_data = login_token_response.json()
        login_token = login_token_data["query"]["tokens"]["logintoken"]

        # Login
        login_response = await self._client.post(
            url=self.api_url,
            data={
                "action": "login",
                "lgname": self.username,
                "lgpassword": self.password,
                "lgtoken": login_token,
                "format": "json",
            },
        )
        login_response.raise_for_status()

        # Get CSRF token
        csrf_token_response = await self._client.get(
            url=self.api_url,
            params={
                "action": "query",
                "meta": "tokens",
                "format": "json",
            },
        )
        csrf_token_response.raise_for_status()
        csrf_token_data = csrf_token_response.json()
        self._csrf_token = csrf_token_data["query"]["tokens"]["csrftoken"]
        logger.debug("Got session CSRF token: %s", self._csrf_token)

    def _resolve_redirect(self, wikibase_id: WikibaseID) -> WikibaseID:
        """Check if a Wikibase ID is a redirect and return its target ID if it is."""
        if self._redirects is None:
            raise RuntimeError(
                "Session not initialized - call a method that initializes the session first"
            )
        return self._redirects.get(wikibase_id, wikibase_id)

    async def _get_all_redirects(
        self, batch_size: int | None = None
    ) -> dict[WikibaseID, WikibaseID]:
        """Get all redirects from Wikibase."""
        if batch_size is None:
            batch_size = self.DEFAULT_BATCH_SIZE

        pages = await self._get_pages(extra_params={"apfilterredir": "redirects"})
        redirects = {}

        for batch in chunked(pages, batch_size):
            ids_to_fetch = [
                page["title"].removeprefix(self.ITEM_PREFIX) for page in batch
            ]
            entities = await self._get_entities_batch(
                ids_to_fetch,
                params={"props": "info"},
                timeout=self.REDIRECT_REQUEST_TIMEOUT,
            )
            for wikibase_id, entity in entities.items():
                if "redirects" in entity:
                    redirects[WikibaseID(wikibase_id)] = WikibaseID(
                        entity["redirects"]["to"]
                    )

        return redirects

    async def _get_entities_batch(
        self,
        ids: Sequence[str],
        params: dict[str, str],
        timeout: float = DEFAULT_TIMEOUT,
    ) -> dict[str, dict]:
        """Get one batch of entities from `wbgetentities`, retrying failures."""
        client = await self._get_client()

        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(MAX_RETRIES),
            wait=wait_exponential_jitter(
                initial=RETRY_INITIAL_WAIT, max=RETRY_MAX_WAIT
            ),
            # A maintenance page comes back as a 200 that isn't JSON
            retry=retry_if_exception_type((HTTPError, json.JSONDecodeError)),
            before_sleep=before_sleep_log(get_logger(__name__), logging.WARNING),  # type: ignore[arg-type]
            reraise=True,
        ):
            with attempt:
                response = await client.get(
                    url=self.api_url,
                    params={
                        "action": "wbgetentities",
                        "format": "json",
                        "ids": "|".join(ids),
                        **params,
                    },
                    timeout=timeout,
                )
                response.raise_for_status()
                body = response.json()
                # MediaWiki reports rate limiting and read-only mode as a 200
                if "error" in body:
                    raise HTTPError(str(body["error"]))
                return body["entities"]

        raise RuntimeError("Entity batch request completed without a response")

    @retry(
        stop=stop_after_attempt(MAX_RETRIES),
        wait=wait_exponential_jitter(initial=RETRY_INITIAL_WAIT, max=RETRY_MAX_WAIT),
        retry=retry_if_exception_type((HTTPStatusError, ReadTimeout)),
    )
    async def _get_pages(self, extra_params: dict[str, str]) -> list[dict]:
        """Helper method to get pages from Wikibase with pagination."""
        client = await self._get_client()

        base_params = {
            "action": "query",
            "format": "json",
            "list": "allpages",  # See https://www.mediawiki.org/wiki/API:Allpages
            "apnamespace": self.ITEM_NAMESPACE,
            "aplimit": self.PAGE_REQUEST_SIZE,
        }
        base_params.update(extra_params)

        pages = []
        for i in range(self.MAX_PAGE_REQUESTS):
            response = await client.get(url=self.api_url, params=base_params)
            response.raise_for_status()
            data = response.json()

            if "error" in data:
                raise HTTPError(data["error"])
            if "warnings" in data:
                logger.warning(data["warnings"])

            batch_pages = data["query"]["allpages"]
            pages.extend(batch_pages)

            if continue_params := data.get("continue"):
                base_params.update(continue_params)
                logger.info("Retrieved %s pages after iteration %s", len(pages), i)
            else:
                break

        return pages

    async def get_all_concept_ids_async(self) -> list[WikibaseID]:
        """Get a complete list of all concept IDs in the Wikibase instance."""
        pages = await self._get_pages(extra_params={"apfilterredir": "nonredirects"})
        return [page["title"].replace(self.ITEM_PREFIX, "") for page in pages]

    @async_to_sync
    async def get_all_concept_ids(self) -> list[WikibaseID]:
        """
        Get a complete list of all concept IDs in the Wikibase instance.

        Returns:
            List of all WikibaseID strings for concepts in the instance
        """
        return await self.get_all_concept_ids_async()

    async def get_all_entity_ids_async(
        self,
    ) -> tuple[list[WikibaseID], list[str]]:
        """Get the IDs of every item and every property, excluding redirects."""
        item_ids = await self.get_all_concept_ids_async()
        property_pages = await self._get_pages(
            extra_params={
                "apfilterredir": "nonredirects",
                "apnamespace": str(self.PROPERTY_NAMESPACE),
            }
        )
        return item_ids, [
            page["title"].removeprefix(self.PROPERTY_PREFIX) for page in property_pages
        ]

    async def get_raw_entities_async(self, ids: Sequence[str]) -> list[dict]:
        """Get entities as Wikibase returns them, leaving out deleted or merged ones."""
        entities: list[dict] = []

        for batch in chunked(ids, self.DEFAULT_BATCH_SIZE):
            # Otherwise a merged item comes back as a copy of the item it was
            # merged into
            returned = await self._get_entities_batch(batch, params={"redirects": "no"})
            for entity_id in batch:
                entity = returned[entity_id]
                if "missing" in entity:
                    logger.warning(
                        "Entity %s was deleted or merged, skipping", entity_id
                    )
                    continue
                entities.append(entity)

        return entities

    async def get_redirects_async(self) -> dict[str, str]:
        """Get every redirect, as a mapping of the old ID to the ID it points at."""
        # Not the map loaded at login, which is stale by the end of a crawl
        redirects = await self._get_all_redirects()
        return {str(k): str(v) for k, v in redirects.items()}

    @retry(
        stop=stop_after_attempt(MAX_RETRIES),
        wait=wait_exponential_jitter(initial=RETRY_INITIAL_WAIT, max=RETRY_MAX_WAIT),
        retry=retry_if_exception_type((HTTPStatusError, ReadTimeout)),
    )
    async def _fetch_concept_async(
        self,
        wikibase_id: WikibaseID,
        timestamp: datetime,
        entity_info: dict[str, Any],
        incorporate_negative_concepts: bool = True,
    ) -> Concept | None:
        """
        Async helper to fetch a single concept.

        :param incorporate_negative_concepts: Whether to merge the positive labels of
            the concept's negative concepts into its negative labels. Set to False when
            fetching the negative concepts themselves, to stop the fetch recursing.
        """
        client = await self._get_client()

        # Use semaphore to limit concurrent requests
        assert self._semaphore is not None, "Semaphore should be initialized"
        async with self._semaphore:
            try:
                page_id = str(entity_info.get("pageid"))
                if not page_id:
                    raise ConceptNotFoundError(wikibase_id)

                # Get the revision at the specified timestamp
                revisions_response = await client.get(
                    url=self.api_url,
                    params={
                        "action": "query",
                        "format": "json",
                        "pageids": page_id,
                        "prop": "revisions",
                        "rvdir": "older",
                        "rvlimit": 1,
                        "rvprop": "content|ids",
                        "rvslots": "main",
                        "rvstart": timestamp.isoformat(),
                    },
                )

                try:
                    revisions_response.raise_for_status()
                except HTTPStatusError as e:
                    if e.response.status_code == 404:
                        # 404 is not transient, just return None
                        logger.warning("Concept %s not found (404)", wikibase_id)
                        return None
                    # Re-raise for retry logic to handle
                    raise

                try:
                    revisions_data = revisions_response.json()
                except json.JSONDecodeError:
                    logger.warning(
                        "❌ Invalid JSON response for concept %s: %s",
                        wikibase_id,
                        revisions_response.text[:200],
                    )
                    return None

                pages = revisions_data.get("query", {}).get("pages", {})
                if not pages:
                    raise ConceptNotFoundError(wikibase_id)

                page = next(iter(pages.values()))
                revisions = page.get("revisions", [])
                if not revisions:
                    raise RevisionNotFoundError(wikibase_id, timestamp)

                # Get the revision content and ID, handling empty content
                revision = revisions[0]
                content = revision.get("slots", {}).get("main", {}).get("*", "{}")
                if not content or content.strip() == "":
                    content = "{}"

                revision_id = revision.get("revid")

                entity = json.loads(content)

                if not entity:
                    raise InvalidConceptError(wikibase_id, "Empty entity content")

                # Parse concept data
                concept = self._parse_wikibase_entity(wikibase_id, entity, revision_id)

                # Small delay to be gentle on the server
                await asyncio.sleep(self.REQUEST_DELAY_SECONDS)

            except (KeyError, json.JSONDecodeError) as e:
                logger.warning("❌ Failed to parse concept %s: %s", wikibase_id, e)
                return None
            except (
                ConceptNotFoundError,
                RevisionNotFoundError,
                InvalidConceptError,
            ) as e:
                logger.warning("❌ %s", str(e))
                return None
            except ValidationError as e:
                logger.warning("❌ Failed to validate concept %s: %s", wikibase_id, e)
                return None

        # Negative concepts are fetched after releasing the semaphore, otherwise
        # one fetch consumes 2/3 semaphore permits at a given time.
        if incorporate_negative_concepts:
            concept = await self._incorporate_negative_concepts(concept)

        return concept

    def _parse_wikibase_entity(
        self,
        wikibase_id: WikibaseID,
        entity: dict[str, Any],
        wikibase_revision: int | None = None,
    ) -> Concept:
        """Parse a Wikibase entity (given in dict format) into a Concept object."""
        # Extract basic concept information
        preferred_label = entity.get("labels", {}).get("en", {}).get("value")

        if not preferred_label:
            raise InvalidConceptError(
                wikibase_id, f"{wikibase_id} doesn't have a preferred label"
            )

        alternative_labels = []
        aliases = entity.get("aliases")
        if isinstance(aliases, dict):
            alternative_labels = [
                alias["value"]
                for language in ALIAS_LANGUAGES
                for alias in aliases.get(language) or []
                if alias.get("value")
            ]

        description = (
            entity.get("descriptions", {}).get("en", {}).get("value", "")
            if isinstance(entity.get("descriptions"), dict)
            else ""
        )

        try:
            concept = Concept(
                preferred_label=preferred_label,
                alternative_labels=alternative_labels,
                description=description,
                wikibase_id=WikibaseID(wikibase_id),
                wikibase_revision=wikibase_revision,
            )
        except (ValidationError, ValueError) as e:
            raise InvalidConceptError(wikibase_id, str(e)) from e

        # Parse claims/properties
        if "claims" in entity and entity["claims"]:
            self._parse_concept_claims(concept, entity["claims"])

        return concept

    def _parse_concept_claims(self, concept: Concept, claims: dict[str, list]) -> None:
        """Parse Wikibase claims and populate concept properties."""
        for claim in claims.values():
            for statement in claim:
                if statement["mainsnak"]["snaktype"] == "value":
                    property_id = statement["mainsnak"]["property"]
                    value = statement["mainsnak"]["datavalue"]["value"]

                    if property_id == self.subconcept_of_property_id:
                        concept.subconcept_of.append(
                            self._resolve_redirect(value["id"])
                        )
                    elif property_id == self.has_subconcept_property_id:
                        concept.has_subconcept.append(
                            self._resolve_redirect(value["id"])
                        )
                    elif property_id == self.related_concept_property_id:
                        concept.related_concepts.append(
                            self._resolve_redirect(value["id"])
                        )
                    elif property_id == self.negative_labels_property_id:
                        concept.negative_labels.append(value)
                    elif property_id == self.definition_property_id:
                        concept.definition = value
                    elif property_id == self.negative_concept_property_id:
                        concept.negative_concepts.append(
                            self._resolve_redirect(value["id"])
                        )

        concept.classifier_ids = self._parse_classifier_id_claims(
            concept.wikibase_id,
            claims.get(self.classifier_id_property_id, []),
            raise_on_error=False,
        )

        concept.scope_notes = self._parse_scope_note_claims(
            claims.get(self.scope_note_property_id, [])
        )

    async def _incorporate_negative_concepts(self, concept: Concept) -> Concept:
        """
        Add positive labels from negative concepts

        For the given concept, fetch all negative concepts and add their positive
        labels to the concept's negative labels, returning a new concept with the
        additional negative labels.
        """
        # If there are no negative concepts, return the concept unchanged
        if not concept.negative_concepts:
            return concept

        try:
            # Fetch all negative concepts. Their own negative concepts are deliberately
            # not incorporated: a concept's negative labels are only its negative
            # concepts' positive labels, and concepts are routinely each other's
            # negative concepts (eg "tax" and "tax advantage"), so recursing would
            # never terminate.
            negative_concepts = await self.get_concepts_async(
                wikibase_ids=concept.negative_concepts,
                incorporate_negative_concepts=False,
            )

            # Combine existing negative labels with new negative labels
            existing_negative_labels = set(concept.negative_labels)
            new_negative_labels = set(
                label
                for negative_concept in negative_concepts
                for label in negative_concept.all_labels
            )
            combined_negative_labels = list(
                existing_negative_labels | new_negative_labels
            )

            updated_concept = concept.model_copy(
                update={"negative_labels": combined_negative_labels},
                deep=True,
            )
            return updated_concept

        except (ConceptNotFoundError, HTTPStatusError, ValidationError) as e:
            logger.warning(
                "Failed to merge negative concept labels for %s: %s",
                concept.wikibase_id,
                e,
            )
            return concept

    @retry(
        stop=stop_after_attempt(MAX_RETRIES),
        wait=wait_exponential_jitter(initial=RETRY_INITIAL_WAIT, max=RETRY_MAX_WAIT),
        retry=retry_if_exception_type(
            (HTTPStatusError, RequestError, json.JSONDecodeError)
        ),
        before_sleep=before_sleep_log(get_logger(__name__), logging.WARNING),  # type: ignore[arg-type]
        reraise=True,
    )
    async def get_concepts_async(
        self,
        limit: int | None = None,
        wikibase_ids: list[WikibaseID] | None = None,
        timestamp: datetime | None = None,
        incorporate_negative_concepts: bool = True,
    ) -> list[Concept]:
        """
        Async method to get concepts from Wikibase with concurrent fetching.

        This is the core async implementation that provides high performance
        through concurrent HTTP requests.

        Args:
            limit: The maximum number of concepts to return
            wikibase_ids: The Wikibase IDs of the concepts to return
            timestamp: If specified, the retrieved concepts will contain the data as it
                existed at the specified timestamp. Defaults to None, and retrieves the
                latest version of the concept.
            incorporate_negative_concepts: Whether to merge each concept's negative
                concepts' positive labels into its negative labels.

        Returns:
            List of Concept objects
        """
        client = await self._get_client()

        if not wikibase_ids:
            logger.info("Fetching all concept IDs from Wikibase...")
            wikibase_ids = await self.get_all_concept_ids_async()
            logger.info("Found %d total concept IDs", len(wikibase_ids))

        if limit:
            wikibase_ids = wikibase_ids[:limit]
            logger.info("Limited to %d concepts", limit)

        logger.info(
            "Starting to fetch %d concepts with rate limiting (max %d concurrent)",
            len(wikibase_ids),
            self.MAX_CONCURRENT_REQUESTS,
        )

        # Handle timestamp
        if timestamp:
            if timestamp.tzinfo is None:
                timestamp = timestamp.astimezone(timezone.utc)
            if timestamp > datetime.now(timezone.utc):
                raise ValueError("Timestamp cannot be in the future")
        else:
            timestamp = datetime.now(timezone.utc)

        # Resolve redirects
        wikibase_ids = [self._resolve_redirect(wid) for wid in wikibase_ids]

        # Process in batches for entity info, then fetch concepts concurrently
        all_concepts = []
        failed_concepts = 0
        batch_size = self.DEFAULT_BATCH_SIZE
        total_batches = (len(wikibase_ids) + batch_size - 1) // batch_size

        for batch_num, batch_ids in enumerate(chunked(wikibase_ids, batch_size), 1):
            logger.info(
                "Processing batch %d/%d (%d concepts): %s",
                batch_num,
                total_batches,
                len(batch_ids),
                ", ".join(batch_ids[:5]) + ("..." if len(batch_ids) > 5 else ""),
            )

            # Get entity info for the batch
            entity_response = await client.get(
                url=self.api_url,
                params={
                    "action": "wbgetentities",
                    "format": "json",
                    "ids": "|".join(batch_ids),
                    "props": "info",
                },
            )
            entity_response.raise_for_status()
            entity_data = entity_response.json()

            if "error" in entity_data:
                logger.warning(
                    "Error fetching batch %d: %s", batch_num, entity_data["error"]
                )
                failed_concepts += len(batch_ids)
                continue

            # Create tasks for concurrent concept fetching
            tasks = []
            valid_concepts_in_batch = 0
            for wikibase_id in batch_ids:
                if entity_info := entity_data.get("entities", {}).get(
                    str(wikibase_id), {}
                ):
                    task = self._fetch_concept_async(
                        wikibase_id,
                        timestamp,
                        entity_info,
                        incorporate_negative_concepts=incorporate_negative_concepts,
                    )
                    tasks.append(task)
                    valid_concepts_in_batch += 1
                else:
                    # No entity info for this concept - skip it
                    continue

            # Execute all concept fetches concurrently
            if tasks:
                batch_concepts = await asyncio.gather(*tasks, return_exceptions=True)

                # Filter out None results and exceptions
                batch_successful = 0
                batch_failed = 0
                for concept in batch_concepts:
                    if isinstance(concept, Concept):
                        all_concepts.append(concept)
                        batch_successful += 1
                    elif isinstance(concept, Exception):
                        logger.warning("Exception in batch concept fetch: %s", concept)
                        batch_failed += 1
                    elif concept is None:
                        batch_failed += 1

                logger.info(
                    "Batch %d complete: %d successful, %d failed",
                    batch_num,
                    batch_successful,
                    batch_failed,
                )
                failed_concepts += batch_failed
            else:
                logger.warning("No valid concepts found in batch %d", batch_num)

        logger.info(
            "Concept fetching complete: %d successful, %d failed out of %d total",
            len(all_concepts),
            failed_concepts,
            len(wikibase_ids),
        )

        if not all_concepts and wikibase_ids:
            raise ConceptNotFoundError(wikibase_ids[0])

        return all_concepts

    @async_to_sync
    async def get_concepts(
        self,
        limit: int | None = None,
        wikibase_ids: list[WikibaseID] | None = None,
        timestamp: datetime | None = None,
    ) -> list[Concept]:
        """
        Fetches concepts from Wikibase with optional filtering and historical data.

        This provides the familiar sync interface while leveraging async performance
        internally. Supports fetching all concepts, specific concepts by ID, or
        limiting the number of results.

        Args:
            limit: The maximum number of concepts to return
            wikibase_ids: The Wikibase IDs of the concepts to return
            timestamp: If specified, the retrieved concepts will contain the data as it
                existed at the specified timestamp. Defaults to None, and retrieves the
                latest version of the concept.

        Returns:
            List of Concept objects
        """
        return await self.get_concepts_async(limit, wikibase_ids, timestamp)

    async def get_concept_async(
        self,
        wikibase_id: WikibaseID,
        timestamp: datetime | None = None,
        include_labels_from_subconcepts: bool = False,
        include_recursive_subconcept_of: bool = False,
        include_recursive_has_subconcept: bool = False,
    ) -> Concept:
        """
        Async version of get_concept

        Args:
            wikibase_id: The Wikibase ID of the concept to get
            timestamp: If specified, the retrieved concept will contain the data as it
            existed at the specified timestamp. Defaults to None, and retrieves the
            latest version of the concept.
            include_labels_from_subconcepts: If True, the concept's alternative_labels
            field will include labels from all of its subconcepts, fetched recursively.
            include_recursive_subconcept_of: If True, the concept will include a field
            which lists its 'ancestors', ie its parent concepts, fetched recursively.
            include_recursive_has_subconcept: If True, the concept will include a field
            which lists its 'descendants', ie its subconcepts, fetched recursively.
        """
        # Get the base concept first
        concepts = await self.get_concepts_async(
            wikibase_ids=[wikibase_id], timestamp=timestamp
        )
        if not concepts:
            raise ConceptNotFoundError(wikibase_id)
        concept = concepts[0]

        # Handle recursive relationships concurrently
        tasks = []
        if include_recursive_has_subconcept or include_labels_from_subconcepts:
            tasks.append(
                self.get_recursive_has_subconcept_relationships_async(wikibase_id)
            )
        if include_recursive_subconcept_of:
            tasks.append(
                self.get_recursive_subconcept_of_relationships_async(wikibase_id)
            )
        if tasks:
            results = await asyncio.gather(*tasks)
            result_index = 0

            # Handle subconcept relationships
            if include_recursive_has_subconcept or include_labels_from_subconcepts:
                recursive_subconcept_ids = results[result_index]
                result_index += 1

                if include_recursive_has_subconcept:
                    concept.recursive_has_subconcept = recursive_subconcept_ids

                # Get labels from subconcepts if needed
                if include_labels_from_subconcepts and recursive_subconcept_ids:
                    subconcepts = await self.get_concepts_async(
                        wikibase_ids=recursive_subconcept_ids, timestamp=timestamp
                    )

                    all_positive_labels = set(concept.all_labels)
                    all_negative_labels = set(concept.negative_labels)
                    for subconcept in subconcepts:
                        all_positive_labels.update(subconcept.all_labels)
                        all_negative_labels.update(subconcept.negative_labels)

                    concept.alternative_labels = list(all_positive_labels)
                    concept.negative_labels = list(all_negative_labels)

            # Handle parent concept relationships
            if include_recursive_subconcept_of:
                concept.recursive_subconcept_of = results[result_index]

        if include_labels_from_subconcepts:
            # there's a really disgusting edge case where a concept can have subconcepts
            # whose positive labels overlap with another subconcept's negative labels.
            # For example:
            #    fossil fuels
            #    ├── oil
            #    │   ├── petroleum
            #    │   └── oil shale
            #    ├── gas
            #    │   ├── ethane
            #    │   ├── propane
            #    │   ├── butane
            #    │   └── coal bed methane
            #    └── coal (has negative concept: coal bed methane)
            #        ├── bituminous coal
            #        └── lignite
            # If we try to fetch 'fossil fuels' with `include_labels_from_subconcepts` set
            # to True, then the resulting 'fossil fuels' concept will pick up all of the
            # positive labels from all of its subconcepts, including the labels from
            # 'coal bed methane' as positives.
            # However, it will _also_ include the _same_ labels as negatives, because they
            # are stored as negatives on the concept of 'coal'. As a result, the 'fossil
            # fuels' concept will include the same labels as both positives and
            # negatives, causing concept class validators to fail.
            # According to the policy team, the right move here is to include any positive
            # labels from subconcepts as positives, regardless of whether they are also
            # negative labels on some of the subconcepts. eg From the POV of the 'fossil
            # fuels' concept, these labels are are positive - they would all count as
            # mentions of fossil fuels if observed in text. As such, they should be
            # included as positives and removed from the concept's negative labels.
            # To rectify this, we need to remove any overlapping labels from the concept's
            # negative labels before returning the concept.
            concept.negative_labels = list(
                set(concept.negative_labels) - set(concept.all_labels)
            )

        return concept

    @async_to_sync
    async def get_concept(
        self,
        wikibase_id: WikibaseID,
        timestamp: datetime | None = None,
        include_labels_from_subconcepts: bool = False,
        include_recursive_subconcept_of: bool = False,
        include_recursive_has_subconcept: bool = False,
    ) -> Concept:
        """
        Get a single concept from Wikibase with optional hierarchical relationships.

        This provides the familiar sync interface while leveraging async performance
        internally. Can include recursive subconcept relationships and aggregate
        labels from child concepts.

        Args:
            wikibase_id: The Wikibase ID of the concept to get
            timestamp: If specified, the retrieved concept will contain the data as it
                existed at the specified timestamp. Defaults to None, and retrieves the
                latest version of the concept.
            include_labels_from_subconcepts: If True, the concept's alternative_labels
                field will include labels from all of its subconcepts, fetched recursively.
            include_recursive_subconcept_of: If True, the concept will include a field
                which lists its 'ancestors', ie its parent concepts, fetched recursively.
            include_recursive_has_subconcept: If True, the concept will include a field
                which lists its 'descendants', ie its subconcepts, fetched recursively.

        Returns:
            Single Concept object with requested relationship data
        """
        return await self.get_concept_async(
            wikibase_id,
            timestamp,
            include_labels_from_subconcepts,
            include_recursive_subconcept_of,
            include_recursive_has_subconcept,
        )

    @retry(
        stop=stop_after_attempt(MAX_RETRIES),
        wait=wait_exponential_jitter(initial=RETRY_INITIAL_WAIT, max=RETRY_MAX_WAIT),
        retry=retry_if_exception_type(
            (HTTPStatusError, RequestError, json.JSONDecodeError)
        ),
    )
    async def get_recursive_has_subconcept_relationships_async(
        self, wikibase_id: WikibaseID
    ) -> list[WikibaseID]:
        """
        Get all subconcepts (descendants) of a concept recursively.

        Returns a flat list of all concept IDs that are subconcepts of the given
        concept, traversed recursively through the hierarchy.

        Args:
            wikibase_id: The Wikibase ID of the concept to get subconcepts for

        Returns:
            List of WikibaseID strings representing all recursive subconcepts
        """
        return await self._get_recursive_relationships_async(
            wikibase_id, self.has_subconcept_property_id
        )

    @async_to_sync
    async def get_recursive_has_subconcept_relationships(
        self, wikibase_id: WikibaseID
    ) -> list[WikibaseID]:
        """
        Get all subconcepts (descendants) of a concept recursively.

        Returns a flat list of all concept IDs that are subconcepts of the given
        concept, traversed recursively through the hierarchy.

        Args:
            wikibase_id: The Wikibase ID of the concept to get subconcepts for

        Returns:
            List of WikibaseID strings representing all recursive subconcepts
        """
        return await self.get_recursive_has_subconcept_relationships_async(wikibase_id)

    @retry(
        stop=stop_after_attempt(MAX_RETRIES),
        wait=wait_exponential_jitter(initial=RETRY_INITIAL_WAIT, max=RETRY_MAX_WAIT),
        retry=retry_if_exception_type(
            (HTTPStatusError, RequestError, json.JSONDecodeError)
        ),
    )
    async def get_recursive_subconcept_of_relationships_async(
        self, wikibase_id: WikibaseID
    ) -> list[WikibaseID]:
        """
        Get all parent concepts (ancestors) of a concept recursively.

        Returns a flat list of all concept IDs that are parent concepts of the given
        concept, traversed recursively through the hierarchy.

        Args:
            wikibase_id: The Wikibase ID of the concept to get parent concepts for

        Returns:
            List of WikibaseID strings representing all recursive parent concepts
        """
        return await self._get_recursive_relationships_async(
            wikibase_id, self.subconcept_of_property_id
        )

    @async_to_sync
    async def get_recursive_subconcept_of_relationships(
        self, wikibase_id: WikibaseID
    ) -> list[WikibaseID]:
        """
        Get all parent concepts (ancestors) of a concept recursively.

        Returns a flat list of all concept IDs that are parent concepts of the given
        concept, traversed recursively through the hierarchy.

        Args:
            wikibase_id: The Wikibase ID of the concept to get parent concepts for

        Returns:
            List of WikibaseID strings representing all recursive parent concepts
        """
        return await self.get_recursive_subconcept_of_relationships_async(wikibase_id)

    @retry(
        stop=stop_after_attempt(MAX_RETRIES),
        wait=wait_exponential_jitter(initial=RETRY_INITIAL_WAIT, max=RETRY_MAX_WAIT),
        retry=retry_if_exception_type(
            (HTTPStatusError, RequestError, json.JSONDecodeError)
        ),
    )
    async def _get_recursive_relationships_async(
        self,
        wikibase_id: WikibaseID,
        property_id: str,
    ) -> list[WikibaseID]:
        """
        Async version of recursive relationship fetching using SPARQL

        Args:
            wikibase_id: The Wikibase ID of the concept to get relationships for
            property_id: The property ID of the relationship to fetch
        """
        valid_property_ids = [
            self.subconcept_of_property_id,
            self.has_subconcept_property_id,
        ]
        if property_id not in valid_property_ids:
            raise ValueError(f"Invalid property ID: {property_id}")

        client = await self._get_client()
        wikibase_id = self._resolve_redirect(wikibase_id)

        sparql_query = f"""
        PREFIX ent: <{self.sparql_entity_prefix}>
        PREFIX dp: <{self.sparql_property_prefix}>

        SELECT ?entity WHERE {{
          ent:{wikibase_id} dp:{property_id}+ ?entity.
        }}
        """

        response = await client.get(
            url=self.sparql_url,
            params={
                "query": sparql_query,
                "format": "json",
            },
        )
        response.raise_for_status()

        try:
            data = response.json()
        except json.JSONDecodeError:
            logger.error(
                "❌ Invalid JSON response for SPARQL query on %s: %s",
                wikibase_id,
                response.text,
            )
            raise
        related_concepts = []
        bindings = data.get("results", {}).get("bindings", [])

        for binding in bindings:
            concept_uri = binding.get("entity", {}).get("value", "")
            concept_id = WikibaseID(concept_uri.split("/")[-1])

            resolved_id = self._resolve_redirect(concept_id)
            if resolved_id not in related_concepts:
                related_concepts.append(resolved_id)

        return sorted(list(set(related_concepts)))

    async def get_concept_ids_with_property_async(
        self, property_id: str
    ) -> list[WikibaseID]:
        """Get the IDs of all concepts that have at least one statement for a property."""
        if not re.fullmatch(r"P\d+", property_id):
            raise ValueError(f"Invalid property ID: {property_id}")

        client = await self._get_client()
        sparql_query = f"""
        PREFIX dp: <{self.sparql_property_prefix}>

        SELECT DISTINCT ?entity WHERE {{
          ?entity dp:{property_id} ?value.
        }}
        """

        response = await client.get(
            url=self.sparql_url,
            params={
                "query": sparql_query,
                "format": "json",
            },
        )
        response.raise_for_status()

        try:
            data = response.json()
        except json.JSONDecodeError:
            logger.error(
                "❌ Invalid JSON response for SPARQL query on property %s: %s",
                property_id,
                response.text,
            )
            raise

        concept_ids: list[WikibaseID] = []
        bindings = data.get("results", {}).get("bindings", [])
        for binding in bindings:
            concept_uri = binding.get("entity", {}).get("value", "")
            resolved_id = self._resolve_redirect(WikibaseID(concept_uri.split("/")[-1]))
            if resolved_id not in concept_ids:
                concept_ids.append(resolved_id)

        return sorted(concept_ids)

    @async_to_sync
    async def get_concept_ids_with_property(self, property_id: str) -> list[WikibaseID]:
        """Get the IDs of all concepts that have at least one statement for a property."""
        return await self.get_concept_ids_with_property_async(property_id)

    async def _query_sparql_bindings(self, sparql_query: str) -> list[dict]:
        """Run a SPARQL query and return its result bindings."""
        client = await self._get_client()

        response = await client.get(
            url=self.sparql_url,
            params={
                "query": sparql_query,
                "format": "json",
            },
        )
        response.raise_for_status()

        try:
            data = response.json()
        except json.JSONDecodeError:
            logger.error("❌ Invalid JSON response for SPARQL query: %s", response.text)
            raise

        return data.get("results", {}).get("bindings", [])

    async def get_concepts_with_classifiers_async(
        self,
    ) -> list[ConceptWithClassifiers]:
        """
        Get every concept which has at least one classifier ID statement.

        Each concept is returned with its English label and its (rank, classifier ID)
        pairs. Unlike get_concepts_async, this doesn't hydrate full Concept objects, so
        the whole set costs a single request rather than one request per concept.
        """
        property_id = self.classifier_id_property_id
        if not re.fullmatch(r"P\d+", property_id):
            raise ValueError(f"Invalid property ID: {property_id}")

        bindings = await self._query_sparql_bindings(f"""
        PREFIX p: <{self.sparql_prop_prefix}>
        PREFIX ps: <{self.sparql_statement_prefix}>
        PREFIX wikibase: <http://wikiba.se/ontology#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

        SELECT ?entity ?label ?classifier_id ?rank WHERE {{
          ?entity p:{property_id} ?statement .
          ?statement ps:{property_id} ?classifier_id ;
                     wikibase:rank ?rank .
          OPTIONAL {{ ?entity rdfs:label ?label . FILTER(lang(?label) = "en") }}
        }}
        """)

        labels: dict[WikibaseID, str] = {}
        classifier_ids: dict[WikibaseID, list[tuple[StatementRank, ClassifierID]]] = {}

        for binding in bindings:
            concept_uri = binding.get("entity", {}).get("value", "")
            wikibase_id = self._resolve_redirect(WikibaseID(concept_uri.split("/")[-1]))

            # A concept without an English label is invalid elsewhere in this class,
            # so it's skipped here too rather than returned half-formed.
            label = binding.get("label", {}).get("value")
            if not label:
                logger.warning("Skipping %s: no English label", wikibase_id)
                continue

            rank_str = binding.get("rank", {}).get("value", "").split("#")[-1]
            statement_rank = SPARQL_RANK_TO_STATEMENT_RANK.get(rank_str)
            if statement_rank is None:
                logger.error(
                    "Invalid statement rank for wikibase item %s: '%s'",
                    wikibase_id,
                    rank_str,
                )
                continue

            classifier_id_str = binding.get("classifier_id", {}).get("value", "")
            try:
                classifier_id = ClassifierID(classifier_id_str)
            except ValueError as e:
                logger.error(
                    "Invalid classifier ID format for wikibase item %s: '%s' - %s",
                    wikibase_id,
                    classifier_id_str,
                    str(e),
                )
                continue

            labels[wikibase_id] = label
            # Redirects can collapse two entities onto one ID, so merge their
            # statements rather than letting the last one win.
            classifier_ids.setdefault(wikibase_id, []).append(
                (statement_rank, classifier_id)
            )

        return [
            ConceptWithClassifiers(
                wikibase_id=wikibase_id,
                preferred_label=labels[wikibase_id],
                classifier_ids=classifier_ids[wikibase_id],
            )
            for wikibase_id in sorted(classifier_ids)
        ]

    async def get_concept_labels_with_property_async(
        self, property_id: str
    ) -> list[tuple[WikibaseID, str]]:
        """
        Get the IDs and English labels of all concepts with a statement for a property.

        Like get_concept_ids_with_property_async, but also returns each concept's label,
        so callers which only need a summary don't have to hydrate full Concepts.
        """
        if not re.fullmatch(r"P\d+", property_id):
            raise ValueError(f"Invalid property ID: {property_id}")

        bindings = await self._query_sparql_bindings(f"""
        PREFIX dp: <{self.sparql_property_prefix}>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>

        SELECT DISTINCT ?entity ?label WHERE {{
          ?entity dp:{property_id} ?value .
          OPTIONAL {{ ?entity rdfs:label ?label . FILTER(lang(?label) = "en") }}
        }}
        """)

        labels: dict[WikibaseID, str] = {}
        for binding in bindings:
            concept_uri = binding.get("entity", {}).get("value", "")
            wikibase_id = self._resolve_redirect(WikibaseID(concept_uri.split("/")[-1]))
            if label := binding.get("label", {}).get("value"):
                labels.setdefault(wikibase_id, label)

        return [(wikibase_id, labels[wikibase_id]) for wikibase_id in sorted(labels)]

    async def close(self):
        """Close the async client"""
        if self._client:
            try:
                await self._client.aclose()
            finally:
                self._client = None

    async def __aenter__(self):
        """Async context manager entry"""
        await self._get_client()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        await self.close()

    @retry(
        stop=stop_after_attempt(MAX_RETRIES),
        wait=wait_exponential_jitter(initial=RETRY_INITIAL_WAIT, max=RETRY_MAX_WAIT),
        retry=retry_if_exception_type(
            (HTTPStatusError, RequestError, json.JSONDecodeError)
        ),
    )
    async def add_alternative_labels_async(
        self,
        wikibase_id: WikibaseID,
        alternative_labels: list[str],
        language: str = "en",
    ):
        """
        Add a list of alternative labels to a Wikibase item, preserving existing ones

        Args:
            wikibase_id: The Wikibase ID of the concept to add alternative labels to
            alternative_labels: The alternative labels to add
            language: The language of the alternative labels. Defaults to "en".
        """
        existing_alternative_labels = (
            await self.get_concept_async(wikibase_id)
        ).alternative_labels

        all_alternative_labels = list(
            set(existing_alternative_labels + alternative_labels)
        )

        client = await self._get_client()
        response = await client.post(
            url=self.api_url,
            data={
                "action": "wbeditentity",
                "format": "json",
                "id": wikibase_id,
                "token": self._csrf_token,
                "data": json.dumps(
                    {
                        "aliases": {
                            language: [
                                {"language": language, "value": alias}
                                for alias in all_alternative_labels
                            ]
                        }
                    }
                ),
            },
        )
        response.raise_for_status()
        response_data = response.json()
        if "error" in response_data:
            raise HTTPError(
                f"Error adding alternative labels: {response_data['error']}"
            )
        return response_data

    @async_to_sync
    async def add_alternative_labels(
        self,
        wikibase_id: WikibaseID,
        alternative_labels: list[str],
        language: str = "en",
    ):
        """
        Add alternative labels (aliases) to a Wikibase concept.

        Preserves existing alternative labels and adds new ones to the concept.
        Duplicates are automatically removed.

        Args:
            wikibase_id: The Wikibase ID of the concept to add alternative labels to
            alternative_labels: The alternative labels to add
            language: The language of the alternative labels. Defaults to "en".

        Returns:
            Response data from the Wikibase API
        """
        return await self.add_alternative_labels_async(
            wikibase_id, alternative_labels, language
        )

    async def get_all_help_pages_async(self) -> list[str]:
        """Get a list of all help documentation pages available in the concept store."""
        pages = await self._get_pages(
            extra_params={"apnamespace": str(self.HELP_NAMESPACE)}
        )
        return [page["title"] for page in pages]

    @async_to_sync
    async def get_all_help_pages(self) -> list[str]:
        """Get a list of all help documentation pages available in the concept store."""
        return await self.get_all_help_pages_async()

    async def search_help_pages_async(self, search_term: str) -> list[str]:
        """
        Search for help pages in Wikibase by matching page titles and content.

        Args:
            search_term: Terms to search for in help page titles and content

        Returns:
            List of help page titles that match the search term
        """
        client = await self._get_client()
        response = await client.get(
            url=self.api_url,
            params={
                "action": "query",
                "list": "search",
                "srsearch": search_term,
                "srnamespace": self.HELP_NAMESPACE,
                "format": "json",
            },
        )
        response.raise_for_status()
        data = response.json()
        return [result["title"] for result in data.get("query", {}).get("search", [])]

    @async_to_sync
    async def search_help_pages(self, search_term: str) -> list[str]:
        """
        Search for help pages in Wikibase by matching page titles and content.

        Args:
            search_term: Terms to search for in help page titles and content

        Returns:
            List of help page titles that match the search term
        """
        return await self.search_help_pages_async(search_term)

    async def get_help_page_async(self, page_title: str) -> str:
        """
        Get the content of a specific help page converted from HTML to markdown.

        Args:
            page_title: The exact title of the help page to retrieve

        Returns:
            The help page content converted from HTML to markdown format
        """
        client = await self._get_client()
        response = await client.get(
            url=self.api_url,
            params={
                "action": "parse",
                "page": page_title,
                "format": "json",
            },
        )
        response.raise_for_status()
        data = response.json()
        html_content = data.get("parse", {}).get("text", {}).get("*", "")
        if not html_content:
            return ""
        markdown_content = html2text.html2text(html_content)
        return markdown_content

    @async_to_sync
    async def get_help_page(self, page_title: str) -> str:
        """
        Get the content of a specific help page, converted from HTML to markdown.

        Args:
            page_title: The exact title of the help page to retrieve

        Returns:
            The help page content converted from HTML to markdown format
        """
        return await self.get_help_page_async(page_title)

    @staticmethod
    def _parsed_html_to_prompt_text(data: dict, source: str) -> str:
        """Convert an action=parse JSON response into markdown for LLM prompts."""
        if "error" in data:
            raise ValueError(f"Couldn't parse {source!r}: {data['error'].get('info')}")
        html_content = data["parse"]["text"]["*"]
        markdown = html2text.html2text(html_content, bodywidth=0)
        markdown = re.sub(r"^Since \d{4}-\d{2}-\d{2}.*\n", "", markdown, flags=re.M)
        return re.sub(r"\n{3,}", "\n\n", markdown).strip()

    async def get_help_page_text_async(self, page_title: str) -> str:
        """
        Get a help page as markdown, for use in LLM prompts.

        Unlike get_help_page_async, this drops the table of contents and section edit
        links, doesn't hard-wrap lines, strips "Since YYYY-MM-DD" provenance lines, and
        raises if the page doesn't exist rather than returning an empty string.
        """
        client = await self._get_client()
        response = await client.get(
            url=self.api_url,
            params={
                "action": "parse",
                "page": page_title,
                "prop": "text",
                "disableeditsection": 1,
                "disabletoc": 1,
                "format": "json",
            },
        )
        response.raise_for_status()
        return self._parsed_html_to_prompt_text(response.json(), page_title)

    @async_to_sync
    async def get_help_page_text(self, page_title: str) -> str:
        """Get a help page as markdown, for use in LLM prompts."""
        return await self.get_help_page_text_async(page_title)

    async def get_help_page_wikitext_async(self, page_title: str) -> str:
        """Get the raw wikitext source of a help page."""
        client = await self._get_client()
        response = await client.get(
            url=self.api_url,
            params={
                "action": "parse",
                "page": page_title,
                "prop": "wikitext",
                "format": "json",
            },
        )
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            raise ValueError(
                f"Couldn't fetch {page_title!r}: {data['error'].get('info')}"
            )
        return data["parse"]["wikitext"]["*"]

    @async_to_sync
    async def get_help_page_wikitext(self, page_title: str) -> str:
        """Get the raw wikitext source of a help page."""
        return await self.get_help_page_wikitext_async(page_title)

    async def render_wikitext_as_text_async(
        self, wikitext: str, page_title: str
    ) -> str:
        """
        Render wikitext that isn't saved anywhere, exactly as get_help_page_text would render it.

        Useful for previewing the prompt a page edit would produce, before making the edit.
        """
        client = await self._get_client()
        response = await client.post(
            url=self.api_url,
            data={
                "action": "parse",
                "text": wikitext,
                "title": page_title,
                "contentmodel": "wikitext",
                "prop": "text",
                "disableeditsection": 1,
                "disabletoc": 1,
                "format": "json",
            },
        )
        response.raise_for_status()
        return self._parsed_html_to_prompt_text(response.json(), page_title)

    @async_to_sync
    async def render_wikitext_as_text(self, wikitext: str, page_title: str) -> str:
        """Render unsaved wikitext exactly as get_help_page_text would render it."""
        return await self.render_wikitext_as_text_async(wikitext, page_title)

    async def search_concepts_async(
        self,
        search_term: str,
        limit: int | None = None,
        timestamp: datetime | None = None,
    ) -> list[Concept]:
        """
        Search for concepts by matching against labels and descriptions in Wikibase.

        This performs a search in the Wikibase instance and returns full Concept
        objects for matching items.

        Args:
            search_term: Terms to search for in concept labels/descriptions
            limit: The maximum number of concepts to return
            timestamp: If specified, the retrieved concepts will contain the data as it
                existed at the specified timestamp. Defaults to None, and retrieves the
                latest version of the concept.

        Returns:
            List of matching Concept objects, ordered by search relevance
        """
        client = await self._get_client()
        response = await client.get(
            url=self.api_url,
            params={
                "action": "query",
                "list": "search",
                "srsearch": search_term,
                "srnamespace": self.ITEM_NAMESPACE,
                "format": "json",
            },
        )
        response.raise_for_status()
        data = response.json()
        item_titles = [
            result["title"] for result in data.get("query", {}).get("search", [])
        ]
        wikibase_ids = [
            WikibaseID(title.removeprefix(self.ITEM_PREFIX)) for title in item_titles
        ]

        if limit:
            wikibase_ids = wikibase_ids[:limit]

        if not wikibase_ids:
            return []

        return await self.get_concepts_async(
            wikibase_ids=wikibase_ids, timestamp=timestamp
        )

    @async_to_sync
    async def search_concepts(
        self,
        search_term: str,
        limit: int | None = None,
        timestamp: datetime | None = None,
    ) -> list[Concept]:
        """
        Search for concepts by matching against labels and descriptions in Wikibase.

        This performs a search in the Wikibase instance and returns full Concept
        objects for matching items.

        Args:
            search_term: Terms to search for in concept labels/descriptions
            limit: The maximum number of concepts to return
            timestamp: If specified, the retrieved concepts will contain the data as it
                existed at the specified timestamp. Defaults to None, and retrieves the
                latest version of the concept.

        Returns:
            List of matching Concept objects, ordered by search relevance
        """
        return await self.search_concepts_async(search_term, limit, timestamp)

    def _parse_classifier_id_claims(
        self,
        wikibase_id: WikibaseID | None,
        claims: list[dict],
        raise_on_error: bool = True,
    ) -> list[tuple[StatementRank, ClassifierID]]:
        """
        Parse classifier ID (P20) claims into validated (rank, classifier ID) tuples.

        :param wikibase_id: The item the claims belong to (for error messages)
        :param claims: The list of P20 statements from the Wikibase API
        :param raise_on_error: If True, raise a ValueError when any statement has an
            invalid rank or classifier ID format. If False, log the invalid statement
            and skip it, returning the valid ones.
        """
        classifier_ids = []
        validation_errors = []
        for claim in claims:
            rank_str = claim["rank"]
            classifier_id_str = claim["mainsnak"]["datavalue"]["value"]

            # Make sure the returned statement rank is one of the allowed values
            try:
                statement_rank = StatementRank(rank_str)
            except ValueError as e:
                validation_message = (
                    f"Invalid statement rank for wikibase item {wikibase_id}: "
                    f"'{rank_str}' - {str(e)}"
                )
                logger.error(validation_message)
                validation_errors.append(validation_message)
                continue

            # Validate the format of the returned classifier ID
            try:
                classifier_id = ClassifierID(classifier_id_str)
                # Only return the statements where both classifier ID and rank are valid
                classifier_ids.append((statement_rank, classifier_id))
            except ValueError as e:
                validation_message = (
                    f"Invalid classifier ID format for wikibase item {wikibase_id}: "
                    f"'{classifier_id_str}' - {str(e)}"
                )
                logger.error(validation_message)
                validation_errors.append(validation_message)

        if validation_errors and raise_on_error:
            raise ValueError(
                f"Validation error for Wikibase ID: {wikibase_id} \n"
                + "\n".join(validation_errors)
            )

        return classifier_ids

    async def get_classifier_ids_async(
        self,
        wikibase_id: WikibaseID,
    ) -> list[tuple[StatementRank, ClassifierID]]:
        """Get the classifier IDs and their ranks for a given Wikibase item"""

        client = await self._get_client()
        response = await client.get(
            url=self.api_url,
            params={
                "action": "wbgetentities",
                "ids": wikibase_id,
                "format": "json",
            },
        )
        response.raise_for_status()
        data = response.json()

        claims = data["entities"][wikibase_id]["claims"].get(
            self.classifier_id_property_id, []
        )

        return self._parse_classifier_id_claims(
            wikibase_id, claims, raise_on_error=True
        )

    def _parse_scope_note_claims(
        self, claims: list[dict]
    ) -> list[tuple[StatementRank, str]]:
        """
        Parse scope note (P21) claims into (rank, text) tuples, in Wikibase order.

        Every rank is kept, but only preferred notes go into LLM prompts; see
        Concept.preferred_scope_notes.
        """
        scope_notes = []
        for claim in claims:
            if claim["mainsnak"]["snaktype"] != "value":
                continue
            try:
                rank = StatementRank(claim["rank"])
            except ValueError:
                logger.warning(
                    "Skipping scope note with invalid rank %r", claim["rank"]
                )
                continue
            if text := claim["mainsnak"]["datavalue"]["value"].strip():
                scope_notes.append((rank, text))
        return scope_notes

    @async_to_sync
    async def get_classifier_ids(
        self, wikibase_id: WikibaseID
    ) -> list[tuple[StatementRank, ClassifierID]]:
        """Get the classifier IDs and their ranks for a given Wikibase item"""
        return await self.get_classifier_ids_async(wikibase_id)

    @retry(
        stop=stop_after_attempt(MAX_RETRIES),
        wait=wait_exponential_jitter(initial=RETRY_INITIAL_WAIT, max=RETRY_MAX_WAIT),
        retry=retry_if_exception_type((HTTPStatusError, ReadTimeout)),
    )
    async def create_concept_async(
        self,
        concept: Concept,
        subconcept_of: list[WikibaseID] | None = None,
        has_subconcept: list[WikibaseID] | None = None,
        related_to: list[WikibaseID] | None = None,
        wikidata_id: str | None = None,
    ) -> WikibaseID:
        """
        Create a new item in Wikibase from a Concept and return its ID.

        Args:
            concept: Provides the preferred label, description, and alternative labels
            subconcept_of: Parent concept IDs (sets the subconcept_of property)
            has_subconcept: Child concept IDs (sets the has_subconcept property)
            related_to: Related concept IDs (sets the related_concept property)
            wikidata_id: Optional Wikidata QID to record on the item (e.g. "Q889")

        Returns:
            The WikibaseID of the newly created item
        """
        client = await self._get_client()

        data: dict[str, Any] = {
            "labels": {"en": {"language": "en", "value": concept.preferred_label}},
        }
        if concept.description:
            data["descriptions"] = {
                "en": {"language": "en", "value": concept.description}
            }
        if concept.alternative_labels:
            data["aliases"] = {
                "en": [
                    {"language": "en", "value": alias}
                    for alias in concept.alternative_labels
                ]
            }

        def _item_claim(property_id: str, target_id: WikibaseID) -> dict:
            return {
                "mainsnak": {
                    "snaktype": "value",
                    "property": property_id,
                    "datavalue": {
                        "value": {
                            "entity-type": "item",
                            "numeric-id": WikibaseID(str(target_id)).numeric,
                            "id": str(target_id),
                        },
                        "type": "wikibase-entityid",
                    },
                },
                "type": "statement",
                "rank": "normal",
            }

        def _string_claim(property_id: str, value: str) -> dict:
            return {
                "mainsnak": {
                    "snaktype": "value",
                    "property": property_id,
                    "datavalue": {"value": value, "type": "string"},
                },
                "type": "statement",
                "rank": "normal",
            }

        claims: dict[str, list] = {}
        if subconcept_of:
            claims[self.subconcept_of_property_id] = [
                _item_claim(self.subconcept_of_property_id, pid)
                for pid in subconcept_of
            ]
        if has_subconcept:
            claims[self.has_subconcept_property_id] = [
                _item_claim(self.has_subconcept_property_id, cid)
                for cid in has_subconcept
            ]
        if related_to:
            claims[self.related_concept_property_id] = [
                _item_claim(self.related_concept_property_id, rid) for rid in related_to
            ]
        if concept.definition:
            claims[self.definition_property_id] = [
                _string_claim(self.definition_property_id, concept.definition)
            ]
        if wikidata_id:
            claims[self.wikidata_id_property_id] = [
                _string_claim(self.wikidata_id_property_id, wikidata_id)
            ]
        if claims:
            data["claims"] = claims

        response = await client.post(
            url=self.api_url,
            data={
                "action": "wbeditentity",
                "new": "item",
                "format": "json",
                "token": self._csrf_token,
                "data": json.dumps(data, ensure_ascii=False),
            },
        )
        response.raise_for_status()
        response_data = response.json()

        if "error" in response_data:
            raise HTTPError(
                f"Error creating concept '{concept.preferred_label}': {response_data['error']}"
            )

        new_id = WikibaseID(response_data["entity"]["id"])
        logger.info("Created concept '%s' with ID %s", concept.preferred_label, new_id)
        return new_id

    @async_to_sync
    async def create_concept(
        self,
        concept: Concept,
        subconcept_of: list[WikibaseID] | None = None,
        has_subconcept: list[WikibaseID] | None = None,
        related_to: list[WikibaseID] | None = None,
        wikidata_id: str | None = None,
    ) -> WikibaseID:
        """
        Create a new item in Wikibase from a Concept and return its ID.

        Args:
            concept: Provides the preferred label, description, and alternative labels
            subconcept_of: Parent concept IDs (sets the subconcept_of property)
            has_subconcept: Child concept IDs (sets the has_subconcept property)
            related_to: Related concept IDs (sets the related_concept property)
            wikidata_id: Optional Wikidata QID to record on the item (e.g. "Q889")

        Returns:
            The WikibaseID of the newly created item
        """
        return await self.create_concept_async(
            concept, subconcept_of, has_subconcept, related_to, wikidata_id
        )

    @retry(
        stop=stop_after_attempt(MAX_RETRIES),
        wait=wait_exponential_jitter(initial=RETRY_INITIAL_WAIT, max=RETRY_MAX_WAIT),
        retry=retry_if_exception_type((HTTPStatusError, ReadTimeout)),
    )
    async def add_claim_async(
        self,
        entity_id: WikibaseID,
        property_id: str,
        target_id: WikibaseID,
    ) -> None:
        """
        Add a claim to an existing Wikibase entity

        The value of the claim should be another Wikibase entity.

        Args:
            entity_id: The entity to update
            property_id: The property ID of the claim
            target_id: The entity to use as the claim value
        """
        client = await self._get_client()

        response = await client.post(
            url=self.api_url,
            data={
                "action": "wbcreateclaim",
                "format": "json",
                "entity": str(entity_id),
                "property": property_id,
                "snaktype": "value",
                "value": json.dumps(
                    {
                        "entity-type": "item",
                        "numeric-id": WikibaseID(str(target_id)).numeric,
                        "id": str(target_id),
                    }
                ),
                "token": self._csrf_token,
            },
        )
        response.raise_for_status()
        response_data = response.json()

        if "error" in response_data:
            raise HTTPError(
                f"Error adding claim {property_id} on {entity_id}: {response_data['error']}"
            )

        logger.debug("Added claim %s -[%s]-> %s", entity_id, property_id, target_id)

    @async_to_sync
    async def add_claim(
        self,
        entity_id: WikibaseID,
        property_id: str,
        target_id: WikibaseID,
    ) -> None:
        """
        Add a claim to an existing Wikibase entity.

        The value of the claim should be another Wikibase entity.

        Args:
            entity_id: The entity to update
            property_id: The property ID of the claim
            target_id: The entity to use as the claim value
        """
        return await self.add_claim_async(entity_id, property_id, target_id)


WikibaseConfig = NamedTuple(
    "WikibaseConfig",
    [
        ("username", str),
        ("password", SecretStr),
        ("url", str),
    ],
)
