import asyncio
import json
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Optional, Sequence

import httpx
import nest_asyncio
from pydantic import BaseModel, Field, ValidationError, field_validator
from pydantic_ai import Agent
from pydantic_ai.agent import AgentRunResult
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings
from typing_extensions import Self

from knowledge_graph.classifier.classifier import (
    Classifier,
    VariantEnabledClassifier,
    ZeroShotClassifier,
)
from knowledge_graph.classifier.serialisation import ClassifierConfig
from knowledge_graph.concept import Concept
from knowledge_graph.energy import track_llm_energy_usage
from knowledge_graph.identifiers import ClassifierID, Identifier
from knowledge_graph.span import Span, SpanXMLConceptFormattingError
from knowledge_graph.utils import get_logger

if TYPE_CHECKING:
    from knowledge_graph.wikibase import WikibaseSession


class LLMResponse(BaseModel):
    """The response from the LLM"""

    marked_up_text: str = Field(
        description="The input text, reproduced exactly as it was given, with supplemental </ concept> tags where appropriate"
    )
    reasoning: str | None = Field(
        None,
        description="Justification for why the concept was identified in the supplied text, or why not",
    )


LABELLING_PRINCIPLES_PAGE = "Help:Labelling principles"

PROMPT_PREAMBLE = """
You are a specialist analyst, tasked with identifying mentions of concepts in policy documents.
These documents are mostly drawn from a climate and development context.
You will mark up references to concepts with XML tags.

First, carefully review the following description of the concept:

<concept_description>
{concept_description}
</concept_description>
"""

LABELLING_PRINCIPLES_INTRO = (
    "Apply the following labelling principles. They are the same principles our "
    "expert human labellers follow."
)

OUTPUT_FORMAT_INSTRUCTIONS = """
Output format (required, so that your answer can be parsed):

1. Surround each identified mention with <concept> tags.
2. If the passage contains multiple instances, each one should be tagged separately.
3. If the passage does not contain any instances, it should be reproduced exactly as given, without any additional tags.
4. If the entire passage refers to the concept without specific mentions, the entire passage should be wrapped in a <concept> tag.
5. The input text must be reproduced exactly, down to the last character, even if this means typos or other minor formatting issues, only adding concept tags.
"""

SCOPE_NOTES_INTRO = (
    "Concept-specific rules (scope notes). INCLUDE: what counts as the concept. "
    "EXCLUDE: what doesn't. NOTE: how to handle tricky cases. Where these differ from "
    "the general labelling principles, follow these rules."
)


class LLMClassifierPrompt(BaseModel):
    """
    A prompt for classification.

    Decomposed into parts for more transparent iteration and validation.
    """

    system_prompt_template: Annotated[
        str,
        Field(
            description=(
                "The unformatted system prompt for the LLM. Needs to be able to be populated with {concept_description} parameter."
            )
        ),
    ]
    labelling_guidelines: Annotated[
        str | None,
        Field(
            description=(
                "Optional concept-specific labelling guidelines to be appended to the system prompt template. "
                "Should contain numbered or bullet lists about what to tag, and *not* to tag as the concept. "
                "Might also contain a preamble."
            )
        ),
    ] = None
    principles_version: Annotated[
        str | None,
        Field(
            description=(
                "Content hash of the labelling principles text this prompt was built "
                "from (see labelling_principles_version)"
            )
        ),
    ] = None

    @field_validator("system_prompt_template", mode="after")
    @classmethod
    def validate_system_prompt_template(cls, value: str) -> str:
        """Validate that the system prompt template contains required replacement fields (in {})."""

        if "{concept_description}" not in value:
            raise ValueError("System prompt must contain {concept_description}")

        return value

    def format(self, concept: Concept) -> str:
        """Return the prompt formatted with details from the concept, with labelling guidelines appended if available."""
        formatted = self.system_prompt_template.format(
            concept_description=concept.to_markdown(include_example_passages=False)
        )
        if self.labelling_guidelines:
            formatted += f"\n\n<labelling_guidelines>\n{self.labelling_guidelines}\n</labelling_guidelines>"
        return formatted


def _escape_braces(text: str) -> str:
    """Escape braces so wiki text survives str.format() in LLMClassifierPrompt.format."""
    return text.replace("{", "{{").replace("}", "}}")


def labelling_principles_version(principles_text: str) -> Identifier:
    """
    Identify a version of the labelling principles by its content.

    Generated from the rendered text the LLM sees, so the same text always gives the
    same version and any edit that changes the prompt gives a new one.
    """
    return Identifier.generate(principles_text)


def build_system_prompt_template(principles_pages: Sequence[str]) -> str:
    """Combine the code-owned preamble and output rules with help page content (already fetched)."""
    body = "\n\n".join(_escape_braces(page) for page in principles_pages)
    return (
        PROMPT_PREAMBLE
        + f"\n{LABELLING_PRINCIPLES_INTRO}\n\n<labelling_principles>\n{body}\n</labelling_principles>\n"
        + OUTPUT_FORMAT_INSTRUCTIONS
    )


def format_scope_notes(scope_notes: Sequence[str]) -> str | None:
    """Render scope notes as the prompt's concept-specific guidelines, or None if there are none."""
    if not scope_notes:
        return None
    return SCOPE_NOTES_INTRO + "\n\n" + "\n".join(f"- {note}" for note in scope_notes)


async def build_llm_classifier_prompt_async(
    concept: Concept,
    wikibase: "WikibaseSession",
    page_titles: Sequence[str] = (LABELLING_PRINCIPLES_PAGE,),
) -> LLMClassifierPrompt:
    """
    Build an LLM classifier prompt from the concept store.

    The concept-agnostic labelling principles come from the help pages, and the
    concept-specific guidance comes from the concept's preferred scope notes. The role
    preamble and the output-format rules stay in code, because the response parser
    depends on them, but they are not useful for humans.

    :param concept: the concept, fetched from Wikibase (so its scope notes are set)
    :param wikibase: session used to fetch the help pages
    :param page_titles: help pages to include, in order
    """
    pages = [await wikibase.get_help_page_text_async(t) for t in page_titles]
    return LLMClassifierPrompt(
        system_prompt_template=build_system_prompt_template(pages),
        labelling_guidelines=format_scope_notes(concept.preferred_scope_notes),
        principles_version=labelling_principles_version("\n\n".join(pages)),
    )


class BaseLLMClassifier(Classifier, ZeroShotClassifier, VariantEnabledClassifier, ABC):
    """
    A classifier that uses an LLM to predict the presence of a concept in a text.

    Does not output prediction probabilities, so spans identified by this classifier
    will not have prediction_probability values set.
    """

    def __init__(
        self,
        concept: Concept,
        model_name: Annotated[
            str,
            Field(
                description=("The name of the model to use"),
            ),
        ],
        *,
        system_prompt_template: Annotated[
            LLMClassifierPrompt,
            Field(
                description=("The system prompt template for the LLM"),
            ),
        ],
        random_seed: Annotated[
            Optional[int],
            Field(
                description=(
                    "Random seed for the classifier. Used for reproducibility and the "
                    "ability to spawn multiple distinguishable classifiers at the same "
                    "time"
                )
            ),
        ] = 42,
        temperature: Annotated[
            float | None,
            Field(
                description=(
                    "Sampling temperature for the LLM. If None, defaults to 0.0 — "
                    "preserves the prior deterministic behaviour. Used by ensemble "
                    "strategies that want to induce variability across variants."
                )
            ),
        ] = None,
        structured_output: Annotated[
            bool,
            Field(
                description=(
                    "Whether the classifier returns reasoning alongside its output. "
                    "This may need to be disabled when using smaller models, as "
                    "pydantic-ai uses tool calling to generate structured outputs."
                )
            ),
        ] = True,
    ):
        super().__init__(concept)
        self.concept = concept
        self.model_name = model_name
        self.system_prompt_template = system_prompt_template
        self.random_seed = random_seed
        self.temperature = temperature if temperature is not None else 0.0
        self.structured_output = structured_output

        self.system_prompt = system_prompt_template.format(concept)

        self.agent = self._create_agent(structured_output)

    @abstractmethod
    def _create_agent(self, structured_output: bool = True) -> Agent:
        """Create the pydantic-ai agent for the classifier."""
        raise NotImplementedError

    @property
    def id(self) -> ClassifierID:
        """Return a deterministic, human-readable identifier for the classifier."""
        return ClassifierID.generate(
            self.name,
            self.concept.id,
            self.model_name,
            self.system_prompt,
            self.random_seed,
            self.temperature,
        )

    def _init_args(self) -> dict[str, Any]:
        """
        Return the LLM settings and prompt template, which rebuild the classifier with its concept.

        The API key comes from the environment, so it's never saved.
        """
        return {
            "model_name": self.model_name,
            "system_prompt_template": self.system_prompt_template.model_dump(),
            "random_seed": self.random_seed,
            "temperature": self.temperature,
            "structured_output": self.structured_output,
        }

    def _state(self) -> dict[str, Any]:
        """
        Add the finished prompt the classifier was evaluated with.

        Otherwise a change to the prompt formatting code would stop it loading.
        """
        return {**super()._state(), "system_prompt": self.system_prompt}

    @classmethod
    def _from_saved(
        cls, concept: Concept, config: ClassifierConfig, path: Path
    ) -> Self:
        """Rebuild the classifier around its saved prompt."""
        init_args = {
            **config.init_args,
            "system_prompt_template": LLMClassifierPrompt.model_validate(
                config.init_args["system_prompt_template"]
            ),
        }
        classifier = cls(concept, **init_args)
        classifier.system_prompt = config.state["system_prompt"]
        # The agent was built with the newly formatted prompt
        classifier.agent = classifier._create_agent(classifier.structured_output)
        return classifier

    def __hash__(self) -> int:
        """Overrides the default hash function, to enrich the hash with metadata"""
        return hash(self.id)

    def __repr__(self):
        """Return a string representation of the classifier."""
        values: dict[str, str | int | None] = {
            "model_name": self.model_name,
            "id": self.id,
        }
        if self.random_seed:
            values["random_seed"] = self.random_seed
        values_string = json.dumps(values)[1:-1].replace(": ", "=")
        return f'{self.name}("{self.concept.preferred_label}", {values_string})'

    def get_variant(self) -> Self:
        """Get a variant of the classifier, using a different random seed."""

        if self.temperature < 0.7:
            get_logger().warning(
                "LLMClassifier temperature has been set to below 0.7. This will be overridden to 0.7 when creating an ensemble, to ensure variance in the ensemble's predictions."
            )

        variant = type(self)(
            concept=self.concept,
            model_name=self.model_name,
            system_prompt_template=self.system_prompt_template,
            random_seed=random.randint(0, 1000000),
            temperature=max(self.temperature, 0.7),
            structured_output=self.structured_output,
        )
        # Keep the prompt this classifier was evaluated with, which may be a saved one
        variant.system_prompt = self.system_prompt
        variant.agent = variant._create_agent(variant.structured_output)
        return variant

    def __getstate__(self):
        """Handle pickling by removing the unpickleable agent instance."""
        state = self.__dict__.copy()
        # Remove the agent instance as it contains unpickleable components
        del state["agent"]
        return state

    def __setstate__(self, state):
        """Recreate the agent instance when unpickling."""
        self.__dict__.update(state)
        self.agent = self._create_agent(self.structured_output)

    @staticmethod
    def _check_and_nest_event_loop():
        """
        Use nest_asyncio to be able to run nested event loops.

        This is needed for the predict methods if they are running within async outer
        loops, as the pydantic-ai library uses async calls to LLM APIs.
        """

        # Check whether an event loop is already running. Python can't run nested
        # async processes, so if there's a running loop then we use `nest_asyncio` to
        # make the prediction be able to run.
        try:
            loop = asyncio.get_running_loop()
            if loop.is_running():
                nest_asyncio.apply()
        except RuntimeError:
            pass

    def _predict(self, text: str, threshold: float | None = None) -> list[Span]:
        """
        Predict whether the supplied text contains an instance of the concept.

        :param str text: The text to predict on
        :param float | None threshold: Optional prediction threshold
        :return list[Span]: A list of spans identified in the text
        """
        logger = get_logger(__name__)
        if threshold is not None:
            logger.warning(
                f"`threshold` parameter ignored - {self.__class__.__name__} does not output prediction probabilities",
            )

        self._check_and_nest_event_loop()

        try:
            response: AgentRunResult[LLMResponse | str] = self.agent.run_sync(  # type: ignore[assignment]
                text,
                model_settings=ModelSettings(
                    seed=self.random_seed if self.random_seed is not None else 42,
                    temperature=self.temperature,
                ),  # type: ignore[arg-type]
            )
            track_llm_energy_usage(self.model_name, response.usage())
            if isinstance(response.output, str):
                response.output = LLMResponse(  # type: ignore[assignment]
                    marked_up_text=response.output,
                    reasoning=None,
                )
        except (UnexpectedModelBehavior, ValidationError) as e:
            logger.warning(
                f"LLM failed to produce valid response after retries: {e}. Text: {text}"
            )
            return []

        try:
            assert isinstance(response.output, LLMResponse)
            return Span.from_xml(
                xml=response.output.marked_up_text,
                concept_id=self.concept.wikibase_id,
                labellers=[str(self)],
                input_text=text,
            )
        except (SpanXMLConceptFormattingError, ValidationError) as e:
            logger.warning(f"Prediction failed: {e}")
            return []

        except Exception as e:
            logger.warning(f"Prediction failed with unexpected exception type. {e}")
            return []

    def _predict_batch(
        self, texts: Sequence[str], threshold: float | None = None
    ) -> list[list[Span]]:
        """
        Predict whether the supplied texts contain instances of the concept.

        :param Sequence[str] texts: The texts to predict on
        :param float | None threshold: Optional prediction threshold
        :return list[list[Span]]: A list of span lists identified in each text
        """
        logger = get_logger(__name__)
        self._check_and_nest_event_loop()

        async def run_predictions():
            async_responses = [
                self.agent.run(
                    text,
                    model_settings=ModelSettings(
                        seed=self.random_seed if self.random_seed is not None else 42,
                        temperature=self.temperature,
                    ),  # type: ignore[arg-type]
                )
                for text in texts
            ]
            return await asyncio.gather(*async_responses, return_exceptions=True)

        # Create a single event loop for all batches
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        try:
            # Run all predictions in the batch in parallel
            responses: list[AgentRunResult[LLMResponse | str] | Exception] = (
                loop.run_until_complete(  # type: ignore[assignment]
                    run_predictions()
                )
            )
        finally:
            # Only close the loop if we created it
            if loop is not asyncio.get_event_loop():
                loop.close()

        batch_spans: list[list[Span]] = []

        for text, response in zip(texts, responses):
            # Handle exceptions that occurred during async execution
            if isinstance(response, Exception):
                if isinstance(response, (UnexpectedModelBehavior, ValidationError)):
                    logger.warning(
                        f"LLM failed to produce valid response after retries: {response}. "
                        f"Text: {text}"
                    )
                else:
                    logger.warning(
                        f"Prediction failed with exception: {response}. Text: {text}"
                    )
                batch_spans.append([])
                continue
            track_llm_energy_usage(self.model_name, response.usage())
            if isinstance(response.output, str):
                response.output = LLMResponse(
                    marked_up_text=response.output,
                    reasoning=None,
                )

            try:
                spans = Span.from_xml(
                    xml=response.output.marked_up_text,
                    concept_id=self.concept.wikibase_id,
                    labellers=[str(self)],
                    input_text=text,
                )
                batch_spans.append(
                    [
                        # Use the original input texts for the output spans
                        span.model_copy(update={"text": text}, deep=True)
                        for span in spans
                    ]
                )

            except (SpanXMLConceptFormattingError, ValidationError) as e:
                logger.warning(f"Prediction failed: {e}")
                batch_spans.append([])

            except Exception as e:
                logger.warning(f"Prediction failed with unexpected exception type. {e}")
                batch_spans.append([])

        return batch_spans


class LLMClassifier(BaseLLMClassifier):
    """A classifier which uses a third-party LLM to identify concept mentions in text"""

    N_RETRIES = 3

    def __init__(
        self,
        concept: Concept,
        model_name: Annotated[
            str,
            Field(
                description=(
                    "The name of the model to use. See https://ai.pydantic.dev/models/ "
                    "for a list of available models and the necessary environment "
                    "variables needed to run each."
                ),
            ),
        ] = "openrouter:openai/gpt-5",
        *,
        system_prompt_template: Annotated[
            LLMClassifierPrompt,
            Field(
                description=(
                    "The system prompt template for the LLM. Build it from the concept "
                    "store with build_llm_classifier_prompt_async"
                ),
            ),
        ],
        random_seed: Annotated[
            int,
            Field(
                description=(
                    "Random seed for the classifier. "
                    "Used for reproducibility and the ability to spawn multiple "
                    "distinguishable classifiers at the same time"
                )
            ),
        ] = 42,
        temperature: Annotated[
            float | None,
            Field(
                description=(
                    "Sampling temperature for the LLM. If None, defaults to 0.0."
                )
            ),
        ] = None,
        structured_output: Annotated[
            bool,
            Field(
                description=(
                    "Whether the classifier returns reasoning alongside its output. "
                    "This may need to be disabled when using smaller models, as "
                    "pydantic-ai uses tool calling to generate structured outputs."
                )
            ),
        ] = True,
    ):
        super().__init__(
            concept=concept,
            model_name=model_name,
            system_prompt_template=system_prompt_template,
            random_seed=random_seed,
            temperature=temperature,
            structured_output=structured_output,
        )

    def _create_agent(self, structured_output: bool = True) -> Agent:
        output_type = LLMResponse if structured_output else str

        return Agent(  # type: ignore[return-value]
            model=self.model_name,
            system_prompt=self.system_prompt,
            output_type=output_type,
            retries=self.N_RETRIES,
        )


class LocalLLMClassifier(BaseLLMClassifier):
    """
    A classifier which uses a local LLM served to identify concept mentions in text.

    This classifier interacts with a local Ollama instance, which must be running
    with the specified model downloaded. See https://ollama.com/ for more details.
    """

    def __init__(
        self,
        concept: Concept,
        model_name: Annotated[
            str,
            Field(
                description=(
                    "The name of the model to use. "
                    "See https://ollama.com/library for a list of options."
                ),
            ),
        ] = "gemma3n:e4b",
        *,
        system_prompt_template: Annotated[
            LLMClassifierPrompt,
            Field(
                description=(
                    "The system prompt template for the LLM. Build it from the concept "
                    "store with build_llm_classifier_prompt_async"
                ),
            ),
        ],
        random_seed: Annotated[
            int,
            Field(
                description=(
                    "Random seed for the classifier. "
                    "Used for reproducibility and the ability to spawn multiple "
                    "distinguishable classifiers at the same time"
                )
            ),
        ] = 42,
        temperature: Annotated[
            float | None,
            Field(
                description=(
                    "Sampling temperature for the LLM. If None, defaults to 0.0."
                )
            ),
        ] = None,
        structured_output: Annotated[
            bool,
            Field(
                description=(
                    "Whether the classifier returns reasoning alongside its output. "
                    "This may need to be disabled when using smaller models, as "
                    "pydantic-ai uses tool calling to generate structured outputs."
                )
            ),
        ] = True,
    ):
        try:
            httpx.get("http://localhost:11434", timeout=1)
        except httpx.ConnectError as e:
            raise ConnectionError(
                "Ollama isn't running! Make sure you've downloaded and are running "
                "Ollama before trying to use a local LLM classifier. "
                "See https://ollama.com/ for more details."
            ) from e
        super().__init__(
            concept=concept,
            model_name=model_name,
            system_prompt_template=system_prompt_template,
            random_seed=random_seed,
            temperature=temperature,
            structured_output=structured_output,
        )

    def _create_agent(self, structured_output: bool = True) -> Agent:
        output_type = LLMResponse if structured_output else str

        ollama_model = OpenAIChatModel(
            model_name=self.model_name,
            provider=OpenAIProvider(base_url="http://localhost:11434/v1"),
        )
        return Agent(  # type: ignore[return-value]
            model=ollama_model,
            system_prompt=self.system_prompt,
            output_type=output_type,
        )
