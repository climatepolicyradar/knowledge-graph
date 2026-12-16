import asyncio

import pytest

from knowledge_graph.classifier.large_language_model import (
    LLMClassifierPrompt,
    build_llm_classifier_prompt_async,
    build_system_prompt_template,
    format_scope_notes,
    labelling_principles_version,
)
from knowledge_graph.concept import Concept
from knowledge_graph.identifiers import Identifier, StatementRank, WikibaseID
from knowledge_graph.wikibase import WikibaseSession


def test_build_system_prompt_template__keeps_braces_and_fills_concept():
    template = build_system_prompt_template(["Label {braces} literally."])
    prompt = LLMClassifierPrompt(system_prompt_template=template)
    concept = Concept(wikibase_id=WikibaseID("Q8"), preferred_label="greenhouse gas")

    formatted = prompt.format(concept)

    assert "Label {braces} literally." in formatted
    assert "greenhouse gas" in formatted
    assert "<labelling_principles>" in formatted


def test_parsed_html_to_prompt_text__strips_provenance_lines():
    data = {
        "parse": {
            "text": {"*": "<h3>Principle</h3><p>Since 2024-08-01</p><p>Label it.</p>"}
        }
    }

    text = WikibaseSession._parsed_html_to_prompt_text(data, "Help:Test")

    assert "Since 2024" not in text
    assert "Label it." in text


def test_parsed_html_to_prompt_text__raises_for_missing_page():
    data = {"error": {"code": "missingtitle", "info": "The page doesn't exist."}}

    with pytest.raises(ValueError, match="Help:Missing"):
        WikibaseSession._parsed_html_to_prompt_text(data, "Help:Missing")


def test_labelling_principles_version__is_stable_and_changes_with_text():
    version = labelling_principles_version("Label it.")

    assert version == labelling_principles_version("Label it.")
    assert version != labelling_principles_version("Label it!")
    assert isinstance(version, Identifier)


class _FakeWikibase:
    async def get_help_page_text_async(self, page_title: str) -> str:
        return f"Principles from {page_title}."


def test_build_llm_classifier_prompt__uses_page_and_only_preferred_scope_notes():
    concept = Concept(
        preferred_label="permits and licenses",
        wikibase_id=WikibaseID("Q1283"),
        scope_notes=[
            (
                StatementRank.PREFERRED,
                "EXCLUDE: Everyday 'permit', e.g. {where conditions permit}.",
            ),
            (StatementRank.NORMAL, "NOTE: A rule being tested."),
            (StatementRank.DEPRECATED, "INCLUDE: An old rule."),
        ],
    )

    prompt = asyncio.run(build_llm_classifier_prompt_async(concept, _FakeWikibase()))
    formatted = prompt.format(concept)

    assert "Principles from Help:Labelling principles." in formatted
    assert "EXCLUDE: Everyday 'permit', e.g. {where conditions permit}." in formatted
    assert "A rule being tested" not in formatted
    assert "An old rule" not in formatted
    assert prompt.principles_version == labelling_principles_version(
        "Principles from Help:Labelling principles."
    )


def test_build_llm_classifier_prompt__no_guidelines_without_preferred_scope_notes():
    concept = Concept(
        preferred_label="permits and licenses",
        scope_notes=[(StatementRank.NORMAL, "NOTE: A rule being tested.")],
    )

    prompt = asyncio.run(build_llm_classifier_prompt_async(concept, _FakeWikibase()))

    assert prompt.labelling_guidelines is None
    assert "<labelling_guidelines>" not in prompt.format(concept)


def test_format_scope_notes__none_when_empty():
    assert format_scope_notes([]) is None
