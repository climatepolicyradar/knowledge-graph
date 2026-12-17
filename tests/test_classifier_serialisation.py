import json
import subprocess
import sys
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest
import torch
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
from transformers import (
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    BertConfig,
    PreTrainedTokenizerFast,
)

from knowledge_graph.classifier import large_language_model
from knowledge_graph.classifier.autollm import AutoLLMClassifier
from knowledge_graph.classifier.bert_based import BertBasedClassifier
from knowledge_graph.classifier.bert_token_classifier import (
    ID2LABEL,
    BertTokenClassifier,
)
from knowledge_graph.classifier.classifier import (
    Classifier,
    ProbabilityCapableClassifier,
)
from knowledge_graph.classifier.keyword import KeywordClassifier
from knowledge_graph.classifier.large_language_model import (
    BaseLLMClassifier,
    LLMClassifier,
    LLMClassifierPrompt,
    LocalLLMClassifier,
    build_system_prompt_template,
)
from knowledge_graph.classifier.serialisation import (
    CLASSIFIER_MODULES,
    CONCEPT_FILENAME,
    CONFIG_FILENAME,
    FORMAT_VERSION,
    ClassifierConfig,
    Provenance,
    get_classifier_class,
)
from knowledge_graph.concept import Concept
from knowledge_graph.identifiers import WikibaseID
from knowledge_graph.labelled_passage import LabelledPassage
from knowledge_graph.version import Version

SAVED_CLASSIFIER_FIXTURES = Path(__file__).parent / "fixtures" / "saved_classifiers"
GOLDEN_KEYWORD_CLASSIFIER = SAVED_CLASSIFIER_FIXTURES / "keyword_classifier_v1"
GOLDEN_LLM_CLASSIFIER = SAVED_CLASSIFIER_FIXTURES / "llm_classifier_v1"
GOLDEN_BERT_CLASSIFIERS = [
    pytest.param(
        SAVED_CLASSIFIER_FIXTURES / "bert_classifier_v1",
        BertBasedClassifier,
        [0.499236, 0.499302, 0.500072, 0.499807],
        id="bert",
    ),
    pytest.param(
        SAVED_CLASSIFIER_FIXTURES / "bert_token_classifier_v1",
        BertTokenClassifier,
        [0.695814, 0.690353, 0.692203, 0.672771],
        id="bert-token",
    ),
]

LLM_PROMPT = LLMClassifierPrompt(
    system_prompt_template=build_system_prompt_template(
        ["Tag mentions of the concept."]
    ),
    labelling_guidelines="- Tag named gases, not general pollution",
    principles_version="abcd1234",
)

SAMPLE_TEXTS = [
    "Greenhouse gases and CO2 were measured.",
    "GHG emissions fell, but natural gas prices rose.",
    "The greenhouse-gas inventory covers CO₂ only.",
    "Nothing relevant here.",
]


@pytest.fixture(autouse=True)
def openrouter_api_key(monkeypatch):
    # LLM classifiers build their agent in __init__, which needs a key to be set
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key-not-to-be-saved")


@pytest.fixture
def concept() -> Concept:
    return Concept(
        wikibase_id=WikibaseID("Q123"),
        preferred_label="greenhouse gas",
        alternative_labels=["GHG", "CO₂"],
        negative_labels=["natural gas"],
        description="Gases which trap heat in the atmosphere",
    )


def tag_ghg(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    request = messages[-1]
    assert isinstance(request, ModelRequest)
    user_prompt = request.parts[-1]
    assert isinstance(user_prompt, UserPromptPart) and isinstance(
        user_prompt.content, str
    )
    marked_up_text = user_prompt.content.replace("GHG", "<concept>GHG</concept>")
    if info.output_tools:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name, {"marked_up_text": marked_up_text}
                )
            ]
        )
    return ModelResponse(parts=[TextPart(marked_up_text)])


def make_tiny_bert_classifier(
    classifier_class: type[BertBasedClassifier] | type[BertTokenClassifier],
    concept: Concept,
    max_length: int | None = None,
) -> BertBasedClassifier | BertTokenClassifier:
    """A trained BERT classifier with a tiny random model, so nothing is downloaded."""
    pre_tokenizer = pre_tokenizers.Whitespace()
    words = sorted(
        {
            word
            for text in SAMPLE_TEXTS
            for word, _ in pre_tokenizer.pre_tokenize_str(text.lower())
        }
    )
    vocab = {word: index for index, word in enumerate(["[PAD]", "[UNK]", *words])}
    backend_tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend_tokenizer.normalizer = normalizers.Lowercase()
    backend_tokenizer.pre_tokenizer = pre_tokenizer

    model_config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
    )
    if classifier_class is BertTokenClassifier:
        model_config.id2label = ID2LABEL
        model = AutoModelForTokenClassification.from_config(model_config)
    else:
        model = AutoModelForSequenceClassification.from_config(model_config)

    classifier = classifier_class(
        concept,
        model_name="tiny-test-bert",
        download_pretrained_model_on_init=False,
        max_length=max_length,
    )
    classifier.model = model
    classifier.tokenizer = PreTrainedTokenizerFast(  # type: ignore[assignment]
        tokenizer_object=backend_tokenizer, unk_token="[UNK]", pad_token="[PAD]"
    )
    classifier.move_model_to_device()
    # What fit() sets once the model is trained
    classifier.is_fitted = True
    classifier._random_id_component = "12345"
    return classifier


def predictions(classifier: Classifier) -> list:
    if isinstance(classifier, ProbabilityCapableClassifier):
        # A random model's spans depend on where its scores fall against a threshold,
        # so the scores themselves are compared
        return classifier.predict_proba_batch(SAMPLE_TEXTS)
    # pydantic-ai's "test" model never tags anything, so LLM predictions would
    # always be empty and the round-trip comparison would prove nothing
    model_override = (
        classifier.agent.override(model=FunctionModel(tag_ghg))
        if isinstance(classifier, BaseLLMClassifier)
        else nullcontext()
    )
    with model_override:
        return [
            [(span.start_index, span.end_index) for span in spans]
            for spans in classifier.predict(SAMPLE_TEXTS)
        ]


# Every saveable classifier must pass the shared tests below. Add a factory here when a
# new class learns to save.
SAVEABLE_CLASSIFIERS = [
    pytest.param(
        lambda concept: KeywordClassifier(concept),
        id="keyword",
    ),
    pytest.param(
        lambda concept: KeywordClassifier(
            concept, fold_subscripts=False, match_word_forms=False
        ),
        id="keyword-no-folding",
    ),
    pytest.param(
        lambda concept: KeywordClassifier(
            concept, fold_subscripts=True, match_word_forms=False
        ),
        id="keyword-no-word-forms",
    ),
    # pydantic-ai's offline "test" model, so predictions don't call a real LLM
    pytest.param(
        lambda concept: LLMClassifier(
            concept, model_name="test", system_prompt_template=LLM_PROMPT
        ),
        id="llm",
    ),
    pytest.param(
        lambda concept: LLMClassifier(
            concept,
            model_name="test",
            system_prompt_template=LLM_PROMPT,
            random_seed=7,
            temperature=0.7,
            structured_output=False,
        ),
        id="llm-custom-settings",
    ),
    pytest.param(
        lambda concept: AutoLLMClassifier(
            concept, model_name="test", system_prompt_template=LLM_PROMPT
        ),
        id="autollm",
    ),
    pytest.param(
        lambda concept: make_tiny_bert_classifier(BertBasedClassifier, concept),
        id="bert",
    ),
    pytest.param(
        lambda concept: make_tiny_bert_classifier(BertTokenClassifier, concept),
        id="bert-token",
    ),
    # Pickles from before max_length existed convert with 512 rather than the default
    pytest.param(
        lambda concept: make_tiny_bert_classifier(
            BertBasedClassifier, concept, max_length=512
        ),
        id="bert-max-length-512",
    ),
]


@pytest.mark.parametrize("make_classifier", SAVEABLE_CLASSIFIERS)
def test_whether_a_classifier_survives_a_round_trip(tmp_path, concept, make_classifier):
    original = make_classifier(concept)
    original.save(tmp_path / "classifier")

    loaded = Classifier.load(tmp_path / "classifier")

    assert type(loaded) is type(original)
    assert loaded.id == original.id
    assert loaded._init_args() == original._init_args()
    assert loaded.is_fitted == original.is_fitted
    original_predictions = predictions(original)
    assert any(original_predictions), "Matching empty predictions would prove nothing"
    assert predictions(loaded) == original_predictions


@pytest.mark.parametrize("make_classifier", SAVEABLE_CLASSIFIERS)
def test_whether_a_saved_classifier_is_only_plain_data(
    tmp_path, concept, make_classifier
):
    original = make_classifier(concept)
    original.save(tmp_path / "classifier")

    saved_files = [
        path for path in (tmp_path / "classifier").rglob("*") if path.is_file()
    ]
    assert {CONFIG_FILENAME, CONCEPT_FILENAME} <= {path.name for path in saved_files}
    assert not [path for path in saved_files if path.suffix in {".pickle", ".pkl"}]

    config = json.loads(
        (tmp_path / "classifier" / CONFIG_FILENAME).read_text(encoding="utf-8")
    )
    assert config["format_version"] == FORMAT_VERSION
    assert config["class_name"] == original.name
    assert config["wikibase_id"] == "Q123"


@pytest.mark.parametrize("make_classifier", SAVEABLE_CLASSIFIERS)
def test_whether_labelled_passages_are_left_out_of_the_saved_concept(
    tmp_path, concept, make_classifier
):
    concept.labelled_passages = [
        LabelledPassage(id="1", text="greenhouse gas", spans=[])
    ]
    original = make_classifier(concept)
    original.save(tmp_path / "classifier")

    saved_concept = json.loads(
        (tmp_path / "classifier" / CONCEPT_FILENAME).read_text(encoding="utf-8")
    )
    assert saved_concept["labelled_passages"] == []
    # Stripping the passages mustn't change the classifier's ID
    assert Classifier.load(tmp_path / "classifier").id == original.id


@pytest.mark.parametrize("make_classifier", SAVEABLE_CLASSIFIERS)
def test_whether_a_prediction_threshold_survives_a_round_trip(
    tmp_path, concept, make_classifier
):
    original = make_classifier(concept).set_prediction_threshold(0.7)
    original.save(tmp_path / "classifier")

    loaded = Classifier.load(tmp_path / "classifier")

    assert loaded.prediction_threshold == 0.7
    assert loaded.id == original.id


@pytest.mark.parametrize("make_classifier", SAVEABLE_CLASSIFIERS)
def test_whether_a_version_survives_a_round_trip(tmp_path, concept, make_classifier):
    original = make_classifier(concept)
    original.version = Version("v3")
    original.save(tmp_path / "classifier")

    loaded = Classifier.load(tmp_path / "classifier")

    assert loaded.version == Version("v3")


# The tests below cover the base class's save and load, so one classifier type is enough


def test_whether_saving_works_when_the_package_isnt_installed(
    tmp_path, concept, monkeypatch
):
    def raise_package_not_found(package_name):
        raise PackageNotFoundError(package_name)

    monkeypatch.setattr(
        "knowledge_graph.classifier.classifier.installed_version",
        raise_package_not_found,
    )
    KeywordClassifier(concept).save(tmp_path / "classifier")

    config = json.loads(
        (tmp_path / "classifier" / CONFIG_FILENAME).read_text(encoding="utf-8")
    )
    assert config["library_version"] == "unknown"


def test_whether_loading_fails_when_the_rebuilt_id_differs(tmp_path, concept):
    KeywordClassifier(concept).save(tmp_path / "classifier")
    config_path = tmp_path / "classifier" / CONFIG_FILENAME
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["classifier_id"] = "aaaa2222"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="aaaa2222"):
        Classifier.load(tmp_path / "classifier")


@pytest.mark.parametrize(
    "field, value, error",
    [
        ("class_name", "NotAClassifier", "Unknown classifier class"),
        ("format_version", FORMAT_VERSION + 1, "format version"),
    ],
)
def test_whether_loading_fails_on_a_config_this_code_cant_read(
    tmp_path, concept, field, value, error
):
    KeywordClassifier(concept).save(tmp_path / "classifier")
    config_path = tmp_path / "classifier" / CONFIG_FILENAME
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config[field] = value
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        Classifier.load(tmp_path / "classifier")


def test_whether_saving_refuses_to_overwrite_an_existing_classifier(tmp_path, concept):
    KeywordClassifier(concept).save(tmp_path / "classifier")

    with pytest.raises(FileExistsError):
        KeywordClassifier(concept).save(tmp_path / "classifier")


def test_whether_saving_with_overwrite_replaces_an_existing_classifier(
    tmp_path, concept
):
    KeywordClassifier(concept).save(tmp_path / "classifier")
    replacement = KeywordClassifier(concept, match_word_forms=False)

    replacement.save(tmp_path / "classifier", overwrite=True)

    assert Classifier.load(tmp_path / "classifier").id == replacement.id
    assert sorted(path.name for path in tmp_path.iterdir()) == ["classifier"]


def test_whether_saving_into_an_empty_folder_works(tmp_path, concept):
    (tmp_path / "classifier").mkdir()

    KeywordClassifier(concept).save(tmp_path / "classifier")

    assert Classifier.load(tmp_path / "classifier").id == KeywordClassifier(concept).id
    assert sorted(path.name for path in tmp_path.iterdir()) == ["classifier"]


def test_whether_unregistered_subclasses_refuse_to_save(tmp_path, concept):
    # Inherits KeywordClassifier's init args, but Classifier.load wouldn't know how to
    # rebuild it, so it must not be saved under its own class name
    class UnregisteredKeywordClassifier(KeywordClassifier):
        pass

    with pytest.raises(NotImplementedError):
        UnregisteredKeywordClassifier(concept).save(tmp_path / "classifier")
    assert not (tmp_path / "classifier").exists()


def test_whether_a_keyword_classifier_saved_by_older_code_still_loads():
    """
    The committed fixture was saved by the first version of the folder format.

    If this fails, a code change has broken classifiers that are already saved.
    Don't regenerate the fixture to make it pass.
    """
    config = json.loads(
        (GOLDEN_KEYWORD_CLASSIFIER / CONFIG_FILENAME).read_text(encoding="utf-8")
    )

    loaded = Classifier.load(GOLDEN_KEYWORD_CLASSIFIER)

    assert loaded.id == config["classifier_id"]
    assert [
        sorted(span.labelled_text for span in spans)
        for spans in loaded.predict(SAMPLE_TEXTS)
    ] == [
        ["CO2", "Greenhouse gases"],
        ["GHG"],
        ["CO₂", "greenhouse-gas"],
        [],
    ]


def test_whether_loading_a_keyword_classifier_avoids_importing_torch():
    # A fresh interpreter, because other tests in this process may already have
    # imported torch
    script = (
        "import sys\n"
        "from knowledge_graph.classifier.classifier import Classifier\n"
        f"Classifier.load({str(GOLDEN_KEYWORD_CLASSIFIER)!r})\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
        "assert 'transformers' not in sys.modules, 'transformers was imported'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("class_name", CLASSIFIER_MODULES)
def test_whether_every_registered_class_can_be_saved(class_name):
    classifier_class = get_classifier_class(class_name)
    assert classifier_class._init_args is not Classifier._init_args


def test_whether_the_wandb_run_is_saved_in_the_provenance(tmp_path, concept):
    KeywordClassifier(concept).save(
        tmp_path / "classifier", wandb_run_path="climatepolicyradar/Q123/abc123"
    )

    config = ClassifierConfig.model_validate_json(
        (tmp_path / "classifier" / CONFIG_FILENAME).read_text(encoding="utf-8")
    )
    assert config.provenance.wandb_run_path == "climatepolicyradar/Q123/abc123"


def test_whether_the_saved_config_fields_are_unchanged():
    """
    Renaming or removing a field breaks classifiers which are already saved.

    If this fails on purpose, bump FORMAT_VERSION and commit a fixture saved by the
    new version, rather than only updating the fields here.
    """
    assert set(ClassifierConfig.model_fields) == {
        "format_version",
        "class_name",
        "classifier_id",
        "wikibase_id",
        "init_args",
        "state",
        "library_version",
        "provenance",
    }
    assert set(Provenance.model_fields) == {"saved_at", "wandb_run_path"}


class KeywordClassifierWithArtifacts(KeywordClassifier):
    """A keyword classifier which saves an extra file, like BERT's weights."""

    extra: str

    def _save_artifacts(self, path: Path) -> None:
        (path / "extra.txt").write_text("saved")

    @classmethod
    def _from_saved(cls, concept: Concept, config: ClassifierConfig, path: Path):
        classifier = super()._from_saved(concept, config, path)
        classifier.extra = (path / "extra.txt").read_text()
        return classifier


def test_whether_extra_files_are_saved_and_read_back(tmp_path, concept, monkeypatch):
    monkeypatch.setitem(CLASSIFIER_MODULES, "KeywordClassifierWithArtifacts", __name__)
    KeywordClassifierWithArtifacts(concept).save(tmp_path / "classifier")

    loaded = Classifier.load(tmp_path / "classifier")
    assert isinstance(loaded, KeywordClassifierWithArtifacts)
    assert loaded.extra == "saved"


# LocalLLM always calls Ollama to predict, so it's tested here rather than in
# SAVEABLE_CLASSIFIERS


def test_whether_a_local_llm_classifier_survives_a_round_trip(
    tmp_path, concept, monkeypatch
):
    # __init__ checks Ollama is running
    monkeypatch.setattr(large_language_model.httpx, "get", lambda *args, **kwargs: None)
    original = LocalLLMClassifier(concept, system_prompt_template=LLM_PROMPT)
    original.save(tmp_path / "classifier")

    loaded = Classifier.load(tmp_path / "classifier")

    assert type(loaded) is LocalLLMClassifier
    assert loaded.id == original.id
    assert loaded._init_args() == original._init_args()


def test_whether_an_optimised_autollm_prompt_is_saved(tmp_path, concept):
    classifier = AutoLLMClassifier(
        concept, model_name="test", system_prompt_template=LLM_PROMPT
    )
    optimised_prompt = LLM_PROMPT.model_copy(
        update={"labelling_guidelines": "- Optimised guidelines"}
    )
    # What fit() does with the best trial
    classifier.system_prompt_template = optimised_prompt
    classifier.system_prompt = optimised_prompt.format(concept)
    classifier.save(tmp_path / "classifier")

    loaded = Classifier.load(tmp_path / "classifier")

    assert isinstance(loaded, AutoLLMClassifier)
    assert loaded.system_prompt_template == optimised_prompt
    assert loaded.id == classifier.id


def test_whether_the_api_key_is_never_saved(tmp_path, concept):
    LLMClassifier(concept, system_prompt_template=LLM_PROMPT).save(
        tmp_path / "classifier"
    )

    for saved_file in (tmp_path / "classifier").rglob("*"):
        assert "sk-or-test-key" not in saved_file.read_text(encoding="utf-8")


def test_whether_an_llm_classifier_saved_by_older_code_still_loads():
    """
    The committed fixture was saved by the first version of the folder format.

    If this fails, a code change has broken classifiers that are already saved.
    Don't regenerate the fixture to make it pass.
    """
    config = json.loads(
        (GOLDEN_LLM_CLASSIFIER / CONFIG_FILENAME).read_text(encoding="utf-8")
    )

    loaded = Classifier.load(GOLDEN_LLM_CLASSIFIER)

    assert isinstance(loaded, LLMClassifier)
    assert loaded.id == config["classifier_id"]
    # The prompt is saved data, so later edits to the prompt code don't change it
    assert (
        loaded.system_prompt_template.model_dump()
        == config["init_args"]["system_prompt_template"]
    )
    assert loaded.system_prompt == config["state"]["system_prompt"]


def test_whether_changing_how_prompts_are_formatted_keeps_saved_llm_classifiers_loading(
    tmp_path, concept, monkeypatch
):
    original = LLMClassifier(
        concept, model_name="test", system_prompt_template=LLM_PROMPT
    )
    original.save(tmp_path / "classifier")
    monkeypatch.setattr(
        LLMClassifierPrompt, "format", lambda self, concept: "A reworded prompt"
    )

    loaded = Classifier.load(tmp_path / "classifier")

    assert isinstance(loaded, LLMClassifier)
    assert loaded.id == original.id
    sent_system_prompts = []

    def record_system_prompt(
        messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        request = messages[0]
        assert isinstance(request, ModelRequest)
        sent_system_prompts.extend(
            part.content for part in request.parts if isinstance(part, SystemPromptPart)
        )
        return tag_ghg(messages, info)

    with loaded.agent.override(model=FunctionModel(record_system_prompt)):
        loaded.predict("GHG emissions")
    assert sent_system_prompts == [original.system_prompt]
    assert loaded.get_variant().system_prompt == original.system_prompt


@pytest.mark.parametrize("classifier_class", [BertBasedClassifier, BertTokenClassifier])
def test_whether_saving_a_bert_dropout_variant_is_refused(
    tmp_path, concept, classifier_class
):
    variant = make_tiny_bert_classifier(classifier_class, concept)
    # What get_variant sets, without it downloading the base model
    variant._use_dropout_during_inference = True

    with pytest.raises(ValueError, match="Dropout variants can't be saved"):
        variant.save(tmp_path / "classifier")
    assert not (tmp_path / "classifier").exists()


def test_whether_loading_a_bert_classifier_refuses_missing_weights(tmp_path, concept):
    make_tiny_bert_classifier(BertBasedClassifier, concept).save(
        tmp_path / "classifier"
    )
    weights_path = tmp_path / "classifier" / "model" / "model.safetensors"
    weights = load_file(weights_path)
    save_file(
        {
            name: tensor
            for name, tensor in weights.items()
            if not name.startswith("classifier.")
        },
        weights_path,
        metadata={"format": "pt"},
    )

    # Hugging Face would otherwise load a random classification head under the same ID
    with pytest.raises(ValueError, match="classifier.weight"):
        Classifier.load(tmp_path / "classifier")


def test_whether_loading_a_bert_classifier_refuses_pickled_weights(tmp_path, concept):
    original = make_tiny_bert_classifier(BertBasedClassifier, concept)
    original.save(tmp_path / "classifier")
    model_folder = tmp_path / "classifier" / "model"
    # torch.save pickles, which is how Hugging Face's older .bin weights are stored
    torch.save(original.model.state_dict(), model_folder / "pytorch_model.bin")
    (model_folder / "model.safetensors").unlink()

    with pytest.raises(OSError, match="safetensors"):
        Classifier.load(tmp_path / "classifier")


@pytest.mark.parametrize(
    "fixture_path, classifier_class, expected_probabilities", GOLDEN_BERT_CLASSIFIERS
)
def test_whether_a_bert_classifier_saved_by_older_code_still_loads(
    fixture_path, classifier_class, expected_probabilities
):
    """
    The committed fixtures were saved by the first version of the folder format.

    If this fails, a code change has broken classifiers that are already saved.
    Don't regenerate the fixtures to make it pass.
    """
    config = json.loads((fixture_path / CONFIG_FILENAME).read_text(encoding="utf-8"))

    loaded = Classifier.load(fixture_path)

    assert type(loaded) is classifier_class
    assert isinstance(loaded, ProbabilityCapableClassifier)
    assert loaded.id == config["classifier_id"]
    assert loaded.is_fitted
    # Matching the saved model's scores proves its weights were loaded, rather than
    # a freshly initialised model
    assert loaded.predict_proba_batch(SAMPLE_TEXTS) == pytest.approx(
        expected_probabilities, abs=1e-5
    )
