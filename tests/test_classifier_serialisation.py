import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

from knowledge_graph.classifier.classifier import Classifier
from knowledge_graph.classifier.keyword import KeywordClassifier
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

GOLDEN_KEYWORD_CLASSIFIER = (
    Path(__file__).parent / "fixtures" / "saved_classifiers" / "keyword_classifier_v1"
)

SAMPLE_TEXTS = [
    "Greenhouse gases and CO2 were measured.",
    "GHG emissions fell, but natural gas prices rose.",
    "The greenhouse-gas inventory covers CO₂ only.",
    "Nothing relevant here.",
]


@pytest.fixture
def concept() -> Concept:
    return Concept(
        wikibase_id=WikibaseID("Q123"),
        preferred_label="greenhouse gas",
        alternative_labels=["GHG", "CO₂"],
        negative_labels=["natural gas"],
        description="Gases which trap heat in the atmosphere",
    )


def span_positions(classifier: Classifier) -> list[list[tuple[int, int]]]:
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
]


@pytest.mark.parametrize("make_classifier", SAVEABLE_CLASSIFIERS)
def test_whether_a_classifier_survives_a_round_trip(tmp_path, concept, make_classifier):
    original = make_classifier(concept)
    original.save(tmp_path / "classifier")

    loaded = Classifier.load(tmp_path / "classifier")

    assert type(loaded) is type(original)
    assert loaded.id == original.id
    assert loaded._init_args() == original._init_args()
    assert span_positions(loaded) == span_positions(original)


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

    assert Classifier.load(tmp_path / "classifier").extra == "saved"
