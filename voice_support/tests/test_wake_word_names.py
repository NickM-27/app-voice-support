"""Which wake word a satellite's name for it resolves to."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))

from voice.kaldi.config import ServiceConfig  # noqa: E402

OKAY_NABU = SimpleNamespace(id="okay_nabu")
HEY_JARVIS = SimpleNamespace(id="hey_jarvis")
JARVIS = SimpleNamespace(id="jarvis")


def config() -> ServiceConfig:
    """The names wake.yaml gives, each spelled as given and normalized."""
    by_name = {
        "okay_nabu": OKAY_NABU,
        "ok_nabu": OKAY_NABU,
        "okay nabu": OKAY_NABU,
        "hey_jarvis": HEY_JARVIS,
        "hey jarvis": HEY_JARVIS,
        "jarvis": JARVIS,
    }
    return ServiceConfig(models={}, wake_words={}, by_name=by_name)


def test_a_name_it_has_resolves_as_before():
    assert config().resolve("okay nabu") is OKAY_NABU
    assert config().resolve("OK-Nabu") is OKAY_NABU


def test_a_name_with_more_text_resolves_to_the_wake_word_in_it():
    assert config().resolve("Internal - MWW - Okay Nabu") is OKAY_NABU
    assert config().resolve("Download - OWW - OK Nabu") is OKAY_NABU


def test_the_wake_word_with_most_words_wins():
    assert config().resolve("Internal - MWW - Hey Jarvis") is HEY_JARVIS
    assert config().resolve("Internal - MWW - Jarvis") is JARVIS


def test_only_whole_words_count():
    assert config().resolve("okaynabu") is None
    assert config().resolve("Internal - MWW - Hey Jarvisson") is None
