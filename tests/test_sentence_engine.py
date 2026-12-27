"""Tests for ASL-confusion-aware autocomplete, spell correction, and sentence polishing."""

from __future__ import annotations

from backend.sentence_engine import correct_word, polish_sentence, suggest_words


def test_suggest_words_prefix() -> None:
    sugs = suggest_words("HEL", limit=4)
    assert "HELP" in sugs or "HELLO" in sugs


def test_correct_word_asl_typos() -> None:
    assert correct_word("HELO") == "HELLO"
    assert correct_word("THAMK") == "THANK"
    assert correct_word("THNK") in {"THANK", "THINK"}
    assert correct_word("HELLO") == "HELLO"


def test_polish_contractions_and_punctuation() -> None:
    res = polish_sentence(["IM", "FINE"], finalize=True)
    assert res["polished_sentence"] == "I'm fine."

    q = polish_sentence(["HOW", "ARE", "YOU"], finalize=True)
    assert q["polished_sentence"] == "How are you?"


def test_polish_with_partial_word() -> None:
    res = polish_sentence(["HELLO"], current_word="FRIE", finalize=False)
    assert res["polished_sentence"].startswith("Hello frie")
    assert "FRIEND" in res["suggestions"]
