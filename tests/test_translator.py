"""Tests for the conversational ASL gloss-to-English translator."""

import pytest

from backend.translator import translate_gloss_to_english


@pytest.mark.parametrize(
    "glosses, finalize, expected",
    [
        (["HELLO", "HOW", "YOU"], True, "Hello! How are you?"),
        (["HELLO", "MY", "NAME", "ALEX"], True, "Hello! My name is Alex."),
        (["GOOD", "MORNING", "FRIEND"], True, "Good morning, friend!"),
        (["NICE", "MEET", "YOU"], True, "Nice to meet you!"),
        (["ME", "HUNGRY", "WANT", "EAT"], True, "I am hungry and want to eat."),
        (["ME", "TIRED", "NEED", "SLEEP"], True, "I am tired and need to sleep."),
        (["PLEASE", "HELP", "ME", "THANK YOU"], True, "Please help me. Thank you!"),
        (["WHERE", "BATHROOM"], True, "Where is the bathroom?"),
        (["WHAT", "YOU", "NAME"], True, "What is your name?"),
        (["WHAT", "TIME"], True, "What time is it?"),
        (["YOU", "WANT", "COFFEE"], True, "Do you want coffee?"),
        (["YOU", "NEED", "HELP"], True, "Do you need help?"),
        (["YESTERDAY", "ME", "GO", "SCHOOL"], True, "Yesterday, I went to school."),
        (["TOMORROW", "ME", "GO", "HOSPITAL"], True, "Tomorrow, I will go to the hospital."),
        (["ME", "NOT", "UNDERSTAND"], True, "I don't understand."),
        (["ME", "NOT", "HUNGRY"], True, "I am not hungry."),
        (["MY", "FRIEND", "DOCTOR"], True, "My friend is a doctor."),
        (["WHO", "YOU"], True, "Who are you?"),
        (["NO", "THANK YOU"], True, "No, thank you."),
        (["HELLO", "HELLO", "THANK YOU"], True, "Hello! Thank you!"),
        ([], True, ""),
    ],
)
def test_conversational_translations(glosses, finalize, expected):
    res = translate_gloss_to_english(glosses, finalize=finalize)
    assert res["translation"] == expected
