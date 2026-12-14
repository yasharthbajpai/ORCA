"""The on-device classifier is a 0.6B model, so what it returns is vetted hard.
These cases are real false alarms it produced on ordinary prompts."""

import json

from orca.privacy.classifier import PrivacyClassifier
from orca.privacy.detectors import SpanCategory


def parse(text, items):
    return PrivacyClassifier()._parse_response(text, json.dumps(items))


def test_ordinary_words_are_never_masked():
    # Observed live: "tell me about this folder" became "tell me about <REDACTED_1>".
    assert parse("tell me about this folder", [{"text": "this folder", "category": "other"}]) == []
    assert parse("tell me about this folder", [{"text": "this folder", "category": "person"}]) == []
    assert parse("explain how config is loaded", [{"text": "config", "category": "organization"}]) == []
    assert parse("1", [{"text": "1", "category": "person"}]) == []


def test_flagging_the_whole_message_is_rejected():
    text = "what does the main function do in app.py"
    assert parse(text, [{"text": text, "category": "address"}]) == []


def test_unknown_or_fuzzy_categories_are_ignored():
    text = "I was diagnosed last spring"
    assert parse(text, [{"text": "diagnosed", "category": "medical"}, {"text": "spring", "category": "financial"}]) == []


def test_real_names_and_addresses_still_pass():
    text = "my name is Priya Sharma and I live at 14 MG Road, Bangalore"
    spans = parse(text, [{"text": "Priya Sharma", "category": "person"}, {"text": "14 MG Road, Bangalore", "category": "address"}])
    assert [(s.text, s.category) for s in spans] == [
        ("Priya Sharma", SpanCategory.PERSON),
        ("14 MG Road, Bangalore", SpanCategory.ADDRESS),
    ]
    org = parse("I work at Acme Corp now", [{"text": "Acme Corp", "category": "organization"}])
    assert org and org[0].category == SpanCategory.ORGANIZATION


def test_hallucinated_text_and_junk_json_are_dropped():
    assert parse("hello there", [{"text": "Priya Sharma", "category": "person"}]) == []
    assert PrivacyClassifier()._parse_response("x", "not json at all") == []
    assert PrivacyClassifier()._parse_response("x", '{"text": "x"}') == []


def test_pronouns_and_short_lowercase_words_are_not_names():
    # Observed live: "run the tests and tell me what fails" -> "tell <PERSON_1> what fails".
    assert parse("run the tests and tell me what fails", [{"text": "me", "category": "person"}]) == []
    assert parse("show it to them", [{"text": "them", "category": "person"}]) == []
    assert parse("Tell Me", [{"text": "Me", "category": "person"}]) == []
    assert parse("ask the team", [{"text": "the team", "category": "organization"}]) == []


def test_names_with_particles_and_short_names_pass():
    assert parse("sent by Ludwig van Beethoven", [{"text": "Ludwig van Beethoven", "category": "person"}])
    assert parse("sent by Li Wu", [{"text": "Li Wu", "category": "person"}])
