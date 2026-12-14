from orca.ui.says import privacy_footer, try_parse_structured


def test_privacy_footer_stayed_local():
    assert privacy_footer(spans_masked_total=0, escalated=False) == "Stayed fully local. 🔒"


def test_privacy_footer_no_secrets_harmed():
    assert privacy_footer(spans_masked_total=0, escalated=True) == "No secrets were harmed. 🔒"


def test_privacy_footer_reports_real_count():
    footer = privacy_footer(spans_masked_total=3, escalated=True)
    assert "3 secrets masked before leaving" in footer


def test_privacy_footer_singular():
    footer = privacy_footer(spans_masked_total=1, escalated=True)
    assert "1 secret masked" in footer


def test_parse_structured_answer():
    text = (
        'Here is my analysis: {"summary": "Found 3 causes", '
        '"hypotheses": [{"claim": "Upstream timeout", "confidence": 0.71}], '
        '"next_steps": ["Check logs"]}'
    )
    structured = try_parse_structured(text)
    assert structured is not None
    assert structured.summary == "Found 3 causes"
    assert structured.hypotheses[0].claim == "Upstream timeout"
    assert structured.hypotheses[0].confidence == 0.71


def test_parse_structured_returns_none_for_prose():
    assert try_parse_structured("This is just plain prose with no JSON.") is None


def test_think_block_stripped():
    from orca.models.local import strip_tool_calls
    from orca.ui.says import render_answer
    from rich.console import Console
    from orca.ui.theme import ABYSS_THEME
    assert strip_tool_calls("<think>hmm</think>Hi") == "Hi"
    assert strip_tool_calls("<think>unterminated") == ""
    c = Console(record=True, width=80, theme=ABYSS_THEME)
    render_answer(c, "<think>secret plan</think>Answer", spans_masked_total=0, escalated=False)
    out = c.export_text()
    assert "Answer" in out and "secret plan" not in out
