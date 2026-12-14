from orca.ui.says import privacy_footer, try_parse_structured


def test_footer_local():
    assert privacy_footer(remote=False, masked=0, withheld=0) == "Stayed fully local. 🔒"


def test_footer_nothing_sensitive():
    assert privacy_footer(remote=True, masked=0, withheld=0) == "Nothing sensitive was sent 🔒"


def test_footer_reports_real_counts():
    footer = privacy_footer(remote=True, masked=3, withheld=2)
    assert "3 secrets masked" in footer and "2 files stayed on your Mac" in footer


def test_footer_singular():
    footer = privacy_footer(remote=True, masked=1, withheld=1)
    assert "1 secret masked" in footer and "1 file stayed" in footer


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


def test_think_block_stripped_from_answer():
    from orca.models.local import strip_tool_calls
    from orca.ui.says import render_answer
    from orca.ui.theme import ABYSS_THEME
    from rich.console import Console

    assert strip_tool_calls("<think>hmm</think>Hi") == "Hi"
    assert strip_tool_calls("<think>unterminated") == ""
    c = Console(record=True, width=80, theme=ABYSS_THEME)
    render_answer(c, "<think>secret plan</think>**Answer**", remote=False, masked=0, withheld=0)
    out = c.export_text()
    assert "Answer" in out and "secret plan" not in out and "**" not in out  # markdown rendered
