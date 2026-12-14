import pytest

from orca.models.local import ToolCallParseError, parse_tool_calls, strip_tool_calls


def test_parse_valid_tool_call():
    text = 'Sure. <tool_call>{"name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "read_file"
    assert calls[0].arguments == {"path": "a.txt"}


def test_parse_multiple_tool_calls():
    text = (
        '<tool_call>{"name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>'
        '<tool_call>{"name": "list_dir", "arguments": {"path": "."}}</tool_call>'
    )
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["read_file", "list_dir"]


def test_parse_no_tool_calls_returns_empty():
    assert parse_tool_calls("Just a plain answer, no tools needed.") == []


def test_parse_malformed_json_raises():
    text = '<tool_call>{"name": "read_file", "arguments": {path: "a.txt"}}</tool_call>'
    with pytest.raises(ToolCallParseError):
        parse_tool_calls(text)


def test_strip_tool_calls_leaves_prose():
    text = 'Here you go. <tool_call>{"name": "x", "arguments": {}}</tool_call> Done.'
    assert strip_tool_calls(text) == "Here you go.  Done."


def test_tool_call_accepts_parameters_key_alias():
    text = '<tool_call>{"name": "grep", "parameters": {"pattern": "foo"}}</tool_call>'
    calls = parse_tool_calls(text)
    assert calls[0].arguments == {"pattern": "foo"}
