from orca.privacy.detectors import Span, SpanCategory
from orca.privacy.vault import Vault


def _span(text: str, start: int, category: SpanCategory) -> Span:
    return Span(start=start, end=start + len(text), text=text, category=category, detector="test")


def test_mask_replaces_span_with_surrogate():
    vault = Vault()
    text = "Email jane@example.com now."
    span = _span("jane@example.com", text.index("jane@example.com"), SpanCategory.EMAIL)
    result = vault.mask(text, [span])
    assert "jane@example.com" not in result.masked_text
    assert "<EMAIL_1>" in result.masked_text
    assert result.count == 1


def test_restore_round_trips_to_original():
    vault = Vault()
    text = "Card 4532015112830366 was charged."
    span = _span("4532015112830366", text.index("4532015112830366"), SpanCategory.CREDIT_CARD)
    masked = vault.mask(text, [span])
    # Simulate an advisor reply that echoes the surrogate back.
    advisor_reply = "I see a charge on <CARD_1>, that looks fine."
    restored = vault.restore(advisor_reply)
    assert "4532015112830366" in restored
    assert "<CARD_1>" not in restored


def test_same_value_gets_stable_surrogate_across_calls():
    vault = Vault()
    text1 = "bob@example.com is here"
    text2 = "also bob@example.com"
    span1 = _span("bob@example.com", text1.index("bob@example.com"), SpanCategory.EMAIL)
    span2 = _span("bob@example.com", text2.index("bob@example.com"), SpanCategory.EMAIL)
    r1 = vault.mask(text1, [span1])
    r2 = vault.mask(text2, [span2])
    assert r1.masked_text.split()[0] == r2.masked_text.split()[1]


def test_multiple_spans_mask_right_to_left_preserves_offsets():
    vault = Vault()
    text = "a@b.com and c@d.com"
    spans = [
        _span("a@b.com", 0, SpanCategory.EMAIL),
        _span("c@d.com", text.index("c@d.com"), SpanCategory.EMAIL),
    ]
    result = vault.mask(text, spans)
    assert "<EMAIL_1>" in result.masked_text
    assert "<EMAIL_2>" in result.masked_text
    assert "@" not in result.masked_text.replace("<EMAIL_1>", "").replace("<EMAIL_2>", "")


def test_vault_map_never_persisted_only_in_memory():
    vault = Vault()
    span = _span("secret@example.com", 0, SpanCategory.EMAIL)
    vault.mask("secret@example.com leaked", [span])
    assert len(vault) == 1
    # No file-backed storage exists on the Vault object.
    assert not hasattr(vault, "_persist_path")
