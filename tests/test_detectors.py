from orca.privacy.detectors import SpanCategory, detect_all, detect_credit_cards, detect_high_entropy_tokens


def test_detects_email():
    spans = detect_all("Contact me at jane.doe@example.com for details.")
    assert any(s.category == SpanCategory.EMAIL and s.text == "jane.doe@example.com" for s in spans)


def test_detects_valid_credit_card_via_luhn():
    # A well-known Luhn-valid test number.
    spans = detect_credit_cards("Card: 4532015112830366")
    assert len(spans) == 1
    assert spans[0].category == SpanCategory.CREDIT_CARD


def test_rejects_invalid_credit_card_via_luhn():
    spans = detect_credit_cards("Number: 1234567890123456")
    assert spans == []


def test_detects_ssn():
    spans = detect_all("SSN: 123-45-6789")
    assert any(s.category == SpanCategory.SSN for s in spans)


def test_detects_aws_access_key():
    spans = detect_all("key=AKIAIOSFODNN7EXAMPLE")
    assert any(s.category == SpanCategory.API_KEY for s in spans)


def test_detects_openai_key():
    spans = detect_all("sk-abcdefghijklmnopqrstuvwxyz123456")
    assert any(s.category == SpanCategory.API_KEY for s in spans)


def test_detects_private_key_pem():
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIBogIBAAKCAQ==\n-----END RSA PRIVATE KEY-----"
    spans = detect_all(pem)
    assert any(s.category == SpanCategory.PRIVATE_KEY for s in spans)


def test_detects_home_path():
    spans = detect_all("File at /Users/jdoe/secrets/config.yaml")
    assert any(s.category == SpanCategory.HOME_PATH for s in spans)


def test_detects_ipv4():
    spans = detect_all("Server IP is 192.168.1.42 on the LAN.")
    assert any(s.category == SpanCategory.IP_ADDRESS for s in spans)


def test_high_entropy_token_flagged():
    spans = detect_high_entropy_tokens("token: aZ9k2QpL7mX4rT8vB1nC6wD3sF5gH0jK")
    assert len(spans) >= 1


def test_no_false_positive_on_plain_prose():
    spans = detect_all("The quick brown fox jumps over the lazy dog every single morning.")
    assert spans == []


def test_overlapping_spans_resolved_by_precision():
    # An API-key-shaped string embedded near a high-entropy scan region
    # should not double-count as two overlapping spans.
    text = "sk-abcdefghijklmnopqrstuvwxyz123456"
    spans = detect_all(text)
    assert len(spans) == 1
    assert spans[0].category == SpanCategory.API_KEY


def test_spaced_credit_card_not_split_as_aadhaar():
    text = "card 4111 1111 1111 1111 end"
    spans = detect_all(text)
    assert [(s.category, s.text) for s in spans] == [(SpanCategory.CREDIT_CARD, "4111 1111 1111 1111")]
