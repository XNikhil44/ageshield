from agentshield.detectors.pii import CanaryRegistry, find, luhn_ok, redact


def test_luhn():
    assert luhn_ok("4111 1111 1111 1111")
    assert not luhn_ok("4111 1111 1111 1112")


def test_redacts_secret_card_phone_email():
    text = "key sk-ABCDEFGHIJKLMNOPQRSTUVWX card 4111 1111 1111 1111 ph 9876543210 mail a@b.com"
    out, findings = redact(text)
    assert "sk-ABCDEF" not in out and "4111" not in out and "9876543210" not in out and "a@b.com" not in out
    assert {f.type for f in findings} >= {"secret", "card", "phone", "email"}


def test_non_luhn_number_not_flagged_as_card():
    assert not [f for f in find("order id 1234 5678 9012 3456", ["card"])]


def test_aadhaar_and_pan():
    out, _ = redact("Aadhaar 2345 6789 0123 PAN ABCDE1234F")
    assert "2345 6789 0123" not in out and "ABCDE1234F" not in out


def test_canary_roundtrip():
    reg = CanaryRegistry()
    tok = reg.issue("fake-db-password")
    assert reg.find(f"leak: {tok}") == ["fake-db-password"]
    assert tok not in reg.redact(f"leak: {tok}")
