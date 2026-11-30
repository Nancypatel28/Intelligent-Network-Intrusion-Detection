"""
test_hybrid_security.py - Tests for Signature DPI, SIEM Correlation & Honeypot Trap
"""

import os
import sys
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.signature_engine import (
    inspect_payload_signatures,
    correlate_siem_events,
    record_honeypot_hit,
)


def test_signature_dpi():
    sqli = inspect_payload_signatures("GET /login?u=admin' OR 1=1-- HTTP/1.1")
    assert sqli["is_malicious"] is True
    assert sqli["highest_severity"] == "CRITICAL"

    xss = inspect_payload_signatures("<script>alert(1)</script>")
    assert xss["is_malicious"] is True

    syn_flood = inspect_payload_signatures("GET / HTTP/1.1", syn_count=250)
    assert syn_flood["is_malicious"] is True

    clean = inspect_payload_signatures("GET /home.html HTTP/1.1", syn_count=2)
    assert clean["is_malicious"] is False


def test_siem_kill_chain_correlation():
    df = pd.DataFrame([
        {"source_ip": "185.23.44.12", "prediction": "Probe"},
        {"source_ip": "185.23.44.12", "prediction": "Brute Force"},
        {"source_ip": "185.23.44.12", "prediction": "DoS"},
        {"source_ip": "10.0.0.8", "prediction": "Normal"},
    ])
    incidents = correlate_siem_events(df)
    assert len(incidents) == 1
    assert incidents[0]["source_ip"] == "185.23.44.12"
    assert len(incidents[0]["stages_observed"]) == 3


def test_honeypot_trap():
    hit = record_honeypot_hit("194.26.135.84", 2222, "ssh root@target")
    assert hit["decoy_port"] == 2222
    assert "Fake SSH" in hit["decoy_service"]
    assert "CONFIRMED ATTACKER" in hit["verdict"]
