"""
test_security_features.py - Tests for MITRE ATT&CK, IP Intel, RBAC/Audit DB,
DNS/DGA Detector, and Adversarial Robustness Testing
"""

import os
import sys
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.mitre_mapping import get_mitre_info, get_mitre_matrix_summary, check_ip_reputation
from src.utils.audit_db import (
    init_db, verify_login, log_event, get_audit_logs,
    block_ip, unblock_ip, get_blocked_ips,
    create_user, list_users, update_user_role, delete_user, ROLE_PERMISSIONS,
)
from src.utils.dns_tls_inspector import (
    inspect_domain_dga,
    test_adversarial_robustness as run_adversarial_test,
)


def test_mitre_mapping():
    dos = get_mitre_info("DoS")
    assert dos["technique_id"] == "T1498"
    assert dos["severity"] == "CRITICAL"
    assert "attack.mitre.org" in dos["url"]

    probe = get_mitre_info("PortScan")
    assert probe["technique_id"] == "T1046"

    normal = get_mitre_info("Normal")
    assert normal["technique_id"] == "N/A"

    matrix = get_mitre_matrix_summary()
    assert len(matrix) == 8
    assert matrix[0]["tactic_id"] == "TA0043"


def test_ip_reputation_offline():
    priv = check_ip_reputation("192.168.1.10")
    assert priv["valid"] is True
    assert priv["status"] == "INTERNAL / PRIVATE"

    bad = check_ip_reputation("185.23.44.12")
    assert bad["valid"] is True
    assert bad["risk_score"] >= 80

    inv = check_ip_reputation("999.999.999.999")
    assert inv["valid"] is False


def test_audit_db_and_rbac(tmp_path):
    db_file = str(tmp_path / "test_audit.db")
    init_db(db_file)

    ok_admin, role_a = verify_login("admin", "admin123", db_path=db_file)
    assert ok_admin is True and role_a == "L3 Admin"

    ok_resp, role_r = verify_login("responder", "resp123", db_path=db_file)
    assert ok_resp is True and role_r == "L2 Responder"

    ok_analyst, role_s = verify_login("analyst", "analyst123", db_path=db_file)
    assert ok_analyst is True and role_s == "L1 Analyst"

    assert len(ROLE_PERMISSIONS["L1 Analyst"]["pages"]) < len(ROLE_PERMISSIONS["L2 Responder"]["pages"])
    assert len(ROLE_PERMISSIONS["L2 Responder"]["pages"]) < len(ROLE_PERMISSIONS["L3 Admin"]["pages"])

    ok_c, _ = create_user("nancy", "pass123", "L2 Responder", db_path=db_file)
    assert ok_c is True
    assert "nancy" in list_users(db_path=db_file)["username"].values

    ok_u, _ = update_user_role("nancy", "L3 Admin", db_path=db_file)
    assert ok_u is True
    _, new_role = verify_login("nancy", "pass123", db_path=db_file)
    assert new_role == "L3 Admin"

    ok_d, _ = delete_user("nancy", db_path=db_file)
    assert ok_d is True

    bad_ok, _ = verify_login("admin", "wrong", db_path=db_file)
    assert bad_ok is False

    log_event("admin", "PREDICTION", source_ip="10.0.0.5", prediction="DoS",
              confidence=0.98, mitre_id="T1498", action_taken="ALERT", db_path=db_file)
    logs = get_audit_logs(limit=10, db_path=db_file)
    assert len(logs) == 4
    assert logs.loc[0, "prediction"] == "DoS"

    block_ip("185.23.44.12", "DDoS", blocked_by="admin", db_path=db_file)
    blocked = get_blocked_ips(db_path=db_file)
    assert "185.23.44.12" in blocked["ip"].values

    unblock_ip("185.23.44.12", unblocked_by="admin", db_path=db_file)
    blocked_after = get_blocked_ips(db_path=db_file)
    assert len(blocked_after) == 0


def test_dns_dga_detector():
    benign = inspect_domain_dga("www.google.com")
    assert benign["is_suspicious"] is False

    dga = inspect_domain_dga("xk9q2m8z1p4w7v9r2t5.evil.com")
    assert dga["is_suspicious"] is True
    assert dga["entropy"] >= 3.5


def test_adversarial_robustness():
    X, y = make_classification(n_samples=200, n_features=10, random_state=42)
    clf = RandomForestClassifier(n_estimators=20, random_state=42).fit(X[:150], y[:150])
    res = run_adversarial_test(clf, X[150:], y[150:], epsilon=0.2)
    assert 0.0 <= res["clean_accuracy"] <= 1.0
    assert 0.0 <= res["adversarial_accuracy"] <= 1.0
    assert res["samples_tested"] == 50
