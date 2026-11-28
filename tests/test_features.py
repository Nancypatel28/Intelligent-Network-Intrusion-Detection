"""
test_features.py - Tests for Live Sniffer, XAI Explainer, Alerting & Zero-Day Autoencoder
"""

import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sklearn.ensemble import RandomForestClassifier
from src.utils.alerting import generate_firewall_rules, generate_incident_report_html
from src.utils.explainer import explain_prediction
from src.utils.live_sniffer import packets_to_flows, parse_pcap_file
from src.models.deep_learning import AutoencoderModel


def test_firewall_rules():
    win = generate_firewall_rules(["192.168.1.50", "10.0.0.5"], os_type="windows")
    lin = generate_firewall_rules(["192.168.1.50"], os_type="linux")
    assert len(win) == 2
    assert "netsh advfirewall" in win[0]
    assert "iptables -A INPUT -s 192.168.1.50 -j DROP" in lin[0]


def test_incident_report_html():
    html = generate_incident_report_html(
        attack_counts={"Normal": 100, "DoS": 25},
        firewall_rules=["netsh advfirewall ..."],
    )
    assert "NIDS Security Incident Report" in html
    assert "DoS" in html


def test_explainer_shap_or_fallback():
    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(40, 6), columns=[f"feat_{i}" for i in range(6)])
    y = (X["feat_0"] > 0).astype(int)
    rf = RandomForestClassifier(n_estimators=10, random_state=42).fit(X, y)
    exp = explain_prediction(rf, X.iloc[[0]], int(y.iloc[0]), top_n=4)
    assert len(exp) == 4
    assert set(exp.columns) == {"Feature", "Value", "Contribution", "Direction"}


def test_autoencoder_zeroday(tmp_path):
    rng = np.random.RandomState(42)
    X_normal = rng.normal(0, 0.5, size=(120, 10))
    X_anom = rng.normal(8.0, 0.5, size=(10, 10))

    ae = AutoencoderModel(n_features=10, percentile=95.0)
    thresh = ae.train(X_normal)
    assert thresh > 0
    preds_anom = ae.predict_anomaly(X_anom)
    assert preds_anom.sum() >= 8  # anomalies should be flagged

    save_path = str(tmp_path / "ae.pkl")
    ae.save(save_path)
    loaded = AutoencoderModel.load(save_path)
    assert loaded.threshold == pytest.approx(thresh)


def test_scapy_packets_to_flows_and_pcap(tmp_path):
    from scapy.all import IP, TCP, wrpcap
    pkts = [
        IP(src="192.168.1.10", dst="10.0.0.1") / TCP(sport=12345, dport=80, flags="S"),
        IP(src="192.168.1.10", dst="10.0.0.1") / TCP(sport=12345, dport=80, flags="SA"),
    ]
    pcap_path = str(tmp_path / "sample.pcap")
    wrpcap(pcap_path, pkts)
    loaded_pkts = parse_pcap_file(pcap_path)
    df_feat, df_meta = packets_to_flows(loaded_pkts)
    assert len(df_feat) == 1
    assert df_feat.loc[0, "protocol_type"] == "tcp"
    assert df_meta.loc[0, "Source IP"] == "192.168.1.10"
