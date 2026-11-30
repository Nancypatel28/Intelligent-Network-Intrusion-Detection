"""
signature_engine.py - Hybrid Signature DPI, SIEM Correlation & Honeypot Trap
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import re
from collections import defaultdict
from datetime import datetime
import pandas as pd

# Snort / WAF-style signature rules: (rule_id, name, regex_pattern, severity, mitre_id)
SIGNATURE_RULES = [
    ("SIG-101", "SQL Injection (Boolean/Union)",
     r"(?i)(\bunion\b\s+\bselect\b|\bor\b\s+1\s*=\s*1|\bdrop\b\s+\btable\b|'--|;\s*exec\b)",
     "CRITICAL", "T1190"),
    ("SIG-102", "Cross-Site Scripting (XSS)",
     r"(?i)(<\s*script\b|onerror\s*=|onload\s*=|javascript\s*:)",
     "HIGH", "T1190"),
    ("SIG-103", "OS Command Injection / RCE",
     r"(?i)(;\s*(cat|ls|whoami|id|uname)\b|\|\s*(bash|sh|nc|curl)\b|cmd\.exe|powershell\s+-e)",
     "CRITICAL", "T1059"),
    ("SIG-104", "Path / Directory Traversal",
     r"(?i)(\.\./\.\./|\.\.\\\.\.\\|/etc/passwd|boot\.ini|win\.ini)",
     "HIGH", "T1083"),
    ("SIG-105", "Log4Shell / JNDI Exploit",
     r"(?i)\$\{jndi:(ldap|rmi|dns)://",
     "CRITICAL", "T1190"),
]

HONEYPOT_DECOY_PORTS = {
    2222: "Fake SSH Server",
    3307: "Fake MySQL Database",
    8081: "Fake Admin Login Portal",
    2323: "Fake Telnet Service",
}


def inspect_payload_signatures(payload: str, syn_count: int = 0) -> dict:
    """
    Scan an application-layer payload (HTTP/URL/command) and SYN rate against
    Snort/WAF-style signature rules.

    Returns:
        dict with matched_rules (list of dicts), is_malicious (bool), highest_severity.
    """
    payload = str(payload or "")
    matches = []

    for rule_id, name, pattern, severity, mitre_id in SIGNATURE_RULES:
        if re.search(pattern, payload):
            matches.append({
                "rule_id": rule_id,
                "name": name,
                "severity": severity,
                "mitre_id": mitre_id,
            })

    if syn_count >= 100:
        matches.append({
            "rule_id": "SIG-201",
            "name": f"SYN Flood Threshold Exceeded ({syn_count} SYNs)",
            "severity": "CRITICAL",
            "mitre_id": "T1498",
        })

    sev_rank = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
    highest = max((m["severity"] for m in matches), key=lambda s: sev_rank.get(s, 0), default="LOW")

    return {
        "is_malicious": len(matches) > 0,
        "match_count": len(matches),
        "highest_severity": highest,
        "matched_rules": matches,
    }


def correlate_siem_events(events_df: pd.DataFrame) -> list:
    """
    Correlate individual alerts/events by Source IP to detect multi-stage
    cyber kill-chain progressions (e.g., Probe/PortScan -> Brute Force -> Exploitation/DoS).

    Args:
        events_df: DataFrame containing at least ['source_ip', 'prediction'].

    Returns:
        List of correlated kill-chain incident dicts.
    """
    if events_df is None or events_df.empty:
        return []

    ip_stages = defaultdict(set)
    ip_counts = defaultdict(int)

    for _, row in events_df.iterrows():
        ip = str(row.get("source_ip", "")).strip()
        pred = str(row.get("prediction", "")).strip()
        if not ip or ip in ("Manual-Flow", "") or pred.lower() in ("normal", ""):
            continue
        ip_counts[ip] += 1
        p_low = pred.lower()
        if any(k in p_low for k in ("probe", "portscan", "scan")):
            ip_stages[ip].add("Reconnaissance")
        elif any(k in p_low for k in ("brute", "r2l", "patator")):
            ip_stages[ip].add("Credential/Initial Access")
        elif any(k in p_low for k in ("dos", "ddos", "u2r", "web", "bot", "infil", "zero")):
            ip_stages[ip].add("Exploitation/Impact")
        else:
            ip_stages[ip].add(pred)

    incidents = []
    for ip, stages in ip_stages.items():
        if len(stages) >= 2 or ip_counts[ip] >= 3:
            incidents.append({
                "source_ip": ip,
                "event_count": ip_counts[ip],
                "stages_observed": sorted(stages),
                "kill_chain_severity": "CRITICAL" if len(stages) >= 2 else "HIGH",
                "recommendation": f"Escalate & auto-block {ip} (multi-stage activity detected).",
            })
    return incidents


def record_honeypot_hit(src_ip: str, decoy_port: int, payload: str = "") -> dict:
    """Return a structured honeypot trap event for decoy ports."""
    service = HONEYPOT_DECOY_PORTS.get(int(decoy_port), f"Decoy Port {decoy_port}")
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_ip": src_ip.strip(),
        "decoy_port": int(decoy_port),
        "decoy_service": service,
        "payload_preview": str(payload)[:120],
        "verdict": "CONFIRMED ATTACKER (Honeypot Trap)",
        "mitre_id": "T1046 / T1190",
    }
