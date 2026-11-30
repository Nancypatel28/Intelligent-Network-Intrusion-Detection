"""
mitre_mapping.py - MITRE ATT&CK Framework Mapping & IP Reputation Lookup
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import ipaddress
import json
import logging
import urllib.request

logger = logging.getLogger(__name__)

MITRE_MAP = {
    "Normal": {
        "tactic": "None",
        "tactic_id": "N/A",
        "technique_id": "N/A",
        "technique": "Benign Traffic",
        "severity": "LOW",
        "url": "https://attack.mitre.org/",
        "data_sources": "Network Traffic Flow",
        "mitigation": "No action required.",
    },
    "DoS": {
        "tactic": "TA0040 — Impact",
        "tactic_id": "TA0040",
        "technique_id": "T1498",
        "technique": "Network Denial of Service",
        "severity": "CRITICAL",
        "url": "https://attack.mitre.org/techniques/T1498/",
        "data_sources": "Network Traffic: Network Traffic Flow, Sensor Health",
        "mitigation": "Enable rate-limiting, SYN cookies, and upstream DDoS scrubbing.",
    },
    "DoS/DDoS": {
        "tactic": "TA0040 — Impact",
        "tactic_id": "TA0040",
        "technique_id": "T1498",
        "technique": "Network Denial of Service",
        "severity": "CRITICAL",
        "url": "https://attack.mitre.org/techniques/T1498/",
        "data_sources": "Network Traffic: Network Traffic Flow",
        "mitigation": "Enable rate-limiting, SYN cookies, and block offending source IPs.",
    },
    "Probe": {
        "tactic": "TA0043 — Reconnaissance",
        "tactic_id": "TA0043",
        "technique_id": "T1046",
        "technique": "Network Service Discovery",
        "severity": "MEDIUM",
        "url": "https://attack.mitre.org/techniques/T1046/",
        "data_sources": "Network Traffic: Network Traffic Flow, Connection Attempt",
        "mitigation": "Restrict exposed ports, enable port-scan thresholds in firewall.",
    },
    "PortScan": {
        "tactic": "TA0043 — Reconnaissance",
        "tactic_id": "TA0043",
        "technique_id": "T1046",
        "technique": "Network Service Discovery",
        "severity": "MEDIUM",
        "url": "https://attack.mitre.org/techniques/T1046/",
        "data_sources": "Network Traffic: Network Traffic Flow, Firewall Logs",
        "mitigation": "Block scanning IP and disable unused listening services.",
    },
    "Brute Force": {
        "tactic": "TA0006 — Credential Access",
        "tactic_id": "TA0006",
        "technique_id": "T1110",
        "technique": "Brute Force",
        "severity": "HIGH",
        "url": "https://attack.mitre.org/techniques/T1110/",
        "data_sources": "Application Log, User Account Authentication",
        "mitigation": "Enforce MFA, account lockout, and fail2ban / SSH key auth.",
    },
    "R2L": {
        "tactic": "TA0001 — Initial Access",
        "tactic_id": "TA0001",
        "technique_id": "T1190",
        "technique": "Exploit Public-Facing Application",
        "severity": "HIGH",
        "url": "https://attack.mitre.org/techniques/T1190/",
        "data_sources": "Application Log, Network Traffic Content",
        "mitigation": "Patch internet-facing services and enforce strict authentication.",
    },
    "U2R": {
        "tactic": "TA0004 — Privilege Escalation",
        "tactic_id": "TA0004",
        "technique_id": "T1068",
        "technique": "Exploitation for Privilege Escalation",
        "severity": "CRITICAL",
        "url": "https://attack.mitre.org/techniques/T1068/",
        "data_sources": "Process Creation, OS API Execution",
        "mitigation": "Apply least-privilege, kernel patches, and audit su/sudo binaries.",
    },
    "Web Attack": {
        "tactic": "TA0001 — Initial Access",
        "tactic_id": "TA0001",
        "technique_id": "T1190",
        "technique": "Exploit Public-Facing Application (XSS / SQLi)",
        "severity": "HIGH",
        "url": "https://attack.mitre.org/techniques/T1190/",
        "data_sources": "Application Log, Web Proxy / DPI",
        "mitigation": "Deploy WAF rules, parameterized queries, and input sanitization.",
    },
    "Botnet": {
        "tactic": "TA0011 — Command and Control",
        "tactic_id": "TA0011",
        "technique_id": "T1071",
        "technique": "Application Layer Protocol (C2)",
        "severity": "CRITICAL",
        "url": "https://attack.mitre.org/techniques/T1071/",
        "data_sources": "Network Traffic Content, DNS/HTTP Logs",
        "mitigation": "Isolate infected host immediately and block C2 destination IPs.",
    },
    "Infiltration": {
        "tactic": "TA0008 — Lateral Movement",
        "tactic_id": "TA0008",
        "technique_id": "T1021",
        "technique": "Remote Services / Lateral Movement",
        "severity": "CRITICAL",
        "url": "https://attack.mitre.org/techniques/T1021/",
        "data_sources": "Network Traffic Flow, Logon Session",
        "mitigation": "Segment internal VLANs and inspect east-west traffic.",
    },
    "Zero-Day": {
        "tactic": "TA0002 — Execution",
        "tactic_id": "TA0002",
        "technique_id": "T1203",
        "technique": "Exploitation for Client/Server Execution",
        "severity": "CRITICAL",
        "url": "https://attack.mitre.org/techniques/T1203/",
        "data_sources": "Autoencoder Reconstruction Error, Packet Capture",
        "mitigation": "Quarantine endpoint and capture PCAP for signature analysis.",
    },
}


def get_mitre_matrix_summary() -> list:
    """
    Return ordered MITRE ATT&CK Enterprise Tactics mapped to NIDS attack classes
    for rendering a visual ATT&CK Matrix.
    """
    return [
        {"tactic_id": "TA0043", "tactic": "Reconnaissance", "attacks": ["Probe", "PortScan"]},
        {"tactic_id": "TA0001", "tactic": "Initial Access", "attacks": ["R2L", "Web Attack"]},
        {"tactic_id": "TA0002", "tactic": "Execution", "attacks": ["Zero-Day"]},
        {"tactic_id": "TA0004", "tactic": "Privilege Escalation", "attacks": ["U2R"]},
        {"tactic_id": "TA0006", "tactic": "Credential Access", "attacks": ["Brute Force"]},
        {"tactic_id": "TA0008", "tactic": "Lateral Movement", "attacks": ["Infiltration"]},
        {"tactic_id": "TA0011", "tactic": "Command & Control", "attacks": ["Botnet"]},
        {"tactic_id": "TA0040", "tactic": "Impact", "attacks": ["DoS", "DoS/DDoS"]},
    ]


def get_mitre_info(label: str) -> dict:
    """
    Return MITRE ATT&CK tactic, technique ID, severity, and mitigation for a label.
    Supports exact matches and keyword matching for new/unseen attack names.
    """
    if not label:
        return MITRE_MAP["Normal"]
    lbl = str(label).strip().lower()
    for key, info in MITRE_MAP.items():
        if key.lower() == lbl:
            return info

    # Keyword-based mapping for new / custom attack labels
    keyword_rules = [
        (("dos", "ddos", "flood", "syn", "neptune", "smurf"), "DoS"),
        (("scan", "probe", "nmap", "sweep", "recon"), "PortScan"),
        (("brute", "patator", "password", "ssh", "ftp"), "Brute Force"),
        (("sql", "xss", "web", "http", "jndi", "log4"), "Web Attack"),
        (("root", "priv", "u2r", "overflow", "shell"), "U2R"),
        (("bot", "c2", "dga", "tunnel", "dns"), "Botnet"),
        (("infil", "lateral", "pivot"), "Infiltration"),
        (("zero", "anom", "unknown"), "Zero-Day"),
    ]
    for keywords, mapped_key in keyword_rules:
        if any(kw in lbl for kw in keywords):
            return MITRE_MAP[mapped_key]

    return {
        "tactic": "TA0040 — Impact / Unknown",
        "tactic_id": "TA0040",
        "technique_id": "T1499",
        "technique": f"Suspicious Activity ({label})",
        "severity": "HIGH",
        "url": "https://attack.mitre.org/techniques/T1499/",
        "data_sources": "Network Traffic Flow",
        "mitigation": "Inspect flow logs and verify source IP legitimacy.",
    }


def check_ip_reputation(ip_str: str, abuseipdb_key: str = None) -> dict:
    """
    Check IP reputation using AbuseIPDB API v2 (when API key is provided),
    or local RFC1918 / bogon / heuristic classification offline.
    """
    ip_str = str(ip_str).strip()
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return {"ip": ip_str, "valid": False, "risk_score": 0, "status": "INVALID IP", "source": "Validator"}

    if ip_obj.is_private or ip_obj.is_loopback:
        return {
            "ip": ip_str,
            "valid": True,
            "risk_score": 5,
            "status": "INTERNAL / PRIVATE",
            "country": "LAN",
            "isp": "Private Network",
            "source": "Local IP Classifier",
        }

    if abuseipdb_key and abuseipdb_key.strip():
        try:
            url = f"https://api.abuseipdb.com/api/v2/check?ipAddress={ip_str}&maxAgeInDays=90"
            req = urllib.request.Request(
                url,
                headers={"Key": abuseipdb_key.strip(), "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8")).get("data", {})
            score = int(data.get("abuseConfidenceScore", 0))
            status = "MALICIOUS" if score >= 50 else ("SUSPICIOUS" if score >= 15 else "CLEAN")
            return {
                "ip": ip_str,
                "valid": True,
                "risk_score": score,
                "status": status,
                "country": data.get("countryCode", "Unknown"),
                "isp": data.get("isp", "Unknown"),
                "reports": data.get("totalReports", 0),
                "source": "AbuseIPDB API v2",
            }
        except Exception as e:
            logger.warning(f"AbuseIPDB lookup failed, using local heuristic: {e}")

    # Offline heuristic fallback for public IPs
    known_demo_bad = {"185.23.44.12", "45.155.205.233", "194.26.135.84"}
    if ip_str in known_demo_bad:
        score, status = 88, "HIGH RISK (Local Threat Feed)"
    else:
        score, status = 12, "PUBLIC IP (No API Key)"

    return {
        "ip": ip_str,
        "valid": True,
        "risk_score": score,
        "status": status,
        "country": "External",
        "isp": "Public Internet",
        "source": "Local Threat Heuristic",
    }
