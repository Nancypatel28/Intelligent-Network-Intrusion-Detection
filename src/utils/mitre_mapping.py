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
        "technique_id": "N/A",
        "technique": "Benign Traffic",
        "severity": "LOW",
        "mitigation": "No action required.",
    },
    "DoS": {
        "tactic": "TA0040 — Impact",
        "technique_id": "T1498",
        "technique": "Network Denial of Service",
        "severity": "CRITICAL",
        "mitigation": "Enable rate-limiting, SYN cookies, and upstream DDoS scrubbing.",
    },
    "DoS/DDoS": {
        "tactic": "TA0040 — Impact",
        "technique_id": "T1498",
        "technique": "Network Denial of Service",
        "severity": "CRITICAL",
        "mitigation": "Enable rate-limiting, SYN cookies, and block offending source IPs.",
    },
    "Probe": {
        "tactic": "TA0043 — Reconnaissance",
        "technique_id": "T1046",
        "technique": "Network Service Discovery",
        "severity": "MEDIUM",
        "mitigation": "Restrict exposed ports, enable port-scan thresholds in firewall.",
    },
    "PortScan": {
        "tactic": "TA0043 — Reconnaissance",
        "technique_id": "T1046",
        "technique": "Network Service Discovery",
        "severity": "MEDIUM",
        "mitigation": "Block scanning IP and disable unused listening services.",
    },
    "Brute Force": {
        "tactic": "TA0006 — Credential Access",
        "technique_id": "T1110",
        "technique": "Brute Force",
        "severity": "HIGH",
        "mitigation": "Enforce MFA, account lockout, and fail2ban / SSH key auth.",
    },
    "R2L": {
        "tactic": "TA0001 — Initial Access",
        "technique_id": "T1190",
        "technique": "Exploit Public-Facing Application",
        "severity": "HIGH",
        "mitigation": "Patch internet-facing services and enforce strict authentication.",
    },
    "U2R": {
        "tactic": "TA0004 — Privilege Escalation",
        "technique_id": "T1068",
        "technique": "Exploitation for Privilege Escalation",
        "severity": "CRITICAL",
        "mitigation": "Apply least-privilege, kernel patches, and audit su/sudo binaries.",
    },
    "Web Attack": {
        "tactic": "TA0001 — Initial Access",
        "technique_id": "T1190",
        "technique": "Exploit Public-Facing Application (XSS / SQLi)",
        "severity": "HIGH",
        "mitigation": "Deploy WAF rules, parameterized queries, and input sanitization.",
    },
    "Botnet": {
        "tactic": "TA0011 — Command and Control",
        "technique_id": "T1071",
        "technique": "Application Layer Protocol (C2)",
        "severity": "CRITICAL",
        "mitigation": "Isolate infected host immediately and block C2 destination IPs.",
    },
    "Infiltration": {
        "tactic": "TA0008 — Lateral Movement",
        "technique_id": "T1021",
        "technique": "Remote Services / Lateral Movement",
        "severity": "CRITICAL",
        "mitigation": "Segment internal VLANs and inspect east-west traffic.",
    },
    "Zero-Day": {
        "tactic": "TA0002 — Execution",
        "technique_id": "T1203",
        "technique": "Exploitation for Client/Server Execution",
        "severity": "CRITICAL",
        "mitigation": "Quarantine endpoint and capture PCAP for signature analysis.",
    },
}


def get_mitre_info(label: str) -> dict:
    """Return MITRE ATT&CK tactic, technique ID, severity, and mitigation for a label."""
    if not label:
        return MITRE_MAP["Normal"]
    for key, info in MITRE_MAP.items():
        if key.lower() == str(label).strip().lower():
            return info
    return {
        "tactic": "TA0040 — Impact / Unknown",
        "technique_id": "T1499",
        "technique": f"Suspicious Activity ({label})",
        "severity": "HIGH",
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
