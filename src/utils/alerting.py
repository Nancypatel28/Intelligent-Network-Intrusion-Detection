"""
alerting.py - Automated Alerting, Firewall Rule Generator & Incident Report
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import json
import logging
import smtplib
import urllib.request
from datetime import datetime
from email.mime.text import MIMEText
import pandas as pd

logger = logging.getLogger(__name__)


def generate_firewall_rules(malicious_ips: list, os_type: str = "windows") -> list:
    """
    Generate copy-pasteable firewall block commands for malicious source IPs.

    Args:
        malicious_ips: List of unique IP strings.
        os_type:       'windows' (netsh advfirewall) or 'linux' (iptables).
    """
    unique_ips = sorted({str(ip).strip() for ip in malicious_ips if ip})
    rules = []
    for ip in unique_ips:
        if os_type.lower() == "linux":
            rules.append(f"sudo iptables -A INPUT -s {ip} -j DROP")
        else:
            rule_name = f"NIDS_Block_{ip.replace('.', '_')}"
            rules.append(
                f'netsh advfirewall firewall add rule name="{rule_name}" '
                f'dir=in action=block remoteip={ip}'
            )
    return rules


def send_slack_alert(webhook_url: str, title: str, message: str) -> tuple:
    """Send an intrusion alert to a Slack incoming webhook."""
    try:
        payload = json.dumps({"text": f"🚨 *{title}*\n{message}"}).encode("utf-8")
        req = urllib.request.Request(
            webhook_url, data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            return resp.status == 200, f"Slack HTTP {resp.status}"
    except Exception as e:
        logger.error(f"Slack alert failed: {e}")
        return False, str(e)


def send_telegram_alert(bot_token: str, chat_id: str, title: str, message: str) -> tuple:
    """Send an intrusion alert via Telegram Bot API."""
    try:
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        payload = json.dumps({
            "chat_id": chat_id,
            "text": f"🚨 {title}\n\n{message}",
        }).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            return resp.status == 200, f"Telegram HTTP {resp.status}"
    except Exception as e:
        logger.error(f"Telegram alert failed: {e}")
        return False, str(e)


def send_email_alert(smtp_host: str, smtp_port: int, sender: str,
                     password: str, recipient: str, subject: str, body: str) -> tuple:
    """Send an intrusion alert via SMTP email."""
    try:
        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"] = sender
        msg["To"] = recipient
        with smtplib.SMTP_SSL(smtp_host, int(smtp_port), timeout=10) as server:
            server.login(sender, password)
            server.sendmail(sender, [recipient], msg.as_string())
        return True, "Email sent"
    except Exception as e:
        logger.error(f"Email alert failed: {e}")
        return False, str(e)


def generate_incident_report_html(
    attack_counts: dict,
    top_ips: pd.DataFrame = None,
    model_metrics: pd.DataFrame = None,
    firewall_rules: list = None,
) -> str:
    """
    Build a standalone, downloadable HTML Security Incident Report.
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_events = sum(attack_counts.values()) if attack_counts else 0

    from src.utils.mitre_mapping import get_mitre_info
    counts_rows = ""
    for k, v in (attack_counts or {}).items():
        m = get_mitre_info(k)
        counts_rows += (
            f"<tr><td>{k}</td><td>{v:,}</td>"
            f"<td>{m['technique_id']} ({m['tactic']})</td><td>{m['severity']}</td></tr>"
        )

    ips_html = (
        top_ips.to_html(index=False, classes="tbl")
        if top_ips is not None and not top_ips.empty
        else "<p>No offending IP data recorded.</p>"
    )
    metrics_html = (
        model_metrics.to_html(classes="tbl")
        if model_metrics is not None and not model_metrics.empty
        else "<p>No trained model metrics available yet.</p>"
    )
    rules_html = (
        "<pre>" + "\n".join(firewall_rules) + "</pre>"
        if firewall_rules
        else "<p>No firewall block rules generated.</p>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>NIDS Security Incident Report</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background:#0D1117; color:#E2E8F0; margin:40px; }}
  h1 {{ color:#00C9FF; border-bottom:2px solid #1E2D45; padding-bottom:10px; }}
  h2 {{ color:#7B61FF; margin-top:28px; }}
  .meta {{ color:#8892A4; font-size:0.9rem; margin-bottom:24px; }}
  .tbl {{ border-collapse:collapse; width:100%; margin:12px 0; background:#161B27; }}
  .tbl th, .tbl td {{ border:1px solid #1E2D45; padding:10px 14px; text-align:left; }}
  .tbl th {{ background:#1A2035; color:#00C9FF; }}
  pre {{ background:#161B27; border:1px solid #1E2D45; padding:14px; border-radius:6px; color:#00E5A0; overflow-x:auto; }}
</style>
</head>
<body>
  <h1>🛡️ NIDS Security Incident Report</h1>
  <div class="meta">Generated: {now} | Total Analyzed Events: {total_events:,}</div>

  <h2>1. Attack Category &amp; MITRE ATT&amp;CK Summary</h2>
  <table class="tbl"><thead><tr><th>Category</th><th>Count</th><th>MITRE ATT&amp;CK</th><th>Severity</th></tr></thead><tbody>{counts_rows}</tbody></table>

  <h2>2. Top Offending / Monitored IPs</h2>
  {ips_html}

  <h2>3. Model Performance Summary</h2>
  {metrics_html}

  <h2>4. Recommended Firewall Block Rules</h2>
  {rules_html}
</body>
</html>"""
