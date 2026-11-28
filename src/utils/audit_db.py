"""
audit_db.py - SQLite Audit Log, Active IPS Blocklist & RBAC Authentication
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import hashlib
import os
import sqlite3
from datetime import datetime
import pandas as pd
from src.utils.config import REPORTS_DIR

DB_PATH = os.path.join(REPORTS_DIR, "nids_audit.db")


def _hash_pw(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


DEFAULT_USERS = {
    "admin": {"password_hash": _hash_pw("admin123"), "role": "Admin"},
    "analyst": {"password_hash": _hash_pw("analyst123"), "role": "SOC Analyst"},
}


def init_db(db_path: str = None):
    """Initialize SQLite tables for audit logs and IPS blocklist."""
    db_path = db_path or DB_PATH
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                username TEXT NOT NULL,
                event_type TEXT NOT NULL,
                source_ip TEXT,
                prediction TEXT,
                confidence REAL,
                mitre_id TEXT,
                action_taken TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS blocked_ips (
                ip TEXT PRIMARY KEY,
                reason TEXT NOT NULL,
                os_type TEXT NOT NULL,
                blocked_at TEXT NOT NULL,
                blocked_by TEXT NOT NULL
            )
        """)
        conn.commit()


def verify_login(username: str, password: str) -> tuple:
    """Verify RBAC credentials. Returns (is_valid, role)."""
    user = DEFAULT_USERS.get(str(username).strip().lower())
    if user and user["password_hash"] == _hash_pw(password):
        return True, user["role"]
    return False, None


def log_event(
    username: str,
    event_type: str,
    source_ip: str = "",
    prediction: str = "",
    confidence: float = 0.0,
    mitre_id: str = "",
    action_taken: str = "",
    db_path: str = None,
):
    """Insert an audit trail record."""
    db_path = db_path or DB_PATH
    init_db(db_path)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO audit_logs
            (timestamp, username, event_type, source_ip, prediction, confidence, mitre_id, action_taken)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, username, event_type, source_ip, prediction, float(confidence), mitre_id, action_taken),
        )
        conn.commit()


def get_audit_logs(limit: int = 100, db_path: str = None) -> pd.DataFrame:
    """Fetch recent audit log entries."""
    db_path = db_path or DB_PATH
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(
            f"SELECT timestamp, username, event_type, source_ip, prediction, confidence, mitre_id, action_taken "
            f"FROM audit_logs ORDER BY id DESC LIMIT {int(limit)}",
            conn,
        )


def block_ip(ip: str, reason: str, os_type: str = "windows",
             blocked_by: str = "admin", db_path: str = None):
    """Add an IP to the persistent IPS blocklist."""
    db_path = db_path or DB_PATH
    init_db(db_path)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO blocked_ips (ip, reason, os_type, blocked_at, blocked_by) VALUES (?, ?, ?, ?, ?)",
            (ip.strip(), reason, os_type, ts, blocked_by),
        )
        conn.commit()
    log_event(blocked_by, "IPS_BLOCK", source_ip=ip.strip(), prediction=reason, action_taken="BLOCKED", db_path=db_path)


def unblock_ip(ip: str, unblocked_by: str = "admin", db_path: str = None):
    """Remove an IP from the persistent IPS blocklist."""
    db_path = db_path or DB_PATH
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM blocked_ips WHERE ip = ?", (ip.strip(),))
        conn.commit()
    log_event(unblocked_by, "IPS_UNBLOCK", source_ip=ip.strip(), action_taken="UNBLOCKED", db_path=db_path)


def get_blocked_ips(db_path: str = None) -> pd.DataFrame:
    """Return all currently blocked IPs."""
    db_path = db_path or DB_PATH
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM blocked_ips ORDER BY blocked_at DESC", conn)
