"""
audit_db.py - SQLite Audit Log, Active IPS Blocklist & 3-Tier SOC RBAC
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import hashlib
import os
import sqlite3
from datetime import datetime
import pandas as pd
from src.utils.config import REPORTS_DIR

DB_PATH = os.path.join(REPORTS_DIR, "nids_audit.db")

SOC_ROLES = ["L1 Analyst", "L2 Responder", "L3 Admin"]

ROLE_PERMISSIONS = {
    "L1 Analyst": {
        "tier": "Tier 1 — Monitor",
        "pages": [
            "🏠  Dashboard",
            "📊  Traffic Analysis",
            "🎯  MITRE ATT&CK",
            "🌐  Geo Map",
            "📋  Traffic Logs",
            "🔍  Live Predict",
        ],
        "can_block_ip": False,
        "can_train": False,
        "can_manage_users": False,
    },
    "L2 Responder": {
        "tier": "Tier 2 — Incident Responder",
        "pages": [
            "🏠  Dashboard",
            "📊  Traffic Analysis",
            "🛡️  Threats & Alerts",
            "🎯  MITRE ATT&CK",
            "🌐  Geo Map",
            "📋  Traffic Logs",
            "🔍  Live Predict",
        ],
        "can_block_ip": True,
        "can_train": False,
        "can_manage_users": False,
    },
    "L3 Admin": {
        "tier": "Tier 3 — SOC Lead / Admin",
        "pages": [
            "🏠  Dashboard",
            "📊  Traffic Analysis",
            "🛡️  Threats & Alerts",
            "🎯  MITRE ATT&CK",
            "🌐  Geo Map",
            "📋  Traffic Logs",
            "🧠  Train Models",
            "🔍  Live Predict",
            "⚙️  Settings",
        ],
        "can_block_ip": True,
        "can_train": True,
        "can_manage_users": True,
    },
}


def _hash_pw(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def init_db(db_path: str = None):
    """Initialize SQLite tables for audit logs, IPS blocklist, and SOC users."""
    db_path = db_path or DB_PATH
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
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
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        # Seed default 3-tier SOC accounts if not present
        defaults = [
            ("admin", _hash_pw("admin123"), "L3 Admin", now),
            ("responder", _hash_pw("resp123"), "L2 Responder", now),
            ("analyst", _hash_pw("analyst123"), "L1 Analyst", now),
        ]
        conn.executemany(
            "INSERT OR IGNORE INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
            defaults,
        )
        conn.commit()


def verify_login(username: str, password: str, db_path: str = None) -> tuple:
    """Verify RBAC credentials against SQLite users table. Returns (is_valid, role)."""
    db_path = db_path or DB_PATH
    init_db(db_path)
    uname = str(username).strip().lower()
    pw_hash = _hash_pw(password)
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT password_hash, role FROM users WHERE username = ?", (uname,)
        ).fetchone()
    if row and row[0] == pw_hash:
        return True, row[1]
    return False, None


def create_user(username: str, password: str, role: str,
                created_by: str = "admin", db_path: str = None) -> tuple:
    """Create a new SOC user with an assigned tier role."""
    db_path = db_path or DB_PATH
    init_db(db_path)
    uname = str(username).strip().lower()
    if not uname or not password:
        return False, "Username and password are required."
    if role not in SOC_ROLES:
        return False, f"Invalid role. Choose from {SOC_ROLES}"

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(db_path) as conn:
        existing = conn.execute("SELECT 1 FROM users WHERE username = ?", (uname,)).fetchone()
        if existing:
            return False, f"User '{uname}' already exists."
        conn.execute(
            "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
            (uname, _hash_pw(password), role, now),
        )
        conn.commit()
    log_event(created_by, "USER_CREATED", prediction=f"{uname} ({role})", action_taken="CREATED", db_path=db_path)
    return True, f"User '{uname}' created with role '{role}'."


def update_user_role(username: str, new_role: str,
                     updated_by: str = "admin", db_path: str = None) -> tuple:
    """Re-assign an existing user's SOC role."""
    db_path = db_path or DB_PATH
    init_db(db_path)
    if new_role not in SOC_ROLES:
        return False, f"Invalid role: {new_role}"
    uname = str(username).strip().lower()
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("UPDATE users SET role = ? WHERE username = ?", (new_role, uname))
        conn.commit()
        if cur.rowcount == 0:
            return False, f"User '{uname}' not found."
    log_event(updated_by, "ROLE_UPDATED", prediction=f"{uname} -> {new_role}", action_taken="UPDATED", db_path=db_path)
    return True, f"Updated '{uname}' to '{new_role}'."


def delete_user(username: str, deleted_by: str = "admin", db_path: str = None) -> tuple:
    """Delete a user (protects default 'admin' account)."""
    db_path = db_path or DB_PATH
    init_db(db_path)
    uname = str(username).strip().lower()
    if uname == "admin":
        return False, "Cannot delete the primary 'admin' account."
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("DELETE FROM users WHERE username = ?", (uname,))
        conn.commit()
        if cur.rowcount == 0:
            return False, f"User '{uname}' not found."
    log_event(deleted_by, "USER_DELETED", prediction=uname, action_taken="DELETED", db_path=db_path)
    return True, f"Deleted user '{uname}'."


def list_users(db_path: str = None) -> pd.DataFrame:
    """List all SOC users and their assigned roles."""
    db_path = db_path or DB_PATH
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query("SELECT username, role, created_at FROM users ORDER BY created_at ASC", conn)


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
