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
    background: {CARD_BG}; border-bottom: 1px solid {BORDER};
    padding: 12px 24px; display: flex; align-items: center;
    justify-content: space-between; margin-bottom: 20px;
    border-radius: 10px;
}}
.topbar-title {{ font-size: 1.1rem; font-weight: 700; color: {TEXT_PRI}; }}
.topbar-right {{ display: flex; align-items: center; gap: 16px; color: {TEXT_SEC}; font-size: 0.8rem; }}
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
    fig.update_layout(**{**PLOTLY_LAYOUT, **kwargs})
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

    page = st.radio("", [
        "🏠  Dashboard",
        "📊  Traffic Analysis",
        "🛡️  Threats & Alerts",
        "🌐  Geo Map",
        "📋  Traffic Logs",
        "🤖  Train Models",
        "🔍  Live Predict",
        "⚙️  Settings",
    ], label_visibility="collapsed")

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

    st.markdown(f"""
    <div style="position:absolute; bottom:20px; left:16px; right:16px;">
      <div style="display:flex; align-items:center; gap:10px; padding:10px;
           background:{CARD_ALT}; border-radius:8px; border:1px solid {BORDER};">
        <div style="font-size:1.4rem;">👤</div>
        <div>
          <div style="font-size:0.78rem; font-weight:600; color:{TEXT_PRI};">Admin</div>
          <div style="font-size:0.65rem; color:{TEXT_SEC};">SOC Analyst</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)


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
    st.markdown(f"""
    <div class="topbar">
      <div>
        <div class="topbar-title">{title}</div>
        {'<div style="font-size:0.72rem;color:'+TEXT_SEC+';">'+subtitle+'</div>' if subtitle else ''}
      </div>
      <div class="topbar-right">
        <span>🕐 {now}</span>
        <span style="background:{CARD_ALT};padding:4px 12px;border-radius:20px;border:1px solid {BORDER};">
          Last 24 Hours ▾
        </span>
        <span>🔔 <span style="color:{RED};font-weight:700;">3</span></span>
        <span>👤 Admin</span>
      </div>
    </div>""", unsafe_allow_html=True)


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
        df_t = gen_traffic_series()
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
        st.markdown(f'<div style="text-align:right;margin-top:6px;font-size:0.72rem;color:{CYAN};">View all alerts →</div></div>',
                    unsafe_allow_html=True)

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
                                       fillcolor=color.replace("#","rgba(").replace("FF","FF,0.5)") if len(color)==7 else color,
                                       hovertemplate=f"{name}: %{{y}}<extra></extra>"))
        apply_theme(fig3, height=260,
            title=dict(text="Attack Type Distribution (48h stacked)",
                       font=dict(color=TEXT_PRI,size=12), x=0))
        st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

    with col4:
        fig4 = go.Figure(go.Pie(
            labels=list(attack_types.keys()),
            values=[125973 * v / sum(base_vals) for v in base_vals],
            hole=0.55, marker=dict(colors=list(attack_types.values()),
                                   line=dict(color=BG, width=2)),
            textinfo="label+percent", textfont=dict(color=TEXT_PRI, size=10),
            hovertemplate="<b>%{label}</b>: %{value:.0f} samples (%{percent})<extra></extra>"
        ))
        apply_theme(fig4, height=260,
            title=dict(text="NSL-KDD Class Distribution",
                       font=dict(color=TEXT_PRI,size=12), x=0),
            showlegend=False)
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
    top_nav("Traffic Logs", "Detailed per-flow network log viewer")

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
elif page == "🤖  Train Models":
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
            sample_pct = st.slider("CICIDS-2017 Sample % (for faster training)", 5, 100, 20)
        mode    = st.selectbox("Classification Mode", ["multiclass","binary"])
        balance = st.selectbox("Class Imbalance Handling", ["None","SMOTE","Undersample"])
        models_sel = st.multiselect("Select Models to Train",
            ["Logistic Regression","Decision Tree","Random Forest",
             "SVM","KNN","XGBoost","AdaBoost","Gradient Boosting"],
            default=["Decision Tree","Random Forest","XGBoost"])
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

    avail = [p.stem for p in MODELS_DIR.glob("*.pkl") if p.stem != "preprocessor"]
    if not avail:
        st.markdown(f'<div class="panel" style="border-color:{RED};text-align:center;padding:30px;color:{RED};">No trained models found. Go to 🤖 Train Models first.</div>',
                    unsafe_allow_html=True)
        st.stop()

    if not (MODELS_DIR/"preprocessor.pkl").exists():
        st.error("Preprocessor not found. Re-run training from GUI."); st.stop()

    col_sel, col_res = st.columns([5, 4])

    with col_sel:
        st.markdown(f'<div class="panel"><div class="panel-title">📝 Network Flow Input</div>', unsafe_allow_html=True)
        sel_model = st.selectbox("Model", [m.replace("_"," ").title() for m in avail])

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
        else:
            st.markdown(f"""
            <div style="text-align:center;padding:60px 20px;color:{TEXT_SEC};">
              <div style="font-size:3rem;margin-bottom:12px;">🛡️</div>
              <div>Fill in the network flow details and click <strong style="color:{CYAN}">Classify Traffic</strong></div>
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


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

    st.markdown(f"""
    <div class="panel" style="margin-top:0;border-color:{CYAN};text-align:center;padding:16px;">
      <div style="font-size:0.75rem;color:{TEXT_SEC};">
        🛡️ NIDS Dashboard · Intelligent Network Intrusion Detection Using Machine Learning ·
        Dataset: NSL-KDD · Built with Streamlit + Plotly + scikit-learn
      </div>
    </div>""", unsafe_allow_html=True)
