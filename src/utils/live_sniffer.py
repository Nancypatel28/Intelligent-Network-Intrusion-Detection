"""
live_sniffer.py - Live Packet Capture & PCAP Parser using Scapy
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import logging
from collections import defaultdict
from datetime import datetime
import pandas as pd

logger = logging.getLogger(__name__)

# Well-known port -> NSL-KDD service mapping
PORT_SERVICE_MAP = {
    20: "ftp_data", 21: "ftp", 22: "ssh", 23: "telnet",
    25: "smtp", 53: "domain", 67: "other", 68: "other",
    79: "finger", 80: "http", 110: "pop_3", 111: "sunrpc",
    113: "auth", 119: "nntp", 123: "ntp_u", 135: "epmap",
    139: "netbios_ssn", 143: "imap4", 161: "snmp",
    443: "http_443", 445: "private", 512: "exec",
    513: "login", 514: "shell", 993: "imap4", 995: "pop_3",
    3306: "sql_net", 3389: "other", 8080: "http",
}


def _tcp_flag_to_nsl(flags_str: str) -> str:
    """Map Scapy TCP flags to NSL-KDD flag categories."""
    f = str(flags_str)
    if "S" in f and "A" in f:
        return "SF"
    if "R" in f:
        return "REJ" if "S" not in f else "RSTR"
    if "S" in f and "A" not in f:
        return "S0"
    if "F" in f:
        return "SF"
    return "SF"


def capture_live_packets(count: int = 30, timeout: int = 8, iface: str = None) -> list:
    """
    Capture live network packets using Scapy.
    Automatically falls back to Layer 3 (conf.L3socket) on Windows if Npcap/WinPcap
    is not installed.

    Args:
        count:   Max packets to capture.
        timeout: Capture timeout in seconds.
        iface:   Optional network interface name.

    Returns:
        List of captured Scapy packets.
    """
    from scapy.all import sniff, conf

    logger.info(f"Starting live capture: count={count}, timeout={timeout}s, iface={iface}")
    try:
        packets = sniff(count=count, timeout=timeout, iface=iface)
    except RuntimeError as e:
        if "winpcap" in str(e).lower() or "layer 2" in str(e).lower():
            logger.warning("Layer 2 capture unavailable (Npcap not installed); falling back to Layer 3 socket.")
            packets = sniff(count=count, timeout=timeout, iface=iface, L2socket=conf.L3socket)
        else:
            raise
    logger.info(f"Captured {len(packets)} packets.")
    return list(packets)


def parse_pcap_file(file_path: str) -> list:
    """Read packets from a .pcap or .pcapng file using Scapy."""
    from scapy.all import rdpcap
    packets = rdpcap(file_path)
    logger.info(f"Loaded {len(packets)} packets from {file_path}")
    return list(packets)


def packets_to_flows(packets: list) -> tuple:
    """
    Convert raw Scapy packets into NSL-KDD 41-feature DataFrame + flow metadata.

    Returns:
        (df_features, df_meta):
            df_features: DataFrame with 41 NSL-KDD feature columns ready for preprocessor.transform()
            df_meta:     DataFrame with Time, Source IP, Dest IP, Protocol, Port, Bytes, Flags
    """
    from scapy.all import IP, TCP, UDP, ICMP

    flows = defaultdict(lambda: {
        "packets": 0, "src_bytes": 0, "dst_bytes": 0,
        "start_time": None, "end_time": None,
        "protocol": "other", "service": "other",
        "flag": "SF", "dst_port": 0,
        "syn_errors": 0, "rej_errors": 0,
        "src_ip": "", "dst_ip": "", "raw_flags": "—",
    })

    dst_host_counts = defaultdict(int)
    dst_host_srv_counts = defaultdict(int)

    for pkt in packets:
        if not pkt.haslayer(IP):
            continue

        ip = pkt[IP]
        src_ip = ip.src
        dst_ip = ip.dst
        pkt_len = len(pkt)
        ts = float(getattr(pkt, "time", 0.0))

        proto = "other"
        dst_port = 0
        raw_flags = "—"
        nsl_flag = "SF"

        if pkt.haslayer(TCP):
            proto = "tcp"
            tcp = pkt[TCP]
            dst_port = int(tcp.dport)
            raw_flags = str(tcp.flags)
            nsl_flag = _tcp_flag_to_nsl(raw_flags)
        elif pkt.haslayer(UDP):
            proto = "udp"
            dst_port = int(pkt[UDP].dport)
        elif pkt.haslayer(ICMP):
            proto = "icmp"

        service = PORT_SERVICE_MAP.get(dst_port, "other")
        key = (src_ip, dst_ip, proto, dst_port)

        f = flows[key]
        f["src_ip"] = src_ip
        f["dst_ip"] = dst_ip
        f["protocol"] = proto
        f["service"] = service
        f["dst_port"] = dst_port
        f["raw_flags"] = raw_flags
        f["flag"] = nsl_flag
        f["packets"] += 1
        f["src_bytes"] += pkt_len
        if nsl_flag == "S0":
            f["syn_errors"] += 1
        elif nsl_flag in ("REJ", "RSTR"):
            f["rej_errors"] += 1

        if f["start_time"] is None or ts < f["start_time"]:
            f["start_time"] = ts
        if f["end_time"] is None or ts > f["end_time"]:
            f["end_time"] = ts

        dst_host_counts[dst_ip] += 1
        dst_host_srv_counts[(dst_ip, service)] += 1

    feature_rows = []
    meta_rows = []

    for (_, _, _, _), f in flows.items():
        dur = max(0, int((f["end_time"] or 0) - (f["start_time"] or 0)))
        cnt = max(1, f["packets"])
        dh_cnt = min(255, dst_host_counts[f["dst_ip"]])
        dh_srv = min(255, dst_host_srv_counts[(f["dst_ip"], f["service"])])
        serr = round(f["syn_errors"] / cnt, 2)
        rerr = round(f["rej_errors"] / cnt, 2)

        feature_rows.append({
            "duration": dur,
            "protocol_type": f["protocol"] if f["protocol"] in ("tcp", "udp", "icmp") else "tcp",
            "service": f["service"],
            "flag": f["flag"],
            "src_bytes": f["src_bytes"],
            "dst_bytes": f["dst_bytes"],
            "land": 1 if f["src_ip"] == f["dst_ip"] else 0,
            "wrong_fragment": 0,
            "urgent": 0,
            "hot": 0,
            "num_failed_logins": 0,
            "logged_in": 1 if f["service"] in ("http", "http_443", "ssh", "ftp") else 0,
            "num_compromised": 0,
            "root_shell": 0,
            "su_attempted": 0,
            "num_root": 0,
            "num_file_creations": 0,
            "num_shells": 0,
            "num_access_files": 0,
            "num_outbound_cmds": 0,
            "is_host_login": 0,
            "is_guest_login": 0,
            "count": min(511, cnt),
            "srv_count": min(511, dh_srv),
            "serror_rate": serr,
            "srv_serror_rate": serr,
            "rerror_rate": rerr,
            "srv_rerror_rate": rerr,
            "same_srv_rate": round(dh_srv / max(1, dh_cnt), 2),
            "diff_srv_rate": round(1.0 - (dh_srv / max(1, dh_cnt)), 2),
            "srv_diff_host_rate": 0.0,
            "dst_host_count": dh_cnt,
            "dst_host_srv_count": dh_srv,
            "dst_host_same_srv_rate": round(dh_srv / max(1, dh_cnt), 2),
            "dst_host_diff_srv_rate": round(1.0 - (dh_srv / max(1, dh_cnt)), 2),
            "dst_host_same_src_port_rate": 0.0,
            "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": serr,
            "dst_host_srv_serror_rate": serr,
            "dst_host_rerror_rate": rerr,
            "dst_host_srv_rerror_rate": rerr,
        })

        ts_str = (
            datetime.fromtimestamp(f["start_time"]).strftime("%H:%M:%S")
            if f["start_time"] else datetime.now().strftime("%H:%M:%S")
        )
        meta_rows.append({
            "Time": ts_str,
            "Source IP": f["src_ip"],
            "Dest IP": f["dst_ip"],
            "Protocol": f["protocol"].upper(),
            "Port": f["dst_port"],
            "Bytes": f"{f['src_bytes']} B",
            "Flags": f["raw_flags"],
        })

    return pd.DataFrame(feature_rows), pd.DataFrame(meta_rows)


def capture_live_flows_psutil(limit: int = 25) -> tuple:
    """
    Fallback live network capture using psutil.net_connections() when Npcap/Admin
    raw sockets are unavailable on Windows. Reads real active TCP/UDP connections
    without requiring administrator privileges.

    Returns:
        (df_features, df_meta)
    """
    import socket
    import psutil

    conns = psutil.net_connections(kind="inet")
    now_str = datetime.now().strftime("%H:%M:%S")

    feature_rows = []
    meta_rows = []
    dst_counts = defaultdict(int)
    for c in conns:
        if c.raddr:
            dst_counts[c.raddr.ip] += 1

    for c in conns:
        if not c.laddr or not c.raddr:
            continue
        if len(feature_rows) >= limit:
            break

        src_ip = c.laddr.ip
        dst_ip = c.raddr.ip
        dst_port = int(c.raddr.port)
        proto = "tcp" if c.type == socket.SOCK_STREAM else "udp"
        service = PORT_SERVICE_MAP.get(dst_port, "other")
        status = str(getattr(c, "status", "ESTABLISHED"))
        nsl_flag = "S0" if "SYN" in status else ("REJ" if "CLOSE" in status else "SF")
        dh_cnt = min(255, max(1, dst_counts[dst_ip]))

        feature_rows.append({
            "duration": 0,
            "protocol_type": proto,
            "service": service,
            "flag": nsl_flag,
            "src_bytes": 256,
            "dst_bytes": 512,
            "land": 1 if src_ip == dst_ip else 0,
            "wrong_fragment": 0,
            "urgent": 0,
            "hot": 0,
            "num_failed_logins": 0,
            "logged_in": 1 if status == "ESTABLISHED" else 0,
            "num_compromised": 0,
            "root_shell": 0,
            "su_attempted": 0,
            "num_root": 0,
            "num_file_creations": 0,
            "num_shells": 0,
            "num_access_files": 0,
            "num_outbound_cmds": 0,
            "is_host_login": 0,
            "is_guest_login": 0,
            "count": min(511, dh_cnt),
            "srv_count": min(511, dh_cnt),
            "serror_rate": 1.0 if nsl_flag == "S0" else 0.0,
            "srv_serror_rate": 1.0 if nsl_flag == "S0" else 0.0,
            "rerror_rate": 1.0 if nsl_flag == "REJ" else 0.0,
            "srv_rerror_rate": 1.0 if nsl_flag == "REJ" else 0.0,
            "same_srv_rate": 1.0,
            "diff_srv_rate": 0.0,
            "srv_diff_host_rate": 0.0,
            "dst_host_count": dh_cnt,
            "dst_host_srv_count": dh_cnt,
            "dst_host_same_srv_rate": 1.0,
            "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.0,
            "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 1.0 if nsl_flag == "S0" else 0.0,
            "dst_host_srv_serror_rate": 1.0 if nsl_flag == "S0" else 0.0,
            "dst_host_rerror_rate": 1.0 if nsl_flag == "REJ" else 0.0,
            "dst_host_srv_rerror_rate": 1.0 if nsl_flag == "REJ" else 0.0,
        })

        meta_rows.append({
            "Time": now_str,
            "Source IP": src_ip,
            "Dest IP": dst_ip,
            "Protocol": proto.upper(),
            "Port": dst_port,
            "Bytes": "Live Socket",
            "Flags": status,
        })

    return pd.DataFrame(feature_rows), pd.DataFrame(meta_rows)
