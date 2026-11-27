# NSL-KDD Dataset Description

## Overview
The **NSL-KDD** dataset is an improved version of the KDD Cup 1999 dataset, widely used for evaluating Network Intrusion Detection Systems.

## Download
- Official source: https://www.unb.ca/cic/datasets/nsl.html
- Required files:
  - `KDDTrain+.txt` → place in `data/raw/`
  - `KDDTest+.txt`  → place in `data/raw/`

## Dataset Stats
| Split | Records |
|-------|---------|
| Training | 125,973 |
| Testing  | 22,544  |
| Total    | 148,517 |

## Features (41 total)
### Basic Features (1–9)
| # | Feature | Type | Description |
|---|---------|------|-------------|
| 1 | duration | continuous | Length of connection (seconds) |
| 2 | protocol_type | symbolic | tcp / udp / icmp |
| 3 | service | symbolic | Destination network service (http, ftp...) |
| 4 | flag | symbolic | Normal/error status of connection |
| 5 | src_bytes | continuous | Bytes from source to destination |
| 6 | dst_bytes | continuous | Bytes from destination to source |
| 7 | land | discrete | 1 if source/dest same host/port |
| 8 | wrong_fragment | continuous | Number of wrong fragments |
| 9 | urgent | continuous | Number of urgent packets |

### Content Features (10–22) — Domain knowledge
Includes: hot, num_failed_logins, logged_in, num_compromised, root_shell, etc.

### Traffic Features (23–31) — 2-second time window
Includes: count, srv_count, serror_rate, rerror_rate, same_srv_rate, etc.

### Host-Based Traffic Features (32–41) — 100-connection window
Includes: dst_host_count, dst_host_srv_count, dst_host_same_srv_rate, etc.

## Attack Categories
| Category | Attack Types |
|----------|-------------|
| **Normal** | — |
| **DoS** (Denial of Service) | neptune, back, land, pod, smurf, teardrop, mailbomb, apache2, processtable, udpstorm |
| **Probe** (Surveillance) | ipsweep, nmap, portsweep, satan, mscan, saint |
| **R2L** (Remote-to-Local) | ftp_write, guess_passwd, imap, multihop, phf, spy, warezclient, warezmaster, sendmail, named, snmpgetattack, snmpguess, worm, xlock, xsnoop, httptunnel |
| **U2R** (User-to-Root) | buffer_overflow, loadmodule, perl, rootkit, ps, sqlattack, xterm |

## Class Imbalance
- Normal and DoS are heavily over-represented
- U2R and R2L have very few samples → handle with SMOTE

---

# CICIDS-2017 Dataset Description

## Overview
The **CICIDS-2017** dataset (Canadian Institute for Cybersecurity) is a modern benchmark dataset containing benign and up-to-date common attacks, extracted with CICFlowMeter (~78–85 flow features).

## Kaggle Sources
- `chethuhn/network-intrusion-dataset` → https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset
- `bertvankeulen/cicids-2017` → https://www.kaggle.com/datasets/bertvankeulen/cicids-2017

Place the downloaded CSV files into `data/raw/cicids2017/`.

## Attack Categories Mapped in This Project
| Mapped Class | Original CICIDS-2017 Labels |
|--------------|-----------------------------|
| **Normal** | `BENIGN` |
| **DoS/DDoS** | `DDoS`, `DoS Hulk`, `DoS GoldenEye`, `DoS slowloris`, `DoS Slowhttptest`, `Heartbleed` |
| **PortScan** | `PortScan` |
| **Brute Force** | `FTP-Patator`, `SSH-Patator` |
| **Web Attack** | `Web Attack - Brute Force`, `Web Attack - XSS`, `Web Attack - Sql Injection` |
| **Botnet** | `Bot` |
| **Infiltration** | `Infiltration` |
