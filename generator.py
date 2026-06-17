"""
log_engine/generator.py  (component 2)
-------------------------------------------------------------------
Synthetic NOC telemetry generator. For any of the 25 catalog incidents it emits
a realistic *burst* of correlated alarms + interleaved background noise, so the
downstream triage/noise-reduction stage has something real to collapse.

Modes:
    python log_engine/generator.py --catalog 7 --site MUM-DC --stream
        -> POSTs each event to the ingestion API (component 2 -> portal via API)
    python log_engine/generator.py --catalog 7 --batch
        -> writes events straight into raw_events (offline demo / training data)
    python log_engine/generator.py --replay-all
        -> one burst per catalog id (great for seeding ML training data)
"""
from __future__ import annotations
import argparse
import json
import os
import random
import sqlite3
import time
import uuid
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "db", "noc.db")
MATRIX = os.path.join(ROOT, "data", "incident_matrix.json")

SITES = ["MUM-DC", "PUN-BR01", "DEL-DC", "BLR-BR07", "HYD-BR03",
         "AHM-BR12", "KOL-BR05", "CHN-DC", "JAI-VSAT09", "GUW-VSAT02"]
DEVICES = ["RTR", "SW", "FW", "LB", "DNS", "VSAT", "APP", "UPS"]

# Map each catalog row's `type` to a plausible telemetry source + device class.
SOURCE_BY_TYPE = {
    "WAN": ("syslog", "RTR"), "Routing": ("syslog", "RTR"), "Carrier": ("probe", "RTR"),
    "Capacity": ("netflow", "SW"), "VSAT": ("snmp", "VSAT"), "IPAM": ("syslog", "SW"),
    "Physical": ("snmp", "RTR"), "Infrastructure": ("snmp", "UPS"),
    "Quality": ("probe", "RTR"), "Service": ("probe", "DNS"), "Security": ("siem", "FW"),
    "SOC": ("siem", "FW"), "Change": ("syslog", "RTR"), "Firmware": ("syslog", "RTR"),
    "Access": ("snmp", "SW"), "Switching": ("snmp", "SW"), "IGP": ("syslog", "RTR"),
    "GSLB": ("probe", "LB"), "Server": ("apm", "APP"), "Application": ("apm", "APP"),
    "Endpoint": ("netflow", "SW"), "Transport": ("apm", "APP"),
    "Session": ("apm", "APP"), "Auth": ("apm", "APP"), "Middleware": ("apm", "APP"),
}

# Background "noise" log lines that should be suppressed by noise reduction.
NOISE_LINES = [
    ("info", "Interface GigabitEthernet0/1 line protocol changed state to up"),
    ("info", "NTP clock synchronized to 10.0.0.1"),
    ("info", "SNMP cold start trap received"),
    ("notice", "Config archive snapshot completed"),
    ("info", "DHCP lease renewed for client"),
    ("notice", "Backup job started on scheduler"),
    ("info", "LLDP neighbor table refreshed"),
]


def _source_for(itype: str) -> tuple[str, str]:
    for key, val in SOURCE_BY_TYPE.items():
        if key.lower() in itype.lower():
            return val
    return ("syslog", "RTR")


def _severity_for(triage: str) -> str:
    t = (triage or "").lower()
    if "critical" in t:
        return random.choice(["critical", "critical", "major"])
    if "high" in t:
        return random.choice(["major", "major", "minor"])
    return random.choice(["minor", "warning"])


def load_matrix() -> list[dict]:
    with open(MATRIX, "r", encoding="utf-8") as f:
        return json.load(f)


# Per-incident KPI signatures. Lambdas so each call draws fresh random values.
# Deliberately overlapping across similar incidents (e.g. 11/19/3/9 all move
# latency+loss; 12/13/22/23 all move syn_per_sec; 10/20/21/24 all move http_5xx;
# 1/16 share flaps+crc) so the boundary between sibling types is genuinely fuzzy.
SPIKES = {
    1:  lambda: {"flaps_5min": random.randint(6, 20), "crc_errors": random.randint(40, 300)},
    2:  lambda: {"bgp_neighbors_down": random.randint(1, 3), "packet_loss_pct": round(random.uniform(20, 100), 1)},
    3:  lambda: {"latency_ms": round(random.uniform(120, 400), 1), "jitter_ms": round(random.uniform(20, 80), 1), "packet_loss_pct": round(random.uniform(2, 12), 2)},
    4:  lambda: {"if_util_pct": round(random.uniform(91, 99), 1)},
    5:  lambda: {"signal_db": round(random.uniform(-95, -78), 1)},
    7:  lambda: {"if_util_pct": 0.0, "packet_loss_pct": 100.0},
    8:  lambda: {"cpu_pct": 0.0, "packet_loss_pct": 100.0},
    9:  lambda: {"packet_loss_pct": round(random.uniform(5, 30), 2)},
    10: lambda: {"http_5xx_per_min": random.randint(20, 90)},
    11: lambda: {"latency_ms": round(random.uniform(80, 200), 1), "jitter_ms": round(random.uniform(10, 30), 1)},
    12: lambda: {"syn_per_sec": random.randint(8000, 60000), "cpu_pct": round(random.uniform(85, 99), 1)},
    13: lambda: {"syn_per_sec": random.randint(1000, 8000)},
    16: lambda: {"flaps_5min": random.randint(2, 8), "crc_errors": random.randint(5, 60)},
    17: lambda: {"cpu_pct": round(random.uniform(85, 99), 1), "if_util_pct": round(random.uniform(85, 99), 1)},
    18: lambda: {"ospf_neighbors_down": random.randint(1, 2)},
    19: lambda: {"packet_loss_pct": round(random.uniform(3, 15), 2), "latency_ms": round(random.uniform(80, 250), 1)},
    20: lambda: {"http_5xx_per_min": random.randint(5, 30)},
    21: lambda: {"http_5xx_per_min": random.randint(15, 70), "cpu_pct": round(random.uniform(85, 99), 1)},
    22: lambda: {"syn_per_sec": random.randint(2000, 15000), "http_5xx_per_min": random.randint(0, 5)},
    23: lambda: {"syn_per_sec": random.randint(3000, 20000), "packet_loss_pct": round(random.uniform(1, 8), 2)},
    24: lambda: {"http_5xx_per_min": random.randint(10, 50)},
}


def spike_for(iid: int) -> dict:
    """Fresh random KPI spike dict for an incident id (empty if none defined)."""
    fn = SPIKES.get(iid)
    return fn() if fn else {}


def _metrics_for(row: dict) -> dict:
    """Numeric KPIs aligned to the incident type (used by anomaly/ML stages)."""
    base = {
        "latency_ms": round(random.uniform(8, 25), 1),
        "jitter_ms": round(random.uniform(0.5, 4), 1),
        "packet_loss_pct": round(random.uniform(0, 0.4), 2),
        "if_util_pct": round(random.uniform(20, 60), 1),
        "cpu_pct": round(random.uniform(10, 45), 1),
        "crc_errors": random.randint(0, 5),
        "bgp_neighbors_down": 0, "ospf_neighbors_down": 0,
        "signal_db": round(random.uniform(-50, -40), 1),
        "syn_per_sec": random.randint(50, 400),
        "http_5xx_per_min": random.randint(0, 3),
        "flaps_5min": 0,
    }
    base.update(spike_for(row["id"]))
    return base


def generate_burst(row: dict, site: str | None = None,
                   noise: int = 4, signals: list[str] | None = None,
                   metric_overrides: dict | None = None,
                   include_type_tag: bool = True) -> list[dict]:
    """Return one correlated alarm cluster + interleaved noise for `row`.

    signals          : override the symptom list (training augmentation uses this
                       to subset, reorder, paraphrase, or inject sibling signals).
    metric_overrides : merged over the per-type KPIs (used to bleed a sibling
                       incident's KPI signature in, creating realistic overlap).
    include_type_tag : append the literal incident type to each alarm message.
                       True for the live demo; False for ML training data so the
                       classifier can't read the label straight out of the text.
    """
    site = site or random.choice(SITES)
    source, devclass = _source_for(row["type"])
    device = f"{site}-{devclass}{random.randint(1, 4):02d}"
    severity = _severity_for(row["triage"])
    sig_list = (signals if signals is not None
                else [s.strip() for s in row["symptoms"].split(",") if s.strip()])
    mets = _metrics_for(row)
    if metric_overrides:
        mets.update(metric_overrides)
    metrics_json = json.dumps(mets)
    t0 = datetime.now(timezone.utc)
    events: list[dict] = []

    # one event per symptom signal (the real, correlated cluster)
    for i, sig in enumerate(sig_list):
        tag = f" [{row['type']}]" if include_type_tag else ""
        events.append({
            "event_id": uuid.uuid4().hex,
            "ts": (t0 + timedelta(seconds=i * random.uniform(1, 8))).isoformat(),
            "device": device, "site": site, "severity": severity,
            "source": source, "signal": sig,
            "message": f"%{devclass}-{severity.upper()}: {sig} on {device}{tag}",
            "metrics_json": metrics_json,
            "catalog_hint": row["id"],
        })
    # duplicate a couple of the same alarms (the flapping/repeat that triage collapses)
    for _ in range(random.randint(1, 3)):
        dup = dict(random.choice(events))
        dup["event_id"] = uuid.uuid4().hex
        dup["ts"] = (t0 + timedelta(seconds=random.uniform(1, 20))).isoformat()
        events.append(dup)
    # background noise that must be suppressed
    for _ in range(noise):
        sev, line = random.choice(NOISE_LINES)
        events.append({
            "event_id": uuid.uuid4().hex,
            "ts": (t0 + timedelta(seconds=random.uniform(0, 25))).isoformat(),
            "device": device, "site": site, "severity": sev,
            "source": "syslog", "signal": line.split(" ")[0],
            "message": line, "metrics_json": json.dumps({}),
            "catalog_hint": 0,  # 0 = noise
        })
    random.shuffle(events)
    return events


# ----------------------------------------------------------------------------
def write_batch(events: list[dict], db_path: str = DB_PATH) -> None:
    conn = sqlite3.connect(db_path)
    conn.executemany(
        """INSERT OR REPLACE INTO raw_events
           (event_id, ts, device, site, severity, source, signal, message,
            metrics_json, catalog_hint, processed)
           VALUES (:event_id,:ts,:device,:site,:severity,:source,:signal,
                   :message,:metrics_json,:catalog_hint,0)""",
        events,
    )
    conn.commit()
    conn.close()


def stream(events: list[dict], url: str) -> None:
    import requests
    for e in events:
        try:
            requests.post(f"{url}/ingest", json=e, timeout=5)
            time.sleep(random.uniform(0.05, 0.3))
        except Exception as exc:  # pragma: no cover
            print("stream error:", exc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", type=int, help="catalog id 1..25")
    ap.add_argument("--site", type=str, default=None)
    ap.add_argument("--noise", type=int, default=4)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--replay-all", action="store_true")
    ap.add_argument("--repeat", type=int, default=1, help="bursts per incident (training volume)")
    ap.add_argument("--url", default="http://localhost:8002")
    args = ap.parse_args()
    matrix = {r["id"]: r for r in load_matrix()}

    def do(row):
        ev = generate_burst(row, args.site, args.noise)
        if args.stream:
            stream(ev, args.url)
        else:
            write_batch(ev)
        return len(ev)

    total = 0
    if args.replay_all:
        for _ in range(args.repeat):
            for rid, row in matrix.items():
                total += do(row)
        print(f"replayed {len(matrix)} incidents x{args.repeat} -> {total} events")
    elif args.catalog:
        for _ in range(args.repeat):
            total += do(matrix[args.catalog])
        print(f"generated {total} events for catalog {args.catalog} ({matrix[args.catalog]['issue']})")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
