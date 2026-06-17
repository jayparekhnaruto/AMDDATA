"""
ml/make_dataset.py  (component 3 — historical data, with realistic noise)
-------------------------------------------------------------------
Replays the log engine to synthesize a labelled "historical incidents" dataset.
Each row = one correlated alarm cluster aggregated into features + labels.

Realism controls (so the classifier is believable, not a trivial 100%):
  * text variation   - per record we keep a random subset of the symptom signals,
                       shuffle them, and paraphrase via a synonym table, so no two
                       records read identically.
  * sibling overlap  - with prob --overlap-rate we bleed a *similar* incident's
                       symptoms AND KPI signature into the record (label stays the
                       true type). This is feature overlap: the realistic kind.
  * label noise      - with prob --label-noise we mis-label the record as a sibling
                       (simulates human mis-ticketing). Ground truth is retained in
                       a `true_catalog_id` column for analysis.
  * no label leak    - alarm messages no longer embed the literal incident type.

    python ml/make_dataset.py --per-type 3200            # -> 80,000 rows
    python ml/make_dataset.py --per-type 3200 --overlap-rate 0.3 --label-noise 0.06
Produces: data/historical_incidents.csv
"""
from __future__ import annotations
import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from log_engine.generator import generate_burst, load_matrix, spike_for  # noqa: E402

METRIC_KEYS = ["latency_ms", "jitter_ms", "packet_loss_pct", "if_util_pct",
               "cpu_pct", "crc_errors", "bgp_neighbors_down", "ospf_neighbors_down",
               "signal_db", "syn_per_sec", "http_5xx_per_min", "flaps_5min"]

# Incidents that genuinely share symptoms/KPIs and that a real NOC (or model)
# would confuse. An incident can sit in several groups; its "siblings" are the
# union. This is what concentrates the confusion into believable pairs.
SIMILAR_GROUPS = [
    {2, 11, 18, 19},            # routing / path selection (BGP, OSPF, fallback, bad path)
    {1, 7, 8, 16},              # link / physical down (flap, fiber cut, power, port)
    {1, 3, 5, 7},               # last-mile / link quality + down
    {3, 9, 11, 19, 23},         # latency / loss / retransmit / transport
    {4, 12, 17, 21},            # capacity / CPU / storm
    {12, 13, 22},               # security / anomalous traffic (DoS, IDS, virus)
    {10, 20, 21, 23, 24, 25},   # app / service / L7 / session / DNS / GSLB
    {8, 14, 15},                # change / firmware / outage
    {6, 16},                    # IP / access layer
]

# Light paraphrase table applied to individual signal phrases for lexical variety.
SYNONYMS = {
    "high latency": ["latency spike", "elevated RTT", "high RTT"],
    "latency jumps": ["latency spike", "RTT jump"],
    "packet loss": ["packet drops", "frame loss"],
    "packet drops": ["packet loss", "dropped frames"],
    "jitter": ["jitter spike", "variable delay"],
    "cpu spike": ["high CPU", "CPU saturation", "CPU at 99%"],
    "link down": ["interface down", "link failure", "link lost"],
    "timeout": ["timeouts", "request timeout", "connection timeout"],
    "app slowness": ["application slowness", "slow app response"],
    "application slowness": ["app slowness", "degraded app performance"],
    "retransmission": ["retransmits", "tcp retransmissions"],
    "failed logins": ["login failures", "auth failures"],
    "login failures": ["failed logins", "authentication failures"],
    "high broadcast traffic": ["broadcast storm", "excessive broadcast"],
}


def _siblings_map() -> dict[int, list[int]]:
    out: dict[int, set] = {}
    for g in SIMILAR_GROUPS:
        for i in g:
            out.setdefault(i, set()).update(g)
    for i in out:
        out[i].discard(i)
    return {i: sorted(v) for i, v in out.items()}


SIBLINGS = _siblings_map()


def paraphrase(sig: str) -> str:
    low = sig.lower().strip()
    for key, alts in SYNONYMS.items():
        if key in low and random.random() < 0.5:
            return low.replace(key, random.choice(alts))
    return low


def vary_signals(symptoms: str) -> list[str]:
    """Keep a random subset of the symptom signals, shuffle, paraphrase."""
    sigs = [s.strip() for s in symptoms.split(",") if s.strip()]
    if not sigs:
        return sigs
    k = max(1, round(len(sigs) * random.uniform(0.55, 1.0)))
    sigs = random.sample(sigs, k)
    random.shuffle(sigs)
    return [paraphrase(s) for s in sigs]


def triage_rank(triage: str) -> int:
    t = (triage or "").lower()
    if "critical" in t:
        return 3
    if "high" in t:
        return 2
    return 1


def synth_priority(row: dict, affected_sites: int, affected_users: int) -> str:
    """Ground-truth priority (from the true incident's severity + blast radius)."""
    rank = triage_rank(row["triage"])
    base = {3: "P1", 2: "P2", 1: "P3"}[rank]
    order = ["P3", "P2", "P1"]
    i = order.index(base)
    if affected_sites >= 3 or affected_users >= 500:
        i = min(i + 1, 2)
    if affected_users < 15 and rank <= 2:
        i = max(i - 1, 0)
    return order[i]


def aggregate_cluster(events: list[dict]) -> dict:
    real = [e for e in events if e["catalog_hint"] != 0]
    signals = " ".join(sorted({e["signal"] for e in real}))
    msgs = " ".join(e["message"] for e in real)
    mets = {k: [] for k in METRIC_KEYS}
    for e in real:
        m = json.loads(e["metrics_json"] or "{}")
        for k in METRIC_KEYS:
            if k in m:
                mets[k].append(float(m[k]))
    agg = {f"m_{k}": (float(np.mean(v)) if v else 0.0) for k, v in mets.items()}
    agg["text"] = (signals + " " + msgs).lower()
    agg["event_count"] = len(events)
    agg["real_count"] = len(real)
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-type", type=int, default=3200)        # 25 * 3200 = 80k
    ap.add_argument("--overlap-rate", type=float, default=0.3,
                    help="fraction of records that bleed in a sibling's symptoms+KPIs")
    ap.add_argument("--label-noise", type=float, default=0.06,
                    help="fraction of records mis-labelled as a sibling")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    matrix = load_matrix()
    by_id = {r["id"]: r for r in matrix}
    rows = []

    for row in matrix:
        tid = row["id"]
        sibs = SIBLINGS.get(tid, [])
        for _ in range(args.per_type):
            sigs = vary_signals(row["symptoms"])
            overrides: dict = {}

            # sibling overlap: inject a similar incident's symptoms + KPI signature
            if sibs and random.random() < args.overlap_rate:
                sib_id = random.choice(sibs)
                sib_sigs = vary_signals(by_id[sib_id]["symptoms"])
                sigs += random.sample(sib_sigs, k=min(len(sib_sigs), random.randint(1, 2)))
                random.shuffle(sigs)
                sm = spike_for(sib_id)                       # sibling KPI signature
                if sm:
                    for kk in random.sample(list(sm), k=min(len(sm), random.randint(1, 2))):
                        overrides[kk] = sm[kk]

            ev = generate_burst(row, noise=random.randint(2, 7), signals=sigs,
                                metric_overrides=overrides, include_type_tag=False)
            agg = aggregate_cluster(ev)

            sites = random.choices([1, 1, 1, 2, 3, 5], k=1)[0]
            users = int(np.random.lognormal(4.0, 1.4))

            # label noise: sometimes the ticket is filed under the wrong (similar) type
            label_id = tid
            if sibs and random.random() < args.label_noise:
                label_id = random.choice(sibs)

            agg.update({
                "affected_sites": sites,
                "affected_users": users,
                "triage_rank": triage_rank(row["triage"]),
                "catalog_id": label_id,                  # the (possibly noisy) label
                "issue": by_id[label_id]["issue"],
                "true_catalog_id": tid,                  # retained ground truth
                "priority": synth_priority(row, sites, users),
            })
            rows.append(agg)

    df = pd.DataFrame(rows).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    out = os.path.join(ROOT, "data", "historical_incidents.csv")
    df.to_csv(out, index=False)
    mislabelled = int((df["catalog_id"] != df["true_catalog_id"]).sum())
    print(f"wrote {len(df)} historical incidents -> {out}")
    print(f"  per-type (true): {df['true_catalog_id'].value_counts().min()}"
          f"..{df['true_catalog_id'].value_counts().max()}")
    print(f"  label noise injected: {mislabelled} rows "
          f"({100*mislabelled/len(df):.1f}%)")
    print(f"  priority mix: {df['priority'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
