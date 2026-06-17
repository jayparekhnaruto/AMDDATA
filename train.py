"""
ml/train.py  (component 3 — the algorithms)
-------------------------------------------------------------------
Trains three models on the synthetic historical incident data:

  1. incident_type_clf   TF-IDF(signals) + KPI metrics -> catalog id (1..25)
  2. priority_clf        KPIs + blast-radius + triage -> P1/P2/P3
  3. kpi_anomaly         IsolationForest over KPI vectors (matrix "anomaly detection")

All artifacts saved to ml/models/ via joblib, consumed by the agent pipeline.

    python ml/train.py
"""
from __future__ import annotations
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "ml", "models")
DATA = os.path.join(ROOT, "data", "historical_incidents.csv")
METRIC_COLS = [f"m_{k}" for k in
               ["latency_ms", "jitter_ms", "packet_loss_pct", "if_util_pct",
                "cpu_pct", "crc_errors", "bgp_neighbors_down", "ospf_neighbors_down",
                "signal_db", "syn_per_sec", "http_5xx_per_min", "flaps_5min"]]


def main() -> None:
    os.makedirs(MODELS, exist_ok=True)
    df = pd.read_csv(DATA).fillna({"text": ""})
    print(f"loaded {len(df)} samples across {df.catalog_id.nunique()} incident types")

    # ---- 1. incident-type classifier (text + KPIs) ------------------------
    tfidf = TfidfVectorizer(max_features=400, ngram_range=(1, 2), min_df=2)
    Xtext = tfidf.fit_transform(df["text"])
    mscale = StandardScaler()
    Xmet = csr_matrix(mscale.fit_transform(df[METRIC_COLS].values))
    X = hstack([Xtext, Xmet]).tocsr()
    y = df["catalog_id"].values

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                          random_state=7, stratify=y)
    type_clf = RandomForestClassifier(n_estimators=200, max_depth=30,
                                      n_jobs=-1, random_state=7)
    type_clf.fit(Xtr, ytr)
    yp = type_clf.predict(Xte)
    print(f"  [type]     accuracy={accuracy_score(yte, yp):.3f} "
          f"macro-F1={f1_score(yte, yp, average='macro'):.3f}")

    # ---- 2. priority classifier (KPIs + blast radius + triage) ------------
    pcols = METRIC_COLS + ["affected_sites", "affected_users", "triage_rank"]
    Pscale = StandardScaler()
    XP = Pscale.fit_transform(df[pcols].values)
    yP = df["priority"].values
    XPtr, XPte, yPtr, yPte = train_test_split(XP, yP, test_size=0.2,
                                              random_state=7, stratify=yP)
    prio_clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=7)
    prio_clf.fit(XPtr, yPtr)
    pp = prio_clf.predict(XPte)
    print(f"  [priority] accuracy={accuracy_score(yPte, pp):.3f} "
          f"macro-F1={f1_score(yPte, pp, average='macro'):.3f}")

    # ---- 3. KPI anomaly detector ------------------------------------------
    anom = IsolationForest(n_estimators=200, contamination=0.15, random_state=7)
    anom.fit(mscale.transform(df[METRIC_COLS].values))
    flagged = (anom.predict(mscale.transform(df[METRIC_COLS].values)) == -1).mean()
    print(f"  [anomaly]  flagged fraction on incident KPIs={flagged:.3f}")

    joblib.dump(tfidf, os.path.join(MODELS, "tfidf.joblib"))
    joblib.dump(mscale, os.path.join(MODELS, "metric_scaler.joblib"))
    joblib.dump(type_clf, os.path.join(MODELS, "incident_type_clf.joblib"))
    joblib.dump(Pscale, os.path.join(MODELS, "priority_scaler.joblib"))
    joblib.dump(prio_clf, os.path.join(MODELS, "priority_clf.joblib"))
    joblib.dump(anom, os.path.join(MODELS, "kpi_anomaly.joblib"))
    with open(os.path.join(MODELS, "feature_spec.json"), "w") as f:
        json.dump({"metric_cols": METRIC_COLS, "priority_cols": pcols}, f, indent=2)
    print(f"saved 6 model artifacts -> {MODELS}")


if __name__ == "__main__":
    main()
