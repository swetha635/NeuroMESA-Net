
from __future__ import annotations

import numpy as np
import pandas as pd

ADNI_ORDER = {"CN": 0, "MCI": 1, "AD": 2}

ENDPOINTS = {
    "CN_to_MCI": {"cohort": "ADNI", "baseline": lambda s: s == 0, "target": lambda s: s >= 1, "state": "dx"},
    "MCI_to_AD": {"cohort": "ADNI", "baseline": lambda s: s == 1, "target": lambda s: s >= 2, "state": "dx"},
    "earlyPD_to_advancedPD": {"cohort": "PPMI", "baseline": lambda s: s <= 2, "target": lambda s: s >= 3, "state": "hy"},
}


def _encode_state(visits: pd.DataFrame, kind: str) -> pd.Series:
    if kind == "dx":
        return visits["diagnosis"].map(ADNI_ORDER)
    return pd.to_numeric(visits["hoehn_yahr"], errors="coerce")


def derive_endpoint(visits: pd.DataFrame, endpoint: str) -> pd.DataFrame:
    """visits: subject_id, months (from baseline), diagnosis and/or hoehn_yahr (OFF state for PPMI).

    Returns subject_id, at_risk, time_months, event, reverter for the endpoint.
    """
    spec = ENDPOINTS[endpoint]
    v = visits.copy()
    v["state"] = _encode_state(v, spec["state"])
    v = v.dropna(subset=["state", "months"]).sort_values(["subject_id", "months"])
    rows = []
    for sid, g in v.groupby("subject_id"):
        states, months = g["state"].to_numpy(), g["months"].to_numpy(float)
        if not spec["baseline"](states[0]) or len(states) < 2:
            continue
        reached = np.array([spec["target"](s) for s in states])
        event, t, reverter = 0, months[-1], False
        first_hits = np.where(reached)[0]
        if first_hits.size:
            persistent = [i for i in first_hits if reached[i:].all()]
            if persistent:
                event, t = 1, months[persistent[0]]
                reverter = bool(first_hits[0] < persistent[0])
            else:
                reverter = True
        rows.append({"subject_id": sid, "at_risk": True, "time_months": float(t),
                     "event": int(event), "reverter": reverter,
                     "first_hit_months": float(months[first_hits[0]]) if first_hits.size else np.nan})
    return pd.DataFrame(rows)


def attach_endpoints(participants: pd.DataFrame, visits: pd.DataFrame,
                     endpoints=tuple(ENDPOINTS)) -> pd.DataFrame:
    """Add <ep>_at_risk, <ep>_time, <ep>_event, <ep>_reverter columns to the participant table."""
    out = participants.copy()
    for ep in endpoints:
        coh = ENDPOINTS[ep]["cohort"]
        ev = derive_endpoint(visits[visits["subject_id"].str.startswith(coh)], ep)
        ev = ev.rename(columns={"at_risk": f"{ep}_at_risk", "time_months": f"{ep}_time", "event": f"{ep}_event",
                                "reverter": f"{ep}_reverter", "first_hit_months": f"{ep}_first_hit"})
        out = out.merge(ev, on="subject_id", how="left")
        out[f"{ep}_at_risk"] = out[f"{ep}_at_risk"].fillna(False).astype(bool)
        out[f"{ep}_reverter"] = out[f"{ep}_reverter"].fillna(False).astype(bool)
    return out


def endpoint_arrays(df: pd.DataFrame, endpoint: str, include_reverters: bool = False):
    """time, event and mask arrays for one endpoint; reverters handled as in the sensitivity analysis."""
    at_risk = df[f"{endpoint}_at_risk"].to_numpy(bool)
    rev = df[f"{endpoint}_reverter"].to_numpy(bool)
    time = df[f"{endpoint}_time"].to_numpy(float)
    event = df[f"{endpoint}_event"].fillna(0).to_numpy(int)
    if include_reverters:
        if endpoint == "CN_to_MCI":
            fh = df[f"{endpoint}_first_hit"].to_numpy(float)
            time = np.where(rev & ~np.isnan(fh), fh, time)
            event = np.where(rev, 1, event)
        else:
            event = np.where(rev & (event == 0), 0, event)
        mask = at_risk
    else:
        mask = at_risk & ~rev
    return np.nan_to_num(time), event, mask


def endpoint_summary(df: pd.DataFrame, endpoint: str) -> dict:
    t, e, m = endpoint_arrays(df, endpoint)
    t, e = t[m], e[m]
    q = np.percentile(t, [25, 50, 75]) if len(t) else [np.nan] * 3
    return {"endpoint": endpoint, "participants": int(m.sum()), "events": int(e.sum()),
            "censored": int((1 - e).sum()), "follow_up_median": q[1], "follow_up_iqr": (q[0], q[2]),
            "reverters": int(df[f"{endpoint}_reverter"].sum())}
