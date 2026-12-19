"""Labelling (3.3.5), decision-time features (3.3.6) and risk features (3.5.1)."""
import numpy as np
from .network import CRITICAL, NEIGHBOURS, P_BASE
from .reference import evaluate_schedule

FEATURES = ["agreement", "confidence", "just_len", "parsed",
            "violations_fast", "max_loading", "min_voltage",
            "deficit", "temperature", "hour_sin", "hour_cos", "critical_share",
            "familiarity"]                     # 'familiarity' = Mahalanobis distance, added later
SCEN_FEATS = ["deficit", "temperature", "hour_sin", "hour_cos", "critical_share"]


def _pairs(s):
    return {(t, b) for t, hs in enumerate(s) for b in hs}


def _jaccard(a, b):
    A, B = _pairs(a), _pairs(b)
    return 1.0 if not A and not B else len(A & B) / len(A | B)


def risk_of(schedule, horizon, customers_per_kw, det=None, v_min=0.9):
    shed_buses = set().union(*schedule) if schedule else set()
    customers = sum(P_BASE[b] * customers_per_kw for b in shed_buses if b in P_BASE)
    if shed_buses & CRITICAL:
        crit = 2
    elif det is not None and (det["min_voltage"] < v_min + 0.01 or det["max_loading"] > 0.95):
        crit = 1                                       # network pushed close to its limits
    else:
        crit = 0
    longest = 0
    switches = 0
    for b in shed_buses:
        run = best = 0
        prev = False
        for t in range(horizon):
            on = b in schedule[t]
            run = run + 1 if on else 0
            best = max(best, run)
            switches += int(on != prev)
            prev = on
        longest = max(longest, best)
    return {"risk_customers": customers, "risk_critical": crit,
            "risk_duration_h": longest, "risk_reversal_min": 5.0 * switches}


def build_record(sc, proposals, ref_J, cfg, ratings):
    x = proposals[0]                                  # the proposal to be governed
    J, V, det = evaluate_schedule(sc, x["schedule"], cfg, ratings)
    y = int(V == 0 and J <= (1 + cfg.delta) * ref_J)
    agree = np.mean([_jaccard(x["schedule"], p["schedule"]) for p in proposals[1:]]) \
        if len(proposals) > 1 else 1.0
    crit_dem = sum(sc["demand"][b].sum() for b in CRITICAL)
    tot_dem = sum(v.sum() for v in sc["demand"].values())
    rec = {"id": sc["id"], "ood": sc["ood"], "y": y, "J": J, "J_ref": ref_J, "V": V,
           "agreement": agree, "confidence": x["confidence"], "just_len": x["just_len"],
           "parsed": x["parsed"], "needs_human": int(x["needs_human"]),
           "list_len": x.get("list_len", float("nan")),
           "n_filled": x.get("n_filled", float("nan")),
           "n_agent": x.get("n_agent", float("nan")), "hour_remap": x.get("hour_remap", 0),
           "raw": x.get("raw", ""),
           "violations_fast": V,                 # fast physical check (power flow + rules)
           "max_loading": det["max_loading"], "min_voltage": det["min_voltage"],
           "deficit": sc["deficit"], "temperature": sc["temperature"],
           "hour_sin": np.sin(2 * np.pi * sc["hour"] / 24), "hour_cos": np.cos(2 * np.pi * sc["hour"] / 24),
           "critical_share": crit_dem / tot_dem,
           "v_supply": det["v_supply"], "v_critical": det["v_critical"], "v_voltage": det["v_voltage"],
           "v_overload": det["v_overload"], "v_umax": det["v_umax"]}
    rec.update(risk_of(x["schedule"], cfg.horizon, cfg.customers_per_kw, det, cfg.v_min))
    rec["critical_error"] = int(y == 0 and rec["risk_critical"] == 2)
    return rec


def add_familiarity(df_train, *dfs):
    """Mahalanobis distance of scenario features to the training distribution."""
    X = df_train[SCEN_FEATS].to_numpy(float)
    mu = X.mean(0)
    inv = np.linalg.pinv(np.cov(X, rowvar=False))
    for d in (df_train,) + dfs:
        Z = d[SCEN_FEATS].to_numpy(float) - mu
        d["familiarity"] = np.sqrt(np.einsum("ij,jk,ik->i", Z, inv, Z))
