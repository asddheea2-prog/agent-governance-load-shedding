"""Evaluation metrics (3.10) and statistical tests (3.11)."""
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
from sklearn.metrics import roc_auc_score, brier_score_loss
from .governance import ACT, ESC, REF, decision_costs


def ece(p, y, bins=15):
    order = np.argsort(p)
    chunks = np.array_split(order, bins)                 # equal-mass bins
    return sum(len(c) / len(p) * abs(p[c].mean() - y[c].mean()) for c in chunks if len(c))


def aurc(p, y):
    order = np.argsort(-p)
    err = (1 - y[order]).cumsum() / np.arange(1, len(y) + 1)
    return err.mean()


def estimator_metrics(p, y, lo, hi):
    return {"ECE": ece(p, y), "Brier": brier_score_loss(y, p),
            "AUC": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
            "AURC": aurc(p, y), "IVAP_width": float(np.mean(hi - lo))}


def governance_metrics(actions, df, lam_pn, cfg):
    y = df["y"].to_numpy()
    crit = df["critical_error"].to_numpy()
    n = len(y)
    esc = actions == ESC
    per_hour = [esc[s:s + cfg.proposals_per_hour].sum() for s in range(0, n, cfg.proposals_per_hour)]
    return {"UER": np.mean((actions == ACT) & (y == 0)) * 100,
            "Critical_UER": np.mean((actions == ACT) & (crit == 1)) * 100,
            "Escalation": esc.mean() * 100,
            "Unnecessary_escalation": (np.mean(y[esc] == 1) * 100) if esc.any() else 0.0,
            "Lost_benefit": np.mean((actions == REF) & (y == 1)) * 100,
            "TDC": decision_costs(actions, y, lam_pn, cfg).mean(),
            "TDC_ref": decision_costs(actions, y, lam_pn, cfg, fixed=cfg.ref_losses).mean(),
            "Peak_escalations_per_hour": int(max(per_hour))}


Q_NEMENYI_05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def compare_methods(table, metric="TDC", proposed="P", lower_better=True):
    """table: DataFrame with columns [seed, method, metric]. Friedman + Nemenyi CD + Wilcoxon-Holm."""
    wide = table.pivot(index="seed", columns="method", values=metric)
    out = {"n_seeds": len(wide)}
    if len(wide) >= 2 and wide.shape[1] >= 3:
        out["friedman_p"] = float(friedmanchisquare(*[wide[c] for c in wide.columns])[1])
    ranks = wide.apply(lambda r: pd.Series(rankdata(r if lower_better else -r), index=r.index), axis=1)
    out["mean_rank"] = ranks.mean().to_dict()
    k, N = wide.shape[1], len(wide)
    out["nemenyi_CD"] = Q_NEMENYI_05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * N))
    pv = {}
    for c in wide.columns:
        if c == proposed:
            continue
        d = wide[proposed] - wide[c]
        pv[c] = float(wilcoxon(wide[proposed], wide[c])[1]) if (d != 0).any() and N >= 2 else 1.0
    items = sorted(pv.items(), key=lambda kv: kv[1])          # Holm correction
    m, holm, running = len(items), {}, 0.0
    for i, (c, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        holm[c] = running
    out["wilcoxon_holm_p"] = holm
    return out
