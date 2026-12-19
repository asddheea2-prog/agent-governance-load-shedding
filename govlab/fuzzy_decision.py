"""Fuzzy decision-making with the thesis scale (Table 3.3), expert aggregation, loss functions (3.5) and
estimator selection with fuzzy decision-making, TOPSIS and VIKOR (3.7)."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

SCALE = {"VH": (0.00, 0.10, 0.30), "H": (0.10, 0.30, 0.50),
         "L": (0.30, 0.50, 0.75), "N": (0.50, 0.75, 0.90)}
_C = {k: sum(v) / 3 for k, v in SCALE.items()}
C_MIN, C_MAX = min(_C.values()), max(_C.values())        # 0.133 and 0.717
CLASSES = ["R1", "R2", "R3", "R4"]
CRITERIA = ["C1", "C2", "C3", "C4"]


def centroid01(term):
    return (_C[term] - C_MIN) / (C_MAX - C_MIN)


def kendall_w(scores):
    """scores: experts x items. Kendall's coefficient of concordance."""
    R = np.vstack([rankdata(r) for r in scores])
    m, n = R.shape
    S = ((R.sum(0) - m * (n + 1) / 2) ** 2).sum()
    return 12 * S / (m ** 2 * (n ** 3 - n))


def severities(opinions, weights):
    """opinions: DataFrame [expert, class, criterion, term]. Returns (fused s_r, per-expert table, W)."""
    w = dict(zip(CRITERIA, weights))
    per = (opinions.assign(v=lambda d: d["term"].map(centroid01) * d["criterion"].map(w))
           .groupby(["expert", "class"])["v"].sum().unstack()[CLASSES])
    fused = per.mean(0)                                   # arithmetic mean over experts
    return fused, per, kendall_w(per.to_numpy())


def class_losses(fused, cfg):
    return {r: cfg.lambda_min + fused[r] * (cfg.lambda_max - cfg.lambda_min) for r in CLASSES}


# ---------- case-level membership in the risk classes (3.5.5) ----------
def _pos(v, cuts):
    """Map a criterion value to a continuous class position 0..3 (R1..R4); the Table 3.2
    cut points are the boundaries between classes (positions 0.5, 1.5, 2.5)."""
    c1, c2, c3 = cuts
    return float(np.interp(v, [0, c1, c2, c3, 2 * c3], [0, 0.5, 1.5, 2.5, 3.0]))


def memberships(rec):
    p = np.mean([_pos(rec["risk_customers"], [500, 2000, 5000]),
                 {0: 0.0, 1: 2.0, 2: 3.0}[int(rec["risk_critical"])],
                 _pos(rec["risk_duration_h"], [1, 2, 4]),
                 _pos(rec["risk_reversal_min"], [5, 30, 120])])
    m = np.array([max(0.0, 1 - abs(p - c)) for c in range(4)])   # triangular memberships
    return m / m.sum()


def lambda_pn_case(rec, lam_class):
    m = memberships(rec)
    return float(m @ np.array([lam_class[r] for r in CLASSES]))


# ---------- estimator selection (3.7) ----------
def opinions_from_distance(dm, benefit):
    """PROXY for expert opinions, for pipeline testing only: normalised distance
    to the ideal value -> linguistic term. In the paper, experts give these terms."""
    terms = pd.DataFrame(index=dm.index, columns=dm.columns, dtype=object)
    for c in dm.columns:
        v = dm[c].to_numpy(float)
        ideal = v.max() if benefit[c] else v.min()
        rng = (v.max() - v.min()) or 1.0
        d = np.abs(v - ideal) / rng
        terms[c] = np.select([d < .25, d < .5, d < .75], ["VH", "H", "L"], "N")
    return terms


def fuzzy_rank(term_tables, weights=None):
    """term_tables: list of DataFrames (one per expert), alternatives x criteria of terms."""
    scores = []
    for tt in term_tables:
        num = tt.apply(lambda col: col.map(lambda t: _C[t]))
        w = np.ones(num.shape[1]) / num.shape[1] if weights is None else np.asarray(weights)
        scores.append(num.to_numpy() @ w)
    s = np.mean(scores, 0)                                # mean over experts
    return pd.Series(s, index=term_tables[0].index), rankdata(s)   # lower = better


def topsis_rank(dm, benefit, w=None):
    X = dm.to_numpy(float)
    w = np.ones(X.shape[1]) / X.shape[1] if w is None else np.asarray(w)
    N = X / np.sqrt((X ** 2).sum(0) + 1e-12) * w
    b = np.array([benefit[c] for c in dm.columns])
    best = np.where(b, N.max(0), N.min(0)); worst = np.where(b, N.min(0), N.max(0))
    dp = np.sqrt(((N - best) ** 2).sum(1)); dn = np.sqrt(((N - worst) ** 2).sum(1))
    return rankdata(-(dn / (dp + dn + 1e-12)))


def vikor_rank(dm, benefit, w=None, v=0.5):
    X = dm.to_numpy(float)
    w = np.ones(X.shape[1]) / X.shape[1] if w is None else np.asarray(w)
    b = np.array([benefit[c] for c in dm.columns])
    best = np.where(b, X.max(0), X.min(0)); worst = np.where(b, X.min(0), X.max(0))
    D = (best - X) / (best - worst + 1e-12) * w
    S, R = D.sum(1), D.max(1)
    Q = v * (S - S.min()) / (S.max() - S.min() + 1e-12) + (1 - v) * (R - R.min()) / (R.max() - R.min() + 1e-12)
    return rankdata(Q)


def compare_rankings(r1, r2):
    return float(spearmanr(r1, r2)[0])          # works with old and new SciPy
