"""Three-way governance (Algorithm 1), baselines B1-B6 and decision costs."""
import numpy as np

ACT, ESC, REF = 0, 1, 2


def _workload_lambdas(w, cfg, use_workload=True):
    kappa = cfg.kappa if use_workload else 0.0
    l_bp = min(cfg.lambda_bp0 * (1 + kappa * w / cfg.w_cap), cfg.lambda_np - 0.01)
    return l_bp, l_bp + cfg.review_extra


def thresholds(l_pn, l_bp, l_bn, l_np, l_pp=0.0, l_nn=0.0):
    a = (l_pn - l_bn) / ((l_pn - l_bn) + (l_bp - l_pp))
    b = (l_bn - l_nn) / ((l_bn - l_nn) + (l_np - l_bp))
    g = (l_np - l_nn) / ((l_np - l_nn) + (l_pn - l_pp))
    return a, b, g


def govern(mu, nu, lam_pn, cfg, theta=None, tau=None, q=None,
           use_hesitancy=True, use_workload=True, crisp_p=None):
    """Algorithm 1. Proposals are processed in their given order, in hourly batches.
    crisp_p: if given, the q-ROFN is replaced by this point probability (ablation)."""
    theta = cfg.theta if theta is None else theta
    tau = cfg.tau if tau is None else tau
    q = cfg.q if q is None else q
    n = len(lam_pn)
    act = np.empty(n, int)
    pi = np.clip(1 - mu ** q - nu ** q, 0, 1) ** (1 / q)
    for start in range(0, n, cfg.proposals_per_hour):
        w = 0
        for i in range(start, min(start + cfg.proposals_per_hour, n)):
            if crisp_p is None:
                if use_hesitancy and pi[i] > tau:
                    act[i] = ESC; w += 1; continue
                p_hat = (1 - theta) * mu[i] + theta * (1 - nu[i])
            else:
                p_hat = crisp_p[i]
            l_bp, l_bn = _workload_lambdas(w, cfg, use_workload)
            a, b, g = thresholds(lam_pn[i], l_bp, l_bn, cfg.lambda_np)
            if a <= b:
                act[i] = ACT if p_hat >= g else REF
            elif p_hat >= a:
                act[i] = ACT
            elif p_hat <= b:
                act[i] = REF
            else:
                act[i] = ESC
            w += act[i] == ESC
    return act


def decision_costs(actions, y, lam_pn, cfg, fixed=None):
    """Loss of every decision. Escalation costs grow with the escalations already made
    in the same hour. fixed: dict of reference losses (TDC_ref) instead of elicited ones."""
    n = len(y)
    cost = np.empty(n)
    for start in range(0, n, cfg.proposals_per_hour):
        w = 0
        for i in range(start, min(start + cfg.proposals_per_hour, n)):
            if fixed:
                l_pn, l_bp, l_bn, l_np = fixed["PN"], fixed["BP"], fixed["BN"], fixed["NP"]
            else:
                l_pn = lam_pn[i]; l_np = cfg.lambda_np
                l_bp, l_bn = _workload_lambdas(w, cfg)
            a = actions[i]
            if a == ACT:
                cost[i] = 0.0 if y[i] == 1 else l_pn
            elif a == ESC:
                cost[i] = l_bp if y[i] == 1 else l_bn
                w += 1
            else:
                cost[i] = l_np if y[i] == 1 else 0.0
    return cost


# ---------------- baselines ----------------
def b1_always_act(n): return np.full(n, ACT)
def b2_always_escalate(n): return np.full(n, ESC)


def b3_fixed_threshold(p, t): return np.where(p >= t, ACT, ESC)


def tune_b3(p_tune, y_tune, lam_tune, cfg):
    best = min(np.linspace(0.05, 0.95, 19),
               key=lambda t: decision_costs(b3_fixed_threshold(p_tune, t), y_tune, lam_tune, cfg).mean())
    return float(best)


def b4_self_escalation(needs_human): return np.where(np.asarray(needs_human) == 1, ESC, ACT)


def b5_crisp_3wd(p, lam_fixed, cfg):
    a, b, g = thresholds(lam_fixed, cfg.lambda_bp0, cfg.lambda_bp0 + cfg.review_extra, cfg.lambda_np)
    if a <= b:
        return np.where(p >= g, ACT, REF)
    return np.where(p >= a, ACT, np.where(p <= b, REF, ESC))


def b6_conformal(p_cal, y_cal, p_test, alpha):
    nonconf = np.where(y_cal == 1, 1 - p_cal, p_cal)
    n = len(nonconf)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    try:
        qhat = np.quantile(nonconf, level, method="higher")
    except TypeError:                                   # NumPy < 1.22
        qhat = np.quantile(nonconf, level, interpolation="higher")
    in1 = (1 - p_test) <= qhat
    in0 = p_test <= qhat
    return np.where(in1 & ~in0, ACT, np.where(in0 & ~in1, REF, ESC))


def tune_theta_tau(mu, nu, y, lam, cfg):
    best, best_cost = (cfg.theta, cfg.tau), np.inf
    for th in (0.0, 0.25, 0.5, 0.75, 1.0):
        for ta in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01):
            c = decision_costs(govern(mu, nu, lam, cfg, th, ta), y, lam, cfg).mean()
            if c < best_cost:
                best, best_cost = (th, ta), c
    return best
