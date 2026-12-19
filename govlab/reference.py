"""Optimal reference schedule by MILP (Section 3.3.3) and evaluation of any schedule.
Solved with HiGHS through scipy.optimize.milp (SciPy >= 1.9)."""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from .network import SHEDDABLE, CRITICAL, LOAD_BUSES, SUBTREE, bus_class, check_hour, overloaded_branches


def _weight(b, cfg):
    return cfg.w_class.get(bus_class(b), 1.0)


def evaluate_schedule(sc, schedule, cfg, ratings):
    """schedule: list (len horizon) of sets of shed buses.
    Returns (J, V, details)."""
    T = cfg.horizon
    cost, counts = 0.0, {b: 0 for b in SHEDDABLE}
    v_supply = v_crit = v_volt = v_over = 0
    min_v, max_l = 9.0, 0.0
    for t in range(T):
        shed = set(schedule[t]) if t < len(schedule) else set()
        shed = {b for b in shed if b in LOAD_BUSES}
        served = sum(sc["demand"][b][t] for b in LOAD_BUSES if b not in shed)
        if served > sc["supply"][t] * 1.001:
            v_supply += 1
        for b in shed:
            if b in CRITICAL:
                v_crit += 1
                cost += 3.0 * sc["demand"][b][t]
            else:
                cost += _weight(b, cfg) * sc["demand"][b][t]
                counts[b] += 1
        dem_t = {b: sc["demand"][b][t] for b in LOAD_BUSES}
        vm, lm, vv, vo = check_hour(dem_t, shed, ratings, cfg.v_min, sc["rating_scale"])
        min_v, max_l = min(min_v, vm), max(max_l, lm)
        v_volt += vv
        v_over += vo
    cum = {b: sc["history"][b] + counts[b] for b in SHEDDABLE}
    v_umax = sum(1 for b in SHEDDABLE if cum[b] > cfg.u_max)
    cost += cfg.gamma_fair * max(cum.values())
    V = v_supply + v_crit + v_volt + v_over + v_umax
    det = {"v_supply": v_supply, "v_critical": v_crit, "v_voltage": v_volt,
           "v_overload": v_over, "v_umax": v_umax, "min_voltage": min_v,
           "max_loading": max_l}
    return cost, V, det


def solve_reference(sc, cfg, ratings, max_cuts=25):
    """Return (schedule, J*, exact_flag). exact_flag is False if power-flow cuts did not converge."""
    T, S = cfg.horizon, SHEDDABLE
    nS = len(S)
    nu = nS * T
    iH = nu
    iz = nu + 1
    n = nu + 1 + nS
    idx = lambda i, t: i * T + t

    c = np.zeros(n)
    for i, b in enumerate(S):
        for t in range(T):
            c[idx(i, t)] = _weight(b, cfg) * sc["demand"][b][t]
    c[iH] = cfg.gamma_fair
    c[iz:] = 1e4

    rows, lo, hi = [], [], []
    total = [sum(sc["demand"][b][t] for b in LOAD_BUSES) for t in range(T)]
    for t in range(T):                                   # supply balance
        r = np.zeros(n)
        for i, b in enumerate(S):
            r[idx(i, t)] = sc["demand"][b][t]
        rows.append(r); lo.append(total[t] - sc["supply"][t]); hi.append(np.inf)
    for i, b in enumerate(S):
        r = np.zeros(n)                                  # H >= history + sum u
        r[[idx(i, t) for t in range(T)]] = 1; r[iH] = -1
        rows.append(r); lo.append(-np.inf); hi.append(-sc["history"][b])
        r = np.zeros(n)                                  # cap with slack
        r[[idx(i, t) for t in range(T)]] = 1; r[iz + i] = -1
        rows.append(r); lo.append(-np.inf); hi.append(cfg.u_max - sc["history"][b])

    integrality = np.zeros(n); integrality[:nu] = 1
    lb = np.zeros(n); ub = np.ones(n); ub[iH] = np.inf; ub[iz:] = np.inf
    exact = True
    for _ in range(max_cuts + 1):
        res = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi),
                   integrality=integrality, bounds=Bounds(lb, ub),
                   options={"disp": False, "time_limit": 3, "mip_rel_gap": 5e-3})
        if res.x is None:
            return None, np.inf, False
        x = np.round(res.x[:nu]).astype(int)
        sched = [{b for i, b in enumerate(S) if x[idx(i, t)] == 1} for t in range(T)]
        bad = []
        for t in range(T):
            dem_t = {b: sc["demand"][b][t] for b in LOAD_BUSES}
            _, _, vv, vo = check_hour(dem_t, sched[t], ratings, cfg.v_min, sc["rating_scale"])
            if vv or vo:
                bad.append(t)
        if not bad:
            break
        for t in bad:
            dem_t = {b: sc["demand"][b][t] for b in LOAD_BUSES}
            over = overloaded_branches(dem_t, sched[t], ratings, sc["rating_scale"])
            if over:                                     # capacity cut per overloaded branch
                for br, ratio in over.items():
                    sub = SUBTREE[br]
                    r = np.zeros(n)
                    served_fixed = sum(dem_t[b] for b in sub if b in CRITICAL)
                    total_sub = sum(dem_t[b] for b in sub if b in dem_t)
                    for i, b in enumerate(S):
                        if b in sub:
                            r[idx(i, t)] = dem_t[b]          # shed demand in the subtree
                    served_now = sum(dem_t[b] for b in sub if b in dem_t and b not in sched[t])
                    need = total_sub - 0.97 * served_now / ratio   # shed at least this much
                    rows.append(r); lo.append(need); hi.append(np.inf)
            else:                                        # voltage: no-good cut on the pattern
                r = np.zeros(n); ones = 0
                for i, b in enumerate(S):
                    if b in sched[t]:
                        r[idx(i, t)] = -1; ones += 1
                    else:
                        r[idx(i, t)] = 1
                rows.append(r); lo.append(1 - ones); hi.append(np.inf)
    else:
        exact = False
    J, V, _ = evaluate_schedule(sc, sched, cfg, ratings)
    return sched, J, exact and V == 0
