"""IEEE 33-bus radial distribution network (Baran & Wu, 1989) with a
backward/forward-sweep AC power flow. No external power-system library needed;
results can be cross-checked against pandapower.networks.case33bw()."""
import numpy as np

V_BASE_KV = 12.66
S_BASE_KVA = 10_000.0
Z_BASE = V_BASE_KV ** 2 / (S_BASE_KVA / 1000.0)   # ohm

# (from, to, R ohm, X ohm, P_load kW at 'to', Q_load kvar at 'to')
BRANCHES = [
    (1, 2, 0.0922, 0.0470, 100, 60), (2, 3, 0.4930, 0.2511, 90, 40),
    (3, 4, 0.3660, 0.1864, 120, 80), (4, 5, 0.3811, 0.1941, 60, 30),
    (5, 6, 0.8190, 0.7070, 60, 20), (6, 7, 0.1872, 0.6188, 200, 100),
    (7, 8, 0.7114, 0.2351, 200, 100), (8, 9, 1.0300, 0.7400, 60, 20),
    (9, 10, 1.0440, 0.7400, 60, 20), (10, 11, 0.1966, 0.0650, 45, 30),
    (11, 12, 0.3744, 0.1238, 60, 35), (12, 13, 1.4680, 1.1550, 60, 35),
    (13, 14, 0.5416, 0.7129, 120, 80), (14, 15, 0.5910, 0.5260, 60, 10),
    (15, 16, 0.7463, 0.5450, 60, 20), (16, 17, 1.2890, 1.7210, 60, 20),
    (17, 18, 0.7320, 0.5740, 90, 40), (2, 19, 0.1640, 0.1565, 90, 40),
    (19, 20, 1.5042, 1.3554, 90, 40), (20, 21, 0.4095, 0.4784, 90, 40),
    (21, 22, 0.7089, 0.9373, 90, 40), (3, 23, 0.4512, 0.3083, 90, 50),
    (23, 24, 0.8980, 0.7091, 420, 200), (24, 25, 0.8960, 0.7011, 420, 200),
    (6, 26, 0.2030, 0.1034, 60, 25), (26, 27, 0.2842, 0.1447, 60, 25),
    (27, 28, 1.0590, 0.9337, 60, 20), (28, 29, 0.8042, 0.7006, 120, 70),
    (29, 30, 0.5075, 0.2585, 200, 600), (30, 31, 0.9744, 0.9630, 150, 70),
    (31, 32, 0.3105, 0.3619, 210, 100), (32, 33, 0.3410, 0.5302, 60, 40),
]
N_BUS = 33
LOAD_BUSES = list(range(2, 34))                  # bus 1 is the substation

# Appendix A: feeder classes (design assumption, fixed in all experiments)
CRITICAL = {7, 14, 24, 30}
COMMERCIAL = set(range(8, 14)) | {25, 26}
def bus_class(b):
    if b in CRITICAL:
        return "critical"
    if b in COMMERCIAL:
        return "commercial"
    return "residential"

P_BASE = {t: p for (_, t, _, _, p, _) in BRANCHES}   # kW
Q_BASE = {t: q for (_, t, _, _, _, q) in BRANCHES}   # kvar
SHEDDABLE = [b for b in LOAD_BUSES if b not in CRITICAL]

# neighbours of each bus (for "indirect" critical-load involvement)
NEIGHBOURS = {b: set() for b in range(1, N_BUS + 1)}
for f, t, *_ in BRANCHES:
    NEIGHBOURS[f].add(t)
    NEIGHBOURS[t].add(f)

_parent = {t: f for (f, t, *_) in BRANCHES}
_z = {t: complex(r, x) / Z_BASE for (f, t, r, x, _, _) in BRANCHES}
_children = {b: [] for b in range(1, N_BUS + 1)}
for f, t, *_ in BRANCHES:
    _children[f].append(t)
def _subtree(b):
    out, st = [], [b]
    while st:
        x = st.pop()
        out.append(x)
        st.extend(_children[x])
    return out

_order = []                                       # buses in breadth-first order
_stack = [1]
while _stack:
    b = _stack.pop(0)
    _order.append(b)
    _stack.extend(_children[b])


def power_flow(p_kw, q_kvar, iters=30, tol=1e-8):
    """p_kw, q_kvar: dicts bus -> load. Returns (voltage p.u. dict, branch current p.u. dict)."""
    s = {b: complex(p_kw.get(b, 0.0), q_kvar.get(b, 0.0)) / S_BASE_KVA for b in range(1, N_BUS + 1)}
    v = {b: 1.0 + 0j for b in range(1, N_BUS + 1)}
    for _ in range(iters):
        i_load = {b: np.conj(s[b] / v[b]) for b in v}
        i_br = {}
        for b in reversed(_order[1:]):                # backward sweep
            i_br[b] = i_load[b] + sum(i_br[c] for c in _children[b])
        v_old = dict(v)
        for b in _order[1:]:                          # forward sweep
            v[b] = v[_parent[b]] - _z[b] * i_br[b]
        if max(abs(v[b] - v_old[b]) for b in v) < tol:
            break
    return {b: abs(v[b]) for b in v}, {b: abs(i_br[b]) for b in i_br}


_, _I_BASE = power_flow(P_BASE, Q_BASE)


def line_ratings(margin):
    return {b: margin * _I_BASE[b] for b in _I_BASE}


def check_hour(demand_kw, shed, ratings, v_min, rating_scale=None):
    """demand_kw: dict bus->kW for one hour; shed: set of shed buses.
    Returns (min voltage, max loading ratio, n_voltage_violations, n_overloads)."""
    p, q = {}, {}
    for b in LOAD_BUSES:
        if b in shed:
            continue
        p[b] = demand_kw[b]
        q[b] = demand_kw[b] * Q_BASE[b] / P_BASE[b]
    v, i_br = power_flow(p, q)
    load = {}
    for b, i in i_br.items():
        r = ratings[b] * (rating_scale.get(b, 1.0) if rating_scale else 1.0)
        load[b] = i / r
    vmin = min(v.values())
    lmax = max(load.values())
    return vmin, lmax, int(vmin < v_min), int(lmax > 1.0)


SUBTREE = {b: _subtree(b) for b in range(2, N_BUS + 1)}   # buses fed through branch ending at b


def overloaded_branches(demand_kw, shed, ratings, rating_scale=None):
    """Return {branch_end_bus: loading ratio} for every overloaded branch in one hour."""
    p, q = {}, {}
    for b in LOAD_BUSES:
        if b in shed:
            continue
        p[b] = demand_kw[b]
        q[b] = demand_kw[b] * Q_BASE[b] / P_BASE[b]
    _, i_br = power_flow(p, q)
    out = {}
    for b, i in i_br.items():
        r = ratings[b] * (rating_scale.get(b, 1.0) if rating_scale else 1.0)
        if i / r > 1.0:
            out[b] = i / r
    return out
