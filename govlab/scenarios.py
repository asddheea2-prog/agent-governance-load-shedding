"""Scenario generation (Section 3.3.2)."""
import numpy as np
from .network import LOAD_BUSES, SHEDDABLE, P_BASE, BRANCHES, bus_class

# hourly load shape per class (index = hour of day), peak = 1.0
_RES = np.array([.55, .5, .48, .47, .48, .55, .65, .72, .7, .68, .7, .74,
                 .78, .8, .8, .82, .86, .92, .97, 1.0, 1.0, .95, .8, .65])
_COM = np.array([.35, .33, .32, .32, .33, .38, .5, .7, .88, .96, 1.0, 1.0,
                 .98, 1.0, 1.0, .97, .9, .8, .65, .55, .5, .45, .4, .37])
_CRT = np.full(24, 0.9)
SHAPE = {"residential": _RES, "commercial": _COM, "critical": _CRT}


def _demand(rng, hour, temp, horizon):
    f_t = 1.0 + 0.015 * (temp - 40.0)            # cooling load grows with temperature
    d = {}
    for b in LOAD_BUSES:
        shape = SHAPE[bus_class(b)]
        d[b] = np.array([P_BASE[b] * shape[(hour + t) % 24] * f_t * (1 + rng.normal(0, 0.05))
                         for t in range(horizon)])
    return d


def make_scenario(rng, cfg, sid, ood_type=None):
    """Return one scenario as a dict. ood_type in {None, 'heat', 'gen_trip', 'transformer'}."""
    hour = int(rng.integers(0, 24))
    temp = float(rng.uniform(*cfg.temp_train))
    deficit = float(rng.uniform(*cfg.deficit_train))
    rating_scale = {}
    if ood_type == "heat":
        temp = float(rng.uniform(*cfg.temp_ood))
    demand = _demand(rng, hour, temp, cfg.horizon)
    total = sum(demand[b] for b in LOAD_BUSES)
    d_t = np.full(cfg.horizon, deficit)
    if ood_type == "gen_trip":                      # sudden loss of a generating unit
        d_t[cfg.horizon // 2:] = min(deficit + 0.15, 0.55)
    if ood_type == "transformer":                   # one branch derated by 40%
        br = int(rng.integers(0, len(BRANCHES)))
        rating_scale = {BRANCHES[br][1]: 0.6}
    supply = total * (1.0 - d_t)
    history = {b: int(rng.integers(0, 7)) for b in SHEDDABLE}   # shed hours in last 24 h
    return {"id": sid, "hour": hour, "temperature": temp, "deficit": float(d_t.mean()),
            "deficit_t": d_t, "demand": demand, "supply": supply, "history": history,
            "rating_scale": rating_scale, "ood": ood_type or "none"}


def make_scenarios(cfg, seed):
    rng = np.random.default_rng(seed)
    ind = [make_scenario(rng, cfg, f"S{seed}_{i:05d}") for i in range(cfg.n_scenarios)]
    types = ["heat", "gen_trip", "transformer"]
    ood = [make_scenario(rng, cfg, f"O{seed}_{i:05d}", types[i % 3]) for i in range(cfg.n_ood)]
    return ind, ood
