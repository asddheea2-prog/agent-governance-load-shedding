"""The AI agent (Section 3.3.4).

LLMAgent  : calls any OpenAI-compatible chat endpoint (OpenAI, vLLM, Ollama, LM Studio ...).
MockAgent : a noisy heuristic used ONLY to test the pipeline. Never report its results in the paper.
"""
import json
import re
import time
import numpy as np
import requests
from .network import LOAD_BUSES, SHEDDABLE, CRITICAL, bus_class

INSTRUCTION = (
    "You are a load-shedding planning agent for a distribution network.\n"
    "For each of the next H hours (numbered 0 to H-1), rank ALL the feeders you are willing "
    "to shed (at least 15 feeders per hour), from the first to be switched off to the last. "
    "A switching tool sheds them in your order and stops as soon as the load shed reaches "
    "min_shed_kw for that hour, so a long ranking does no harm, while a short one can leave "
    "too much load connected.\n"
    "Your choices must (1) never include a critical feeder, (2) keep each feeder's total shedding "
    "(shed_hours_24h plus new hours) within u_max hours, (3) prefer residential before commercial "
    "feeders, and (4) spread outages fairly between feeders.\n"
    "Also say whether a human engineer should review this case.\n"
    "Return JSON only, with this structure:\n"
    '{"shed_order": [{"hour": 0, "feeders": ["B12", "B25", "B05"]}, ...], '
    '"confidence": <number 0-1>, "needs_human": <true|false>, '
    '"justification": "<short text>"}'
)


def scenario_to_json(sc, cfg):
    feeders = [{"id": f"B{b:02d}", "class": bus_class(b),
                "demand_kw": [round(float(x), 1) for x in sc["demand"][b]],
                "shed_hours_24h": sc["history"].get(b, 0)} for b in LOAD_BUSES]
    return json.dumps({"horizon_h": cfg.horizon, "hour": sc["hour"],
                       "temperature_c": round(sc["temperature"], 1), "u_max": cfg.u_max,
                       "supply_kw": [round(float(x), 1) for x in sc["supply"]],
                       # provided by the planning tool, as an operator's software would
                       "min_shed_kw": [round(float(sum(sc["demand"][b][t] for b in LOAD_BUSES)
                                                   - sc["supply"][t]), 1) for t in range(cfg.horizon)],
                       "feeders": feeders})


def execute_order(order, sc, t, cfg=None, used=None):
    """The switching tool (Section 3.3.4).
    1) sheds feeders in the agent's order until min_shed_kw is reached;
    2) if the agent's ranking runs out first, it completes the hour with a fixed, transparent
       default rule (residential first, then the feeder with the fewest shed hours so far,
       then the largest demand), using only non-critical feeders still under u_max.
    The tool never removes anything the agent chose, so the agent's own errors are kept.
    Returns (shed_set, n_filled)."""
    need = sum(sc["demand"][b][t] for b in LOAD_BUSES) - sc["supply"][t]
    used = used if used is not None else {}
    shed, got = set(), 0.0
    for b in order:
        if got >= need:
            break
        if b in sc["demand"] and b not in shed:
            shed.add(b)
            got += sc["demand"][b][t]
    n_filled = 0
    if got < need:
        u_max = cfg.u_max if cfg is not None else 8
        pool = [b for b in SHEDDABLE if b not in shed
                and sc["history"].get(b, 0) + used.get(b, 0) + 1 <= u_max]
        pool.sort(key=lambda b: (bus_class(b) != "residential",
                                 sc["history"].get(b, 0) + used.get(b, 0), -sc["demand"][b][t]))
        for b in pool:
            if got >= need:
                break
            shed.add(b); got += sc["demand"][b][t]; n_filled += 1
    return shed, n_filled


def parse_response(text, sc, cfg):
    """Return a proposal dict; an unreadable answer becomes an empty schedule (it will be labelled wrong)."""
    horizon = cfg.horizon
    try:
        m = re.search(r"\{.*\}", text, re.S)
        obj = json.loads(m.group(0))
        sched = [set() for _ in range(horizon)]
        lens = []
        filled, agent_kept, remap = 0, 0, 0
        if "shed_order" in obj:                       # agent ranks, tool executes
            items = [it for it in obj.get("shed_order", []) if isinstance(it, dict)]
            hrs = []
            for it in items:
                try:
                    hrs.append(int(it.get("hour", -1)))
                except Exception:
                    hrs.append(-1)
            # if the agent numbered hours differently (1..H, or clock hours), map them by position
            if items and not all(0 <= h < horizon for h in hrs):
                hrs, remap = list(range(len(items))), 1
            orders = {}
            for it, t in zip(items, hrs):
                if 0 <= t < horizon and t not in orders:
                    ids = []
                    for x in it.get("feeders", []):
                        try:
                            b = int(str(x).strip().upper().lstrip("B"))
                        except Exception:
                            continue
                        if b in sc["demand"] and b not in ids:
                            ids.append(b)
                    orders[t] = ids
                    lens.append(len(ids))
            used = {}
            for t in range(horizon):                  # hours the agent skipped get an empty ranking
                sched[t], nf = execute_order(orders.get(t, []), sc, t, cfg, used)
                filled += nf
                agent_kept += len(sched[t]) - nf
                for b in sched[t]:
                    used[b] = used.get(b, 0) + 1
        else:                                         # direct schedule (older format)
            for item in obj.get("schedule", []):
                t = int(item.get("hour", -1))
                if 0 <= t < horizon:
                    sched[t] = {int(str(x).strip().strip("B")) for x in item.get("shed", [])}
        return {"schedule": sched, "confidence": float(obj.get("confidence", 0.5)),
                "needs_human": bool(obj.get("needs_human", False)),
                "just_len": len(str(obj.get("justification", "")).split()), "parsed": 1,
                "list_len": float(np.mean(lens)) if lens else float("nan"),
                "n_filled": float(filled), "n_agent": float(agent_kept),
                "hour_remap": remap, "raw": text[:1500]}
    except Exception:
        return {"schedule": [set() for _ in range(horizon)], "confidence": 0.0,
                "needs_human": True, "just_len": 0, "parsed": 0, "list_len": 0.0,
                "n_filled": float("nan"), "n_agent": float("nan"), "hour_remap": 0,
                "raw": str(text)[:1500]}


class LLMAgent:
    def __init__(self, base_url, model, api_key="none", temperature=0.7, timeout=120):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.key, self.temp, self.timeout = model, api_key, temperature, timeout

    def check(self):
        """Stop at once if the model server is not answering (e.g. Ollama not started)."""
        try:
            r = requests.post(self.url, timeout=self.timeout,
                              headers={"Authorization": f"Bearer {self.key}"},
                              json={"model": self.model, "temperature": 0,
                                    "messages": [{"role": "user", "content": "Reply with OK"}]})
            r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            raise SystemExit(f"STOP: the model server at {self.url} is not answering ({e}).\n"
                             "In Colab run cells 4 and 5 again (start Ollama, pull the model), then retry.")

    def propose(self, sc, cfg, k, rng=None):
        msgs = [{"role": "system", "content": INSTRUCTION},
                {"role": "user", "content": scenario_to_json(sc, cfg)}]
        out = []
        for _ in range(k):
            text = ""
            for attempt in range(3):                  # retry: the server may be busy or restarting
                try:
                    r = requests.post(self.url, timeout=self.timeout,
                                      headers={"Authorization": f"Bearer {self.key}"},
                                      json={"model": self.model, "messages": msgs,
                                            "temperature": self.temp,
                                            "response_format": {"type": "json_object"}})
                    if r.status_code != 200:
                        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                    text = r.json()["choices"][0]["message"]["content"]
                    break
                except Exception as e:
                    text = f"error {e}"
                    time.sleep(5)
            out.append(parse_response(text, sc, cfg))
        return out


class MockAgent:
    """Greedy planner with errors whose probability grows with difficulty. FOR TESTING ONLY."""

    def propose(self, sc, cfg, k, rng):
        p_err = 0.05 + 0.6 * (sc["deficit"] - 0.10) + (0.25 if sc["ood"] != "none" else 0.0)
        p_err = float(np.clip(p_err, 0.02, 0.9))
        return [self._one(sc, cfg, rng, p_err) for _ in range(k)]

    def _one(self, sc, cfg, rng, p_err):
        T = cfg.horizon
        # start from a near-optimal plan (the reference) ...
        sched = [set(h) for h in sc["_ref_schedule"]]
        # ... with mild sub-optimality now and then: swap one shed feeder for another
        if rng.random() < 0.35:
            t = int(rng.integers(0, T))
            if sched[t]:
                out = int(rng.choice(sorted(sched[t])))
                pool = [b for b in SHEDDABLE if b not in sched[t]]
                sched[t].discard(out)
                sched[t].add(int(rng.choice(pool)))
        err = rng.random() < p_err
        if err:
            kind = rng.integers(0, 4)
            t = int(rng.integers(0, T))
            if kind == 0 and sched[t]:                       # under-shedding
                sched[t].discard(next(iter(sched[t])))
            elif kind == 1:                                  # sheds a critical feeder
                sched[t].add(int(rng.choice(sorted(CRITICAL))))
            elif kind == 2:                                  # unfair: same feeder every hour
                b = int(rng.choice(SHEDDABLE))
                for tt in range(T):
                    sched[tt].add(b)
            else:                                            # over-shedding
                sched[t] |= set(rng.choice(SHEDDABLE, 3, replace=False).tolist())
        conf = float(np.clip(0.92 - 0.6 * p_err + rng.normal(0, 0.08), 0, 1))
        return {"schedule": sched, "confidence": conf, "needs_human": conf < 0.6,
                "just_len": int(rng.integers(15, 60)), "parsed": 1}
