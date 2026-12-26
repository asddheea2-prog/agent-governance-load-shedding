"""Build a seed's dataset from the answers saved before a run was stopped, without calling any model.

Scenarios the agent did not answer are left out (and listed). Usage:
python finalize_partial.py --tag llm14b --seed 2 --n-scen 500 --n-ood 100 --k 3
"""
import argparse, os, pickle
from dataclasses import replace
import numpy as np, pandas as pd
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_experiments as R

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--n-scen", type=int, default=500)
ap.add_argument("--n-ood", type=int, default=100)
ap.add_argument("--k", type=int, default=3)
a = ap.parse_args()

cfg = replace(R.Config(), n_scenarios=a.n_scen, n_ood=a.n_ood, k_samples=a.k)
cache = f"data/{a.tag}_seed{a.seed}_{cfg.n_scenarios}_{cfg.n_ood}.pkl"
part = cache.replace(".pkl", "_proposals_partial.pkl")
props = pickle.load(open(part, "rb"))
ind, ood = R.make_scenarios(cfg, a.seed)
scen = ind + ood
refs = R.load_or_solve_refs(cfg, a.seed, scen, os.cpu_count(), need_schedules=False)
ratings = R.line_ratings(cfg.line_margin)
missing = [s["id"] for s in scen if s["id"] not in props]
recs = [R.build_record(s, props[s["id"]], refs[s["id"]][0], cfg, ratings)
        for s in scen if s["id"] in props and np.isfinite(refs[s["id"]][0])]
df = pd.DataFrame(recs)
df.to_pickle(cache)
print(f"{len(df)} records written to {cache}; {len(missing)} scenarios not answered:")
print(" ", missing)
print("  of which OOD:", sum(1 for s in scen if s["id"] in missing and s.get("ood", "none") != "none"))
