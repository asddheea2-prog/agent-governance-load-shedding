"""Why are the agent's proposals labelled correct or incorrect?
    python diagnose.py            (reads every dataset in data/)"""
import glob, os, sys
import pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)))
files = [f for f in sorted(glob.glob("data/*.pkl")) if not os.path.basename(f).startswith("refs_")
         and "_partial" not in f]
if not files:
    sys.exit("no datasets in data/ yet")
for f in files:
    d = pd.read_pickle(f)
    ok = d["V"] == 0
    ratio = d["J"] / d["J_ref"]
    print(f"\n=== {os.path.basename(f)}  ({len(d)} proposals)")
    print(f"unreadable answers (bad JSON)     : {100 * (1 - d['parsed'].mean()):5.1f}%")
    if "list_len" in d and d["list_len"].notna().any():
        print(f"agent ranking length (feeders/hour): {d['list_len'].mean():5.1f}   [new code]")
        if "n_filled" in d and d["n_filled"].notna().any():
            print(f"feeders added by the tool (per plan): {d['n_filled'].mean():5.1f}   [v13e]")
        if "n_agent" in d and d["n_agent"].notna().any():
            tot = d["n_agent"] + d["n_filled"]
            print(f"feeders chosen by the agent (per plan): {d['n_agent'].mean():5.1f}"
                  f"  -> agent share of shed feeders: {100 * (d['n_agent'] / tot.where(tot > 0)).mean():5.1f}%")
            print(f"answers whose hour numbers were remapped: {100 * d['hour_remap'].mean():5.1f}%")
    else:
        print("agent ranking length              :   n/a   [older code or direct schedules]")
    print(f"proposals with any violation      : {100 * (~ok).mean():5.1f}%")
    for c, name in [("v_supply", "serves more than the supply"), ("v_critical", "sheds a critical feeder"),
                    ("v_umax", "exceeds the u_max hours"), ("v_voltage", "voltage below limit"),
                    ("v_overload", "line overload")]:
        if c in d:
            print(f"   - {name:30s}: {100 * (d[c] > 0).mean():5.1f}%")
    if ok.any():
        r = ratio[ok]
        print(f"valid proposals within  5% of optimum: {100 * (r <= 1.05).mean():5.1f}% of valid ones")
        print(f"valid proposals within 10% of optimum: {100 * (r <= 1.10).mean():5.1f}%")
        print(f"valid proposals within 20% of optimum: {100 * (r <= 1.20).mean():5.1f}%")
        print(f"median cost of valid proposals = {r.median():.2f} x optimum")
    print(f"labelled correct with 5% tolerance : {100 * (ok & (ratio <= 1.05)).mean():5.1f}%")
    print(f"labelled correct with 10% tolerance: {100 * (ok & (ratio <= 1.10)).mean():5.1f}%")

if "--raw" in sys.argv:
    newest = max(files, key=os.path.getmtime)
    d = pd.read_pickle(newest)
    if "raw" in d:
        print(f"\n--- one raw answer from {os.path.basename(newest)} ---")
        print(str(d["raw"].iloc[0])[:700])
