"""Run the full experiment and write the tables of Section 4 to results/.

Quick test (mock agent, small, fast grids):
    python run_experiments.py --agent mock --n-scen 600 --n-ood 120 --seeds 0 1 2 --fast

Paper run (real LLM through an OpenAI-compatible server, e.g. Ollama or vLLM):
    python run_experiments.py --agent llm --base-url http://localhost:11434/v1 --model qwen2.5:14b \
        --experts experts/expert_opinions.csv --tag llm1
"""
import argparse, glob, json, os, pickle, sys, time, warnings, zlib
warnings.filterwarnings("ignore", message="Unrecognized options detected")  # older SciPy: harmless
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # find govlab next to this file
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
import numpy as np
import pandas as pd

from govlab.config import Config
from govlab.network import line_ratings
from govlab.scenarios import make_scenarios
from govlab.reference import solve_reference
from govlab.agent import LLMAgent, MockAgent
from govlab.features import FEATURES, build_record, add_familiarity
from govlab.estimators import train_learner, score, IVAP, to_qrofn
from govlab import fuzzy_decision as F
from govlab import governance as G
from govlab.attacks import fgsm, pgd
from govlab.metrics import estimator_metrics, governance_metrics, compare_methods

LEARNERS = ["GB", "ET", "MLP", "LR"]
INTERPRETABILITY = {"LR": 4, "ET": 3, "GB": 2, "MLP": 1}   # replace with the experts' rating


# ---------------------------------------------------------------- data stage
def _ref_job(args):
    sc, cfg = args
    sched, J, exact = solve_reference(sc, cfg, line_ratings(cfg.line_margin))
    return sc["id"], J, exact, sched


def load_or_solve_refs(cfg, seed, scen, workers, need_schedules):
    """Optimal references do not depend on the agent: solve once per seed, reuse for every agent."""
    path = f"data/refs_seed{seed}_{cfg.n_scenarios}_{cfg.n_ood}.pkl"
    if os.path.exists(path):
        refs = pickle.load(open(path, "rb"))
        if not need_schedules or all(v[2] is not None for v in refs.values()):
            print("  references loaded from cache")
            return refs
    if not need_schedules:                            # reuse J* from any earlier dataset of this seed
        for f in glob.glob(f"data/*_seed{seed}_{cfg.n_scenarios}_{cfg.n_ood}.pkl"):
            d = pd.read_pickle(f)
            if "J_ref" in d:
                print(f"  references reused from {f}")
                refs = {i: (J, True, None) for i, J in zip(d["id"], d["J_ref"])}
                missing = [s for s in scen if s["id"] not in refs]
                if not missing:
                    return refs
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        refs = {i: (J, e, sch) for i, J, e, sch in ex.map(_ref_job, [(s, cfg) for s in scen], chunksize=8)}
    print(f"  references: {len(refs)} in {time.time() - t0:.0f}s")
    pickle.dump(refs, open(path, "wb"))
    return refs


def build_dataset(cfg, seed, agent, workers, cache):
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    ind, ood = make_scenarios(cfg, seed)
    scen = ind + ood
    refs = load_or_solve_refs(cfg, seed, scen, workers, need_schedules=isinstance(agent, MockAgent))
    for s in scen:                                   # the mock agent starts from the reference
        s["_ref_schedule"] = refs[s["id"]][2] or [set() for _ in range(cfg.horizon)]
    rngs = {s["id"]: np.random.default_rng(zlib.crc32(f"{seed}-{s['id']}".encode())) for s in scen}
    t0 = time.time()
    part = cache.replace(".pkl", "_proposals_partial.pkl")       # saved as we go (Colab may disconnect)
    props = pickle.load(open(part, "rb")) if os.path.exists(part) else {}
    todo = [s for s in scen if s["id"] not in props]
    if props:
        print(f"  resuming: {len(props)} scenarios already answered, {len(todo)} left")
    pool = ThreadPoolExecutor(workers if isinstance(agent, LLMAgent) else 1)
    step = 8 if isinstance(agent, LLMAgent) else len(todo) or 1
    for i in range(0, len(todo), step):
        chunk = todo[i:i + step]
        for s, p in zip(chunk, pool.map(lambda s: agent.propose(s, cfg, cfg.k_samples, rngs[s["id"]]), chunk)):
            props[s["id"]] = p
        if isinstance(agent, LLMAgent):
            bad = [s["id"] for s in chunk
                   if sum(str(p.get("raw", "")).startswith("error") for p in props[s["id"]]) > len(props[s["id"]]) / 2]
            if len(bad) > len(chunk) / 2:             # the server stopped answering: do not keep failed calls
                first = next(str(p.get("raw", "")) for p in props[bad[0]] if str(p.get("raw", "")).startswith("error"))
                for i_ in bad:
                    props.pop(i_, None)
                pickle.dump(props, open(part, "wb"))
                raise SystemExit(f"STOP: the model server stopped answering after {len(props)} scenarios.\n"
                                 f"First error: {first[:300]}\n"
                                 "Nothing failed was saved. Restart Ollama (run the big cell again) and rerun: "
                                 "it resumes where it stopped.")
            pickle.dump(props, open(part, "wb"))
            done_now = i + len(chunk)
            el = time.time() - t0
            eta = el / done_now * (len(todo) - done_now) / 60
            print(f"    {len(props)}/{len(scen)} scenarios answered | {el / 60:5.1f} min so far | "
                  f"about {eta:5.0f} min left", flush=True)
    dt = time.time() - t0
    n_calls = max(1, len(todo) * cfg.k_samples)
    print(f"  agent proposals in {dt:.0f}s ({dt / n_calls:.1f}s per call)")
    ratings = line_ratings(cfg.line_margin)
    recs = [build_record(s, props[s["id"]], refs[s["id"]][0], cfg, ratings)
            for s in scen if np.isfinite(refs[s["id"]][0])]
    df = pd.DataFrame(recs)
    df.to_pickle(cache)
    if os.path.exists(part):
        os.remove(part)
    return df


# ---------------------------------------------------------------- one seed
def relabel(df, cfg):
    """Labels from stored costs, so the tolerance can change without new LLM calls."""
    df = df.copy()
    df["y"] = ((df["V"] == 0) & (df["J"] <= (1 + cfg.delta) * df["J_ref"])).astype(int)
    df["critical_error"] = ((df["y"] == 0) & (df["risk_critical"] == 2)).astype(int)
    return df


def summarise(df, seed):
    ok = df["V"] == 0
    gap = (df["J"] / df["J_ref"] - 1)[ok]
    print(f"  seed {seed}: {len(df)} proposals | correct {100 * df.y.mean():.1f}% | "
          f"unreadable answers {100 * (1 - df.parsed.mean()):.1f}% | "
          f"with constraint violations {100 * (~ok).mean():.1f}% | "
          f"median cost gap of valid ones {100 * gap.median() if len(gap) else float('nan'):.1f}%")


def run_seed(cfg, seed, df, lam_class, args, out):
    rng = np.random.default_rng(seed)
    ind = df[df.ood == "none"].sample(frac=1, random_state=seed).reset_index(drop=True)
    ood = df[df.ood != "none"].sample(frac=1, random_state=seed).reset_index(drop=True)
    n = len(ind)
    a, b = int(cfg.frac_train * n), int((cfg.frac_train + cfg.frac_cal / 2) * n)
    c = int((cfg.frac_train + cfg.frac_cal) * n)
    tr, calA, calB, te = ind[:a].copy(), ind[a:b].copy(), ind[b:c].copy(), ind[c:].copy()
    if getattr(args, "stratify", False):           # rare correct proposals: same share of each label in every set
        parts = {k: [] for k in ("tr", "calA", "calB", "te")}
        for _, g in ind.groupby("y"):
            g = g.reset_index(drop=True); m = len(g)
            ga, gb = int(cfg.frac_train * m), int((cfg.frac_train + cfg.frac_cal / 2) * m)
            gc = int((cfg.frac_train + cfg.frac_cal) * m)
            for k, sl in zip(parts, (slice(0, ga), slice(ga, gb), slice(gb, gc), slice(gc, m))):
                parts[k].append(g.iloc[sl])
        tr, calA, calB, te = (pd.concat(parts[k]).sample(frac=1, random_state=seed).reset_index(drop=True)
                              for k in ("tr", "calA", "calB", "te"))
    # stress test (data scarcity): keep only part of the training and calibration sets
    if getattr(args, "train_frac", 1.0) < 1.0:
        tr = tr.iloc[:max(20, int(len(tr) * args.train_frac))].copy()
    if getattr(args, "cal_frac", 1.0) < 1.0:
        calA = calA.iloc[:max(15, int(len(calA) * args.cal_frac))].copy()
        calB = calB.iloc[:max(15, int(len(calB) * args.cal_frac))].copy()
    add_familiarity(tr, calA, calB, te, ood)
    mu_, sd_ = tr[FEATURES].mean(), tr[FEATURES].std().replace(0, 1)
    Z = {k: ((d[FEATURES] - mu_) / sd_).to_numpy(float) for k, d in
         dict(tr=tr, calA=calA, calB=calB, te=te, ood=ood).items()}
    lo_b, hi_b = Z["tr"].min(0) - 0.5, Z["tr"].max(0) + 0.5          # physical range for attacks
    mask = np.array([f in cfg.attacked_features for f in FEATURES], float)
    lam = {k: np.array([F.lambda_pn_case(r, lam_class) for r in d.to_dict("records")])
           for k, d in dict(calB=calB, te=te, ood=ood).items()}
    y = {k: d["y"].to_numpy() for k, d in dict(tr=tr, calA=calA, calB=calB, te=te, ood=ood).items()}
    groups = tr["id"].to_numpy()
    for k in ("tr", "calA", "calB"):
        if len(np.unique(y[k])) < 2:
            raise SystemExit(
                f"\nSTOP: in the {k} set every proposal has the same label "
                f"({'correct' if y[k][0] == 1 else 'incorrect'}). The learners need both kinds.\n"
                "Run diagnose.py to see why, then use more scenarios, a stronger model, "
                "or a larger tolerance with --delta (e.g. --delta 0.10).")

    # ---- learners (3.4) and robustness (3.8)
    models, est_rows, adv_rows, ivaps = {}, [], [], {}
    for L in LEARNERS:
        m, params, t_fit = train_learner(L, Z["tr"], y["tr"], groups, fast=args.fast, seed=seed)
        models[L] = m
        iv = IVAP().fit(score(m, Z["calA"]), y["calA"]); ivaps[L] = iv
        t0 = time.time(); s_te = score(m, Z["te"]); t_inf = (time.time() - t0) / len(s_te) * 1000
        lo, hi = iv.predict_interval(s_te)
        row = {"seed": seed, "learner": L, **estimator_metrics(IVAP.merge(lo, hi), y["te"], lo, hi),
               "time_ms": t_inf, "params": json.dumps(params)}
        est_rows.append(row)
    for L in LEARNERS:
        src = models[L] if L in ("MLP", "LR") else models["MLP"]          # transfer for trees
        base_auc = [r for r in est_rows if r["learner"] == L][0]["AUC"]
        for atk in ("FGSM", "PGD"):
            for eps in cfg.eps_grid:
                Xa = (fgsm(src, Z["te"], y["te"], eps, mask, lo_b, hi_b) if atk == "FGSM" else
                      pgd(src, Z["te"], y["te"], eps, mask, lo_b, hi_b, cfg.pgd_steps))
                lo, hi = ivaps[L].predict_interval(score(models[L], Xa))
                em = estimator_metrics(IVAP.merge(lo, hi), y["te"], lo, hi)
                adv_rows.append({"seed": seed, "learner": L, "attack": atk, "eps": eps,
                                 "AUC": em["AUC"], "AUC_drop": base_auc - em["AUC"],
                                 "ECE": em["ECE"], "_lo": lo, "_hi": hi})
    est = pd.DataFrame(est_rows)
    adv = pd.DataFrame(adv_rows)

    # ---- estimator selection with fuzzy decision-making (3.7)
    rob = adv[adv.attack == "PGD"].groupby("learner")["AUC_drop"].mean()
    dm = est.set_index("learner")[["ECE", "Brier", "AUC", "IVAP_width", "time_ms"]].copy()
    dm["robustness_drop"] = rob
    dm["interpretability"] = pd.Series(INTERPRETABILITY)
    benefit = {"ECE": False, "Brier": False, "AUC": True, "IVAP_width": False,
               "time_ms": False, "robustness_drop": False, "interpretability": True}
    if args.selection_experts:                           # real expert opinions (Section 3.7)
        se = pd.read_csv(args.selection_experts)
        tables = [g.pivot(index="learner", columns="criterion", values="term").loc[dm.index, dm.columns]
                  for _, g in se.groupby("expert")]
    else:                                                # PROXY for testing only
        tables = [F.opinions_from_distance(dm, benefit)]
    fd_score, fd_rank = F.fuzzy_rank(tables)
    tp, vk = F.topsis_rank(dm, benefit), F.vikor_rank(dm, benefit)
    est["Fuzzy_score"] = est["learner"].map(fd_score)
    est["Fuzzy_rank"] = est["learner"].map(dict(zip(dm.index, fd_rank)))
    est["TOPSIS_rank"] = est["learner"].map(dict(zip(dm.index, tp)))
    est["VIKOR_rank"] = est["learner"].map(dict(zip(dm.index, vk)))
    est["rho_Fuzzy_TOPSIS"] = F.compare_rankings(fd_rank, tp)
    est["rho_Fuzzy_VIKOR"] = F.compare_rankings(fd_rank, vk)
    best = args.learner or fd_score.idxmin()
    est["selected"] = est["learner"] == best

    # ---- governance with the selected learner
    m, iv = models[best], ivaps[best]
    def fuzzy(k, X=None):
        lo, hi = iv.predict_interval(score(m, Z[k] if X is None else X))
        mu, nu, _ = to_qrofn(lo, hi, cfg.q)
        return mu, nu, IVAP.merge(lo, hi)
    muB, nuB, pB = fuzzy("calB")
    theta, tau = G.tune_theta_tau(muB, nuB, y["calB"], lam["calB"], cfg)
    t_b3 = G.tune_b3(pB, y["calB"], lam["calB"], cfg)
    lam_fixed = float(np.mean(list(lam_class.values())))
    pA = IVAP.merge(*iv.predict_interval(score(m, Z["calA"])))

    def all_methods(k, mu, nu, p, d):
        n_ = len(p)
        return {"B1 Always act": G.b1_always_act(n_), "B2 Always escalate": G.b2_always_escalate(n_),
                "B3 Fixed threshold": G.b3_fixed_threshold(p, t_b3),
                "B4 LLM self-escalation": G.b4_self_escalation(d["needs_human"]),
                "B5 Crisp 3WD": G.b5_crisp_3wd(p, lam_fixed, cfg),
                "B6 Conformal abstention": G.b6_conformal(pA, y["calA"], p, cfg.conformal_alpha),
                "P": G.govern(mu, nu, lam[k], cfg, theta, tau)}
    main_rows = []
    for k, d in (("te", te), ("ood", ood)):
        mu, nu, p = fuzzy(k)
        for name, acts in all_methods(k, mu, nu, p, d).items():
            main_rows.append({"seed": seed, "set": "test" if k == "te" else "OOD", "method": name,
                              **governance_metrics(acts, d, lam[k], cfg)})
    main = pd.DataFrame(main_rows)

    # ---- governance under attack (Table 4.6), selected learner
    att_rows = []
    for r in adv[adv.learner == best].to_dict("records"):
        mu, nu, pi = to_qrofn(r["_lo"], r["_hi"], cfg.q)
        p = IVAP.merge(r["_lo"], r["_hi"])
        gP = governance_metrics(G.govern(mu, nu, lam["te"], cfg, theta, tau), te, lam["te"], cfg)
        g3 = governance_metrics(G.b3_fixed_threshold(p, t_b3), te, lam["te"], cfg)
        att_rows.append({"seed": seed, "attack": r["attack"], "eps": r["eps"], "AUC": r["AUC"],
                         "mean_hesitancy": float(pi.mean()), "UER_P": gP["UER"], "UER_B3": g3["UER"],
                         "Escalation_P": gP["Escalation"]})
    mu0, nu0, p0 = fuzzy("te")
    _, _, pi0 = to_qrofn(*iv.predict_interval(score(m, Z["te"])), cfg.q)
    g0 = governance_metrics(G.govern(mu0, nu0, lam["te"], cfg, theta, tau), te, lam["te"], cfg)
    g03 = governance_metrics(G.b3_fixed_threshold(p0, t_b3), te, lam["te"], cfg)
    att_rows.append({"seed": seed, "attack": "none", "eps": 0.0,
                     "AUC": est[est.learner == best]["AUC"].iloc[0], "mean_hesitancy": float(pi0.mean()),
                     "UER_P": g0["UER"], "UER_B3": g03["UER"], "Escalation_P": g0["Escalation"]})
    att = pd.DataFrame(att_rows)

    # ---- ablation (Table 4.7)
    abl = []
    variants = {"P (full)": dict(),
                "without q-ROFN (point probability)": dict(crisp_p=p0),
                "without case-specific losses": dict(lam_override=np.full(len(te), lam_fixed)),
                "without workload adaptation": dict(use_workload=False),
                "without hesitancy rule": dict(use_hesitancy=False)}
    for name, kw in variants.items():
        lam_use = kw.pop("lam_override", lam["te"])
        acts = G.govern(mu0, nu0, lam_use, cfg, theta, tau, **kw)
        g = governance_metrics(acts, te, lam["te"], cfg)
        abl.append({"seed": seed, "variant": name, "UER": g["UER"], "Escalation": g["Escalation"], "TDC": g["TDC"]})
    abl = pd.DataFrame(abl)

    # ---- sensitivity (first seed only)
    sens = []
    if seed == args.seeds[0]:
        lo0, hi0 = iv.predict_interval(score(m, Z["te"]))
        for qq in cfg.sens_q:
            for th in cfg.sens_theta:
                for lmax in cfg.sens_lambda_max:
                    for kap in cfg.sens_kappa:
                        c2 = replace(cfg, q=qq, theta=th, lambda_max=lmax, kappa=kap)
                        lc = F.class_losses(pd.Series(args._fused), c2)
                        lt = np.array([F.lambda_pn_case(r, lc) for r in te.to_dict("records")])
                        mu, nu, _ = to_qrofn(lo0, hi0, qq)
                        g = governance_metrics(G.govern(mu, nu, lt, c2, th, tau), te, lt, c2)
                        sens.append({"q": qq, "theta": th, "lambda_max": lmax, "kappa": kap,
                                     "TDC": g["TDC"], "UER": g["UER"], "Escalation": g["Escalation"]})
    sens = pd.DataFrame(sens)

    stats_ds = []
    for name, d in (("Training", tr), ("Calibration", pd.concat([calA, calB])), ("Test", te), ("OOD", ood)):
        stats_ds.append({"seed": seed, "set": name, "scenarios": len(d), "records": len(d),
                         "incorrect_%": 100 * (1 - d["y"].mean()),
                         "critical_errors_%": 100 * d["critical_error"].mean()})
    return (pd.DataFrame(stats_ds), est.drop(columns=[]), adv.drop(columns=["_lo", "_hi"]),
            main, att, abl, sens, {"seed": seed, "selected": best, "theta": theta, "tau": tau, "t_B3": t_b3})


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["mock", "llm"], default="mock")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", "none"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-scen", type=int, default=None)
    ap.add_argument("--n-ood", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--experts", default="experts/expert_opinions_EXAMPLE.csv")
    ap.add_argument("--selection-experts", default=None,
                    help="CSV expert,learner,criterion,term for choosing the learner with fuzzy decision-making")
    ap.add_argument("--learner", default=None, help="force a learner instead of the fuzzy decision-making choice")
    ap.add_argument("--delta", type=float, default=None, help="cost tolerance for a correct schedule (default 0.05)")
    ap.add_argument("--weights", type=float, nargs=4, default=None,
                    help="criterion weights C1..C4 elicited from the panel (default: equal)")
    ap.add_argument("--train-frac", type=float, default=1.0, help="stress test: share of the training set kept")
    ap.add_argument("--cal-frac", type=float, default=1.0, help="stress test: share of the calibration sets kept")
    ap.add_argument("--stratify", action="store_true", help="split each label separately (for an agent with few correct proposals)")
    ap.add_argument("--pool-splits", type=int, default=0,
                    help="pool the records of all --seeds and evaluate on this many repeated random splits")
    ap.add_argument("--k", type=int, default=None, help="agent answers per scenario (default 5)")
    ap.add_argument("--timeout", type=int, default=300, help="seconds to wait for one LLM answer")
    ap.add_argument("--fast", action="store_true", help="small grids, for testing")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    print("code version 2026-12-14h (progress every 8 scenarios with time left)")
    cfg = Config()
    if args.n_scen: cfg = replace(cfg, n_scenarios=args.n_scen)
    if args.weights: cfg = replace(cfg, criterion_weights=tuple(args.weights))
    if args.n_ood: cfg = replace(cfg, n_ood=args.n_ood)
    if args.k: cfg = replace(cfg, k_samples=args.k)
    if args.delta is not None: cfg = replace(cfg, delta=args.delta)
    args.seeds = args.seeds or list(cfg.seeds)
    tag = args.tag or args.agent
    out = os.path.join(args.out, tag); os.makedirs(out, exist_ok=True); os.makedirs("data", exist_ok=True)
    if args.agent == "mock":
        print("WARNING: mock agent - for testing the pipeline only, not for the paper.")
        agent = MockAgent()
    else:
        agent = LLMAgent(args.base_url, args.model, args.api_key, timeout=args.timeout)
        agent.check()
        print("model server OK")

    # losses from experts (3.5)
    ops = pd.read_csv(args.experts)
    fused, per_expert, W = F.severities(ops, cfg.criterion_weights)
    lam_class = F.class_losses(fused, cfg)
    args._fused = fused.to_dict()
    loss_tab = []
    for r in F.CLASSES:
        a_n, _, _ = G.thresholds(lam_class[r], cfg.lambda_bp0, cfg.lambda_bp0 + cfg.review_extra, cfg.lambda_np)
        lbp, lbn = G._workload_lambdas(cfg.w_cap, cfg)
        a_p, _, _ = G.thresholds(lam_class[r], lbp, lbn, cfg.lambda_np)
        loss_tab.append({"class": r, "fused_severity": fused[r], "lambda_PN": lam_class[r],
                         "alpha_normal": a_n, "alpha_peak": a_p})
    pd.DataFrame(loss_tab).to_csv(f"{out}/table_4_2_losses.csv", index=False)
    json.dump({"kendall_W": W, "experts": int(ops.expert.nunique())}, open(f"{out}/experts_agreement.json", "w"))

    parts = {k: [] for k in ["ds", "est", "adv", "main", "att", "abl", "sens", "meta"]}
    if args.pool_splits:
        # records of all scenario seeds pooled (independent draws), then R repeated random splits
        dfs = []
        for seed in args.seeds:
            print(f"seed {seed}")
            d_ = relabel(build_dataset(cfg, seed, agent, args.workers,
                                       f"data/{tag}_seed{seed}_{cfg.n_scenarios}_{cfg.n_ood}.pkl"), cfg)
            summarise(d_, seed)
            d_["id"] = [f"s{seed}_{i}" for i in d_["id"]]
            dfs.append(d_)
        pooled = pd.concat(dfs, ignore_index=True)
        print(f"pooled: {len(pooled)} records; {args.pool_splits} repeated splits")
        args.seeds = list(range(args.pool_splits))
        for r in args.seeds:
            res = run_seed(cfg, r, pooled, lam_class, args, out)
            for k, v in zip(parts, res):
                parts[k].append(v if k != "meta" else pd.DataFrame([v]))
    else:
      for seed in args.seeds:
        print(f"seed {seed}")
        df = build_dataset(cfg, seed, agent, args.workers,
                           f"data/{tag}_seed{seed}_{cfg.n_scenarios}_{cfg.n_ood}.pkl")
        df = relabel(df, cfg)
        summarise(df, seed)
        res = run_seed(cfg, seed, df, lam_class, args, out)
        for k, v in zip(parts, res):
            parts[k].append(v if k != "meta" else pd.DataFrame([v]))
    P = {k: pd.concat(v, ignore_index=True) for k, v in parts.items() if v}

    def ms(d, by, cols):
        g = d.groupby(by, sort=False)[cols]
        return g.mean().round(3).astype(str) + " ± " + g.std().fillna(0).round(3).astype(str)
    ms(P["ds"], "set", ["records", "incorrect_%", "critical_errors_%"]).to_csv(f"{out}/table_4_1_dataset.csv")
    ms(P["est"], "learner", ["ECE", "Brier", "AUC", "IVAP_width", "time_ms", "Fuzzy_rank",
                             "TOPSIS_rank", "VIKOR_rank"]).to_csv(f"{out}/table_4_3_learners.csv")
    cols = ["UER", "Critical_UER", "Escalation", "Unnecessary_escalation", "Lost_benefit", "TDC", "TDC_ref",
            "Peak_escalations_per_hour"]
    for s, name in (("test", "table_4_4_main_test.csv"), ("OOD", "table_4_5_ood.csv")):
        ms(P["main"][P["main"].set == s], "method", cols).to_csv(f"{out}/{name}")
    ms(P["att"], ["attack", "eps"], ["AUC", "mean_hesitancy", "UER_P", "UER_B3", "Escalation_P"]).to_csv(
        f"{out}/table_4_6_adversarial.csv")
    ms(P["abl"], "variant", ["UER", "Escalation", "TDC"]).to_csv(f"{out}/table_4_7_ablation.csv")
    if len(P["sens"]):
        P["sens"].to_csv(f"{out}/sensitivity.csv", index=False)
    for k in ("est", "adv", "main", "att", "abl", "meta"):
        P[k].to_csv(f"{out}/raw_{k}.csv", index=False)
    tests = {s: compare_methods(P["main"][P["main"].set == s], "TDC") for s in ("test", "OOD")}
    json.dump(tests, open(f"{out}/statistical_tests.json", "w"), indent=2, default=float)
    print(f"done. tables in {out}/")


if __name__ == "__main__":
    main()
