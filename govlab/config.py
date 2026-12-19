"""Experiment settings. Every value used in the paper is defined here."""
from dataclasses import dataclass, field


@dataclass
class Config:
    # ---------- dataset ----------
    n_scenarios: int = 5000          # in-distribution scenarios per seed
    n_ood: int = 500                 # out-of-distribution scenarios per seed
    horizon: int = 4                 # hours planned in one schedule
    k_samples: int = 5               # agent queries per scenario (self-consistency)
    delta: float = 0.05              # cost tolerance for a "correct" schedule
    u_max: int = 8                   # max shed hours per feeder in 24 h (history + horizon)
    gamma_fair: float = 50.0         # weight of the fairness term in the MILP objective
    v_min: float = 0.90              # minimum bus voltage (p.u.)
    line_margin: float = 1.15        # line rating = margin x base-case branch current
    temp_train: tuple = (30.0, 48.0) # temperature range of in-distribution scenarios (C)
    temp_ood: tuple = (48.5, 53.0)   # heat-wave range for OOD scenarios
    deficit_train: tuple = (0.10, 0.40)
    w_class: dict = field(default_factory=lambda: {"residential": 1.0, "commercial": 1.3})
    customers_per_kw: float = 1.5    # used to estimate customers affected

    # ---------- splits ----------
    frac_train: float = 0.60
    frac_cal: float = 0.20           # split again 50/50: IVAP fit / threshold tuning
    seeds: tuple = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

    # ---------- fuzzy three-way governance ----------
    q: int = 3
    theta: float = 0.25              # risk attitude (0 = cautious, 1 = optimistic); tuned
    tau: float = 0.30                # hesitancy threshold; tuned
    lambda_min: float = 5.0
    lambda_max: float = 100.0
    lambda_bp0: float = 1.0          # one routine engineer review = 1 cost unit
    review_extra: float = 1.0        # lambda_BN = lambda_BP + review_extra
    lambda_np: float = 3.0           # rejecting a correct proposal
    kappa: float = 0.5               # workload sensitivity of escalation cost
    w_cap: int = 6                   # escalations an engineer can handle per hour
    proposals_per_hour: int = 20     # proposals reviewed by one operator per hour
    criterion_weights: tuple = (0.25, 0.25, 0.25, 0.25)

    # ---------- baselines ----------
    conformal_alpha: float = 0.10
    ref_losses: dict = field(default_factory=lambda: {"PN": 50.0, "BP": 1.0, "BN": 2.0, "NP": 3.0})

    # ---------- adversarial ----------
    eps_grid: tuple = (0.01, 0.02, 0.05, 0.10)
    pgd_steps: int = 10
    attacked_features: tuple = ("deficit", "temperature", "max_loading", "min_voltage")

    # ---------- sensitivity ----------
    sens_q: tuple = (1, 2, 3, 5)
    sens_theta: tuple = (0.0, 0.25, 0.5, 0.75, 1.0)
    sens_lambda_max: tuple = (50.0, 100.0, 200.0)
    sens_kappa: tuple = (0.0, 0.5, 1.0)
