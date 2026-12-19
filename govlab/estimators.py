"""Error-estimation layer (Section 3.4): four learners, grouped tuning, IVAP intervals."""
import time
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.utils.class_weight import compute_sample_weight

GRIDS = {   # Table 3.1 (reduce with --fast for quick tests)
    "GB": (GradientBoostingClassifier(random_state=0),
           {"n_estimators": [100, 300, 500], "learning_rate": [0.03, 0.1],
            "max_depth": [2, 3, 5], "subsample": [0.8, 1.0]}),
    "ET": (ExtraTreesClassifier(class_weight="balanced", n_jobs=-1, random_state=0),
           {"n_estimators": [300, 500], "max_depth": [None, 10, 20], "min_samples_leaf": [1, 5]}),
    "MLP": (MLPClassifier(activation="relu", solver="adam", max_iter=200,
                          early_stopping=True, random_state=0),
            {"hidden_layer_sizes": [(64, 32), (128, 64)], "learning_rate_init": [1e-3, 3e-4],
             "alpha": [1e-4, 1e-3]}),   # sklearn MLP has no dropout; L2 'alpha' is used instead
    "LR": (LogisticRegression(class_weight="balanced", max_iter=2000),
           {"C": [0.01, 0.1, 1, 10]}),
}
FAST_GRIDS = {"GB": {"n_estimators": [100], "max_depth": [3]},
              "ET": {"n_estimators": [200], "min_samples_leaf": [1]},
              "MLP": {"hidden_layer_sizes": [(64, 32)]},
              "LR": {"C": [1.0]}}


def train_learner(name, X, y, groups, fast=False, seed=0):
    est, grid = GRIDS[name]
    est = est.set_params(random_state=seed) if "random_state" in est.get_params() else est
    grid = FAST_GRIDS[name] if fast else grid
    fit_params = {}
    if name in ("GB", "MLP"):            # class weights through sample weights where supported
        if name == "GB":
            fit_params["sample_weight"] = compute_sample_weight("balanced", y)
    n_groups = len(np.unique(groups))
    cv = GroupKFold(n_splits=min(5, n_groups))
    gs = GridSearchCV(est, grid, scoring="neg_brier_score", cv=cv, n_jobs=-1)
    t0 = time.time()
    gs.fit(X, y, groups=groups, **fit_params)
    return gs.best_estimator_, gs.best_params_, time.time() - t0


def score(model, X):
    return model.predict_proba(X)[:, 1]


class IVAP:
    """Inductive Venn-Abers predictor (Vovk & Petej, 2014) on a calibration set."""

    def fit(self, s_cal, y_cal):
        self.s, self.y = np.asarray(s_cal, float), np.asarray(y_cal, int)
        return self

    def predict_interval(self, s_test):
        p0, p1 = np.empty(len(s_test)), np.empty(len(s_test))
        for j, s in enumerate(np.asarray(s_test, float)):
            xs = np.append(self.s, s)
            for lab, out in ((0, p0), (1, p1)):
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
                iso.fit(xs, np.append(self.y, lab))
                out[j] = iso.predict([s])[0]
        lo, hi = np.minimum(p0, p1), np.maximum(p0, p1)
        return lo, hi

    @staticmethod
    def merge(lo, hi):
        """Single calibrated probability from the interval (Vovk & Petej)."""
        return hi / (1.0 - lo + hi)


def to_qrofn(lo, hi, q):
    mu, nu = lo, 1.0 - hi
    pi = np.clip(1.0 - mu ** q - nu ** q, 0, 1) ** (1.0 / q)
    return mu, nu, pi
