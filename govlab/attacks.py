"""FGSM and PGD (Section 3.8) computed directly from the weights of a scikit-learn
MLP or logistic regression (white-box). Tree models receive transfer attacks."""
import numpy as np


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def input_grad(model, X, y):
    """Gradient of the binary cross-entropy w.r.t. the inputs."""
    name = type(model).__name__
    if name == "LogisticRegression":
        p = _sigmoid(X @ model.coef_[0] + model.intercept_[0])
        return (p - y)[:, None] * model.coef_[0][None, :]
    if name == "MLPClassifier":
        acts, zs = [X], []
        a = X
        for W, b in zip(model.coefs_[:-1], model.intercepts_[:-1]):
            z = a @ W + b
            zs.append(z)
            a = np.maximum(z, 0)
            acts.append(a)
        p = _sigmoid(a @ model.coefs_[-1] + model.intercepts_[-1]).ravel()
        delta = (p - y)[:, None] * model.coefs_[-1].T          # n x last_hidden
        for k in range(len(zs) - 1, -1, -1):
            delta = delta * (zs[k] > 0)
            delta = delta @ model.coefs_[k].T
        return delta
    raise ValueError("white-box gradient only for MLP and LR")


def fgsm(model, X, y, eps, mask, lo, hi):
    g = input_grad(model, X, y)
    return np.clip(X + eps * np.sign(g) * mask, lo, hi)


def pgd(model, X, y, eps, mask, lo, hi, steps=10):
    step = eps / 4
    Xa = X.copy()
    for _ in range(steps):
        g = input_grad(model, Xa, y)
        Xa = Xa + step * np.sign(g) * mask
        Xa = np.clip(np.clip(Xa, X - eps, X + eps), lo, hi)    # project to eps-ball, then physical range
    return Xa
