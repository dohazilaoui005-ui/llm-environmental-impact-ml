"""
scripts/validation_experiments.py - Propriétaire : Nouha.
Contrôles numériques et mathématiques qui ne dépendent que des contrats figés :
  - models/linear_regression_energy.npz (w, b, mu, sigma, feature_names, unit)
  - data/processed/splits.npz (X_*, y_* standardisés, y en Wh)

Lancer : python -m scripts.validation_experiments
(ablation, résidus par modèle et sensibilité au seuil dépendent de clean.csv et de
src/axes/* : à ajouter une fois leurs colonnes / signatures connues.)
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "linear_regression_energy.npz"
SPLITS = ROOT / "data" / "processed" / "splits.npz"


def load():
    if not MODEL.exists() or not SPLITS.exists():
        raise SystemExit("npz du modèle ou splits.npz absent : lancer d'abord le pipeline.")
    m = np.load(MODEL, allow_pickle=True)
    s = np.load(SPLITS, allow_pickle=True)
    return m, s


def predict(X, w, b):
    return X @ w + b


def gd_vs_lstsq(m, s):
    """La GD doit retrouver la solution exacte des moindres carrés (sur Train)."""
    w, b = np.asarray(m["w"], float).ravel(), float(np.asarray(m["b"]).ravel()[0])
    Xtr, ytr, Xte = s["X_train"], s["y_train"], s["X_test"]
    A = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    sol, *_ = np.linalg.lstsq(A, ytr, rcond=None)
    w_ls, b_ls = sol[:-1], sol[-1]
    dw = float(np.max(np.abs(w - w_ls)))
    db = abs(b - b_ls)
    dp = float(np.max(np.abs(predict(Xte, w, b) - predict(Xte, w_ls, b_ls))))
    print("[gd_vs_lstsq]")
    print(f"  écart max des poids        : {dw:.3e}  (standardisés)")
    print(f"  écart du biais             : {db:.3e}  Wh")
    print(f"  écart max des prédictions  : {dp:.3e}  Wh (Test)")
    print("  OK (<= 1e-6)" if max(dw, db, dp) <= 1e-6 else "  ALERTE : GD non convergée ou bug")


def raw_coefficients(m, s):
    """w/sigma (Wh par unité brute) et biais brut doivent redonner les mêmes prédictions."""
    w, b = np.asarray(m["w"], float).ravel(), float(np.asarray(m["b"]).ravel()[0])
    mu, sigma = np.asarray(m["mu"], float).ravel(), np.asarray(m["sigma"], float).ravel()
    names = [str(n) for n in m["feature_names"]]
    w_raw = w / sigma
    b_raw = b - float(np.sum(w * mu / sigma))
    Xte = s["X_test"]
    X_raw = Xte * sigma + mu
    d = float(np.max(np.abs(predict(Xte, w, b) - (X_raw @ w_raw + b_raw))))
    print("[raw_coefficients]")
    for n, c in zip(names, w_raw):
        print(f"  {n:30s} {c:+.6e} Wh/unité   (+100 unités = {100 * c:+.4f} Wh)")
    print(f"  biais brut : {b_raw:.6f} Wh")
    print(f"  écart max prédictions standardisé vs brut : {d:.3e} Wh")


def linearity(m, s):
    """Moyenne des prédictions = prédiction à la moyenne des entrées."""
    w, b = np.asarray(m["w"], float).ravel(), float(np.asarray(m["b"]).ravel()[0])
    X = s["X_test"]
    d = abs(float(np.mean(predict(X, w, b))) - float(predict(X.mean(axis=0), w, b)))
    print("[linearity]")
    print(f"  |moyenne(pred) - pred(moyenne)| = {d:.3e} Wh")


if __name__ == "__main__":
    m, s = load()
    gd_vs_lstsq(m, s)
    raw_coefficients(m, s)
    linearity(m, s)
