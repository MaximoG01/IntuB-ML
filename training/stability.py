"""
Prediction instability (Riley & Collins, Biometrical Journal 2023): how much would a patient's predicted risk
change if the model had been developed on another sample of the same size from the same population?

The whole development procedure (including the inner CV that chooses the penalty) is repeated on B bootstrap
samples; every bootstrap model predicts the original patients. Reported:
  MAPE            mean absolute difference between bootstrap and original prediction (percentage points)
  MAPE p90        the same, 90th percentile across patients (the most unstable ones)
  flip            share of bootstrap models that put the patient on the other side of the 15% threshold
  patients >20%   share of patients whose decision flips in more than 20% of the bootstrap models
  band            for the instability plot: original risk vs 2.5-97.5% of the bootstrap risks, by risk group
Only aggregates are returned (no patient rows).
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.base import clone

from training.evaluate import THRESHOLD


def bootstrap_predictions(model, X: np.ndarray, y: np.ndarray, n_boot: int = 200, seed: int = 42):
    rng = np.random.default_rng(seed)
    original = clone(model).fit(X, y).predict_proba(X)[:, 1]
    boots = []
    while len(boots) < n_boot:
        i = rng.integers(0, len(y), len(y))
        if 5 <= y[i].sum() <= len(i) - 5:  # inner CV needs events in every fold
            boots.append(clone(model).fit(X[i], y[i]).predict_proba(X)[:, 1])
    return original, np.array(boots)


def summarize(original: np.ndarray, boots: np.ndarray, t: float = THRESHOLD, n_groups: int = 20) -> Dict:
    err = np.abs(boots - original).mean(axis=0)
    flip = ((boots >= t) != (original >= t)).mean(axis=0)
    order = np.argsort(original)
    band = []
    for g in np.array_split(order, n_groups):  # groups of ~25 patients, by original risk
        b = boots[:, g]
        band.append({"p": round(float(original[g].mean()), 4), "lo": round(float(np.percentile(b, 2.5)), 4),
                     "hi": round(float(np.percentile(b, 97.5)), 4), "median": round(float(np.median(b)), 4)})
    return {"mape": float(err.mean()), "mape_p90": float(np.percentile(err, 90)),
            "flip_mean": float(flip.mean()), "patients_flip_gt20": float((flip > 0.2).mean()),
            "p_min": float(original.min()), "p_max": float(original.max()), "band": band, "n_boot": int(len(boots))}


def run(models: Dict[str, object], X: np.ndarray, y: np.ndarray, n_boot: int = 200, seed: int = 42) -> Dict:
    out = {}
    for name, (model, Xm) in models.items():
        out[name] = summarize(*bootstrap_predictions(model, Xm, y, n_boot=n_boot, seed=seed))
        r = out[name]
        print(f"  stability {name:38s} MAPE {r['mape'] * 100:4.1f} pp  p90 {r['mape_p90'] * 100:4.1f} pp  "
              f"flip {r['flip_mean'] * 100:4.1f}%  patients >20% {r['patients_flip_gt20'] * 100:4.1f}%")
    return out
