# app/inference.py
"""
Load the exported model (models/<ACTIVE>/model.json) and predict with numpy only.
Training happens offline in training/; the app never trains the active model.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

FEATURE_LABELS = {
    "age": "Age",
    "sex_male": "Male sex",
    "bmi": "BMI",
    "asa": "ASA",
    "emergency": "Emergency",
    "mallampati": "Mallampati",
    "video_laryngoscope": "Video laryngoscope",
    "mallampati_ge3": "Mallampati III–IV",
    "mouth_lt4": "Mouth opening < 4 cm",
    "dtm": "Thyromental distance",
    "neck_limited": "Neck movement ≤ 90°",
    "no_prognath": "Cannot protrude the jaw",
    "history_difficult_any": "History of difficult intubation",
    "history_difficult": "History of difficult intubation",
}


@lru_cache(maxsize=1)
def active_model() -> Optional[dict]:
    """The model named in models/ACTIVE, or None if there is no exported model."""
    try:
        name = (MODELS_DIR / "ACTIVE").read_text(encoding="utf-8").strip()
        return load_model(name)
    except (OSError, ValueError):
        return None


def load_model(name: str) -> dict:
    return json.loads((MODELS_DIR / name / "model.json").read_text(encoding="utf-8"))


# Source of the active model's training data: cited as a numbered reference, not named in the text (SPEC §12)
THYROID_REFERENCE = ("De Cassai A, Papaccio F, Betteto G, Schiavolin C, Iacobone M, Carron M. Prediction of difficult "
                     "tracheal intubations in thyroid surgery. Predictive value of neck circumference to thyromental "
                     "distance ratio. PLoS ONE 2019;14(2):e0212976. doi:10.1371/journal.pone.0212976 "
                     "(data: S1 Database, CC-BY 4.0)")

STUDY_MODELS = ("thyroid-lr-v2", "thyroid-lr-v1", "laryngoscope-lr-v1")


@lru_cache(maxsize=1)
def study_models() -> Dict[str, dict]:
    """Exported models of the project's studies (for the 'Impara' pages), keyed by name."""
    out = {}
    for name in STUDY_MODELS:
        try:
            out[name] = load_model(name)
        except (OSError, ValueError):
            pass
    return out


@lru_cache(maxsize=1)
def teaching_data() -> Optional[dict]:
    """Precomputed material for the 'Impara' pages (models/<ACTIVE>/teaching.json), if any."""
    try:
        name = (MODELS_DIR / "ACTIVE").read_text(encoding="utf-8").strip()
        return json.loads((MODELS_DIR / name / "teaching.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def record_features(r) -> Dict[str, Optional[float]]:
    """Map an IntubationRecord-like object to the model's feature names (None = missing)."""
    bmi = None
    if r.weight and getattr(r, "height", None):
        bmi = r.weight / ((r.height / 100.0) ** 2)
    sex = (getattr(r, "sex", None) or "").upper()
    mallampati = getattr(r, "mallampati", None)
    dii, dtm = getattr(r, "dii", None), getattr(r, "dtm", None)
    neck, prognath = getattr(r, "neck_movement", None), getattr(r, "can_prognath", None)
    history = getattr(r, "history_difficult", None)
    flag = lambda cond, value: None if value is None else float(cond)  # noqa: E731
    return {
        # yes/no items as in the thyroid-surgery dataset (SPEC §11)
        "mallampati_ge3": flag(mallampati is not None and mallampati >= 3, mallampati),
        "mouth_lt4": flag(dii is not None and dii < 4, dii),
        "dtm": float(dtm) if dtm is not None else None,
        "neck_limited": flag(neck is not None and neck >= 1, neck),  # 0 = > 90°
        "no_prognath": flag(prognath is False, prognath),
        "history_difficult_any": flag(history is not None and history >= 1, history),  # v1: doubtful = yes
        # v2 (SPEC §12): the data record only yes/no; "Questionable" counts half of "Definite", as in El-Ganzouri
        # (1 point vs 2). An assumption, not estimated from data: it halves the log-odds contribution.
        "history_difficult": None if history is None else {0: 0.0, 1: 0.5, 2: 1.0}.get(int(history)),

        "age": float(r.age) if r.age is not None else None,
        "sex_male": 1.0 if sex == "M" else 0.0 if sex == "F" else None,
        "bmi": bmi,
        "asa": float(r.asa) if getattr(r, "asa", None) is not None else None,
        "emergency": None if getattr(r, "emergency", None) is None else float(bool(r.emergency)),
        "mallampati": float(mallampati) if mallampati is not None else None,
    }


def predict_features(values: Dict[str, Optional[float]], model: dict) -> Tuple[float, List[dict]]:
    """
    Probability from a dict of feature values. Features in model["fixed"] (e.g. the device:
    prediction is for direct laryngoscopy) override the input and are flagged as fixed.
    Contribution = coefficient x standardized value (log-odds). Missing values: if the model has
    pattern submodels, the submodel without those signs is used and they are flagged as omitted
    (training/submodels.py explains why); otherwise the training median is used (flagged as imputed).
    """
    fixed = model.get("fixed", {})
    intercept, coef = model["intercept"], model["coef"]
    missing = {f for f in model["features"] if f not in fixed and values.get(f) is None}
    sub = None
    if missing and "submodels" in model:
        sub = model["submodels"].get("|".join(f for f in model["features"] if f not in missing))
    if sub is not None:
        intercept, coef = sub["intercept"], sub["coef"]
    z = intercept
    contributions = []
    for f in model["features"]:
        label = FEATURE_LABELS.get(f, f)
        if sub is not None and f in missing:
            contributions.append({"feature": f, "label": label, "value": None, "contribution": 0.0,
                                  "imputed": False, "omitted": True, "fixed": False})
            continue
        v = fixed.get(f, values.get(f))
        imputed = v is None
        if imputed:
            v = model["impute"][f]
        c = coef[f] * (v - model["mean"][f]) / model["scale"][f]
        z += c
        contributions.append({"feature": f, "label": label, "value": v, "contribution": c,
                              "imputed": imputed, "omitted": False, "fixed": f in fixed})
    contributions.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    return 1.0 / (1.0 + math.exp(-z)), contributions


def clinical_alerts(r) -> List[str]:
    """
    Clinical rules applied OUTSIDE the model (SPEC §12): they force "prepare plan B" whatever the predicted risk,
    and do not change the number. A definite history of difficult intubation is the strongest known sign, but the
    training data have only 6 such patients, too few for the model to weigh it.
    """
    alerts = []
    if getattr(r, "history_difficult", None) == 2:
        alerts.append("Definite history of difficult intubation: prepare plan B whatever the model's risk.")
    return alerts


def predict(r, model: Optional[dict] = None) -> Optional[Tuple[float, List[dict]]]:
    """Return (probability, contributions) for a record, or None without an active model."""
    model = model or active_model()
    if model is None:
        return None
    return predict_features(record_features(r), model)
