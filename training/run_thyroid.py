"""
Thyroid-surgery cohort [1] (SPEC §11, amended in §12) and export of the primary model, version 2.

    venv\\Scripts\\python.exe -m training.run_thyroid                 # full study (~10 minutes)
    venv\\Scripts\\python.exe -m training.run_thyroid --teaching-only # only teaching.json and submodels

Writes models/thyroid-lr-v2/ (model.json, model_card.md, teaching.json) and models/ACTIVE.

What changed from v1 (SPEC §12): yes/no signs are no longer standardized before the ridge penalty (ItemScaler),
"Questionable" history is not counted as "yes" in the app, more algorithms are compared (lasso, decision tree,
random forest, kernel SVM), El-Ganzouri is also compared as a 0-12 score, ROC and precision-recall curves are
averaged over the CV repeats, and prediction stability is measured with the bootstrap.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from app import inference
from training import thyroid, evaluate, missing_sim, run_vitaldb, stability, submodels, teaching
from training.preprocess import ItemScaler
from training.run_laryngoscope import coef_bootstrap, fmt_ci, probast_and_limitations

MODEL_NAME = "thyroid-lr-v2"
PREVIOUS = "thyroid-lr-v1"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
N_REPEATS = 20
N_BOOT_STABILITY = 200
BINARY_IDX = [thyroid.FEATURES.index(f) for f in thyroid.BINARY]
LABELS = {
    "null": "No model (prevalence)",
    "egri": "El-Ganzouri ≥ 4 (recalibrated)",
    "egri_score": "El-Ganzouri score 0–12 (recalibrated)",
    "mallampati": "Mallampati ≥ III only",
    "lr": "Ridge logistic v2 (L2, signs 0/1)",
    "lr_v1": "Ridge logistic v1 (L2, standardized)",
    "lasso": "Lasso logistic (L1)",
    "tree": "Decision tree (depth 3)",
    "rf": "Random forest",
    "hgb": "Gradient boosting",
    "svm": "SVM, RBF kernel",
    "mlp": "Neural network (MLP 8)",
}
LINEAR = {"lr", "lr_v1", "lasso", "egri", "egri_score", "mallampati"}
PRIMARY = LABELS["lr"]
POPULATION = "adults scheduled for thyroidectomy, expected difficult intubation excluded"
METHOD = f"stratified 5-fold CV × {N_REPEATS} (nested CV for the penalty)"
REFERENCES = [thyroid.REFERENCE,
              "El-Ganzouri AR, McCarthy RJ, Tuman KJ, Tanck EN, Ivankovich AD. Preoperative airway assessment: "
              "predictive value of a multivariate risk index. Anesth Analg 1996;82:1197-204.",
              "Riley RD, Collins GS. Stability of clinical prediction models developed using statistical or "
              "machine learning methods. Biom J 2023;65:e2200302.",
              "Gelman A. Scaling regression inputs by dividing by two standard deviations. Stat Med 2008;27:2865-73."]
CHANGES = [
    "Yes/no signs are no longer standardized before the ridge penalty: they stay on their 0/1 scale, continuous "
    "predictors are divided by 2 SD [4]. In v1 a rare sign (history of difficult intubation: 6 patients) got a "
    "very large weight (OR 8.5 for yes vs no).",
    "In the app a 'Questionable' history of difficult intubation counts half of 'Definite', as in El-Ganzouri "
    "(1 point vs 2): the dataset records only yes/no, so the half weight is an assumption, stated on the page.",
    "Added to the comparison: lasso, decision tree, random forest, kernel SVM, the El-Ganzouri score rebuilt from "
    "the items (0-12), averaged ROC and precision-recall curves, and prediction stability [3].",
    "A definite history of difficult intubation triggers a clinical alert outside the model ('prepare plan B' "
    "whatever the risk): the data are too few to weigh it.",
    "These changes were decided after seeing v1 in use (not pre-specified): v2 is a protocol amendment (SPEC §12).",
]


def item_scaler(cols=None):
    """ItemScaler for a subset of thyroid.FEATURES given by column indices (None = all)."""
    cols = list(range(len(thyroid.FEATURES))) if cols is None else list(cols)
    return ItemScaler([i for i, j in enumerate(cols) if j in BINARY_IDX])


def ridge(scaler):
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", scaler),
                     ("lr", LogisticRegressionCV(Cs=10, cv=5, scoring="neg_log_loss", max_iter=2000))])


def make_models(seed: int = 42) -> dict:
    shared = run_vitaldb.make_models(seed)
    lasso = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", item_scaler()),
                      ("lr", LogisticRegressionCV(Cs=10, cv=5, penalty="l1", solver="saga", scoring="neg_log_loss",
                                                  max_iter=5000))])
    svm = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                    ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=seed))])
    return {
        "lr": ridge(item_scaler()),
        "lr_v1": ridge(StandardScaler()),
        "lasso": lasso,
        "tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=seed),
        "rf": RandomForestClassifier(n_estimators=300, min_samples_leaf=10, max_features="sqrt", random_state=seed,
                                     n_jobs=-1),
        "hgb": shared["hgb"],
        "svm": svm,
        "mlp": shared["mlp"],
    }


def unpenalized():
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", item_scaler()),
                     ("lr", LogisticRegression(C=1e6, max_iter=5000))])


def limitations(events: int) -> list:
    return [
        f"{events} events: estimates still unstable; sample size below Riley's criteria.",
        "Thyroid surgery only, one centre; patients with an expected difficult intubation excluded.",
        "Mallampati, neck movement and history of difficult intubation available only as yes/no.",
        "Version 2 changes were decided after seeing version 1 (protocol amendment, SPEC §12).",
        "Overall risk of bias high (PROBAST). Not externally validated. **Do not use for clinical decisions.**",
    ]


def fixed_curves(y, score) -> dict:
    """ROC and PR of an untrained score (computed on all patients) on the same grid as the CV curves."""
    fpr, tpr, _ = roc_curve(y, score)
    prec, rec, _ = precision_recall_curve(y, score)
    g = evaluate.GRID
    return {"grid": g.tolist(), "tpr": np.interp(g, fpr, tpr).round(4).tolist(),
            "precision": [round(float(prec[rec >= r].max()), 4) for r in g]}


def egri_reference(df) -> dict:
    """M0: the 1996 rule as it is (positive if score >= 4) and the rebuilt 0-12 score, no fitting."""
    y, rule, score = df["difficult"].to_numpy(), df["egri_ge4"].to_numpy(), df["egri_score"].to_numpy()
    m = evaluate.threshold_metrics(y, rule, t=0.5)
    return {"auc": float(roc_auc_score(y, rule)),
            **{k: m[k] for k in ("sensitivity", "specificity", "ppv", "npv", "flagged")},
            "net_benefit": evaluate.net_benefit(y, rule),
            "score_auc": evaluate.bootstrap_auc_ci(y, score), "score_curves": fixed_curves(y, score),
            "agreement_with_dataset": float(((df["egri_score"] >= 4) == (df["egri_ge4"] == 1)).mean())}


def external_vitaldb(df):
    model = inference.load_model(run_vitaldb.MODEL_NAME)
    y = df["difficult"].to_numpy()
    p = np.array([inference.predict_features({"age": r.age, "sex_male": r.sex_male, "bmi": r.bmi,
                                              "asa": None, "emergency": 0.0}, model)[0] for r in df.itertuples()])
    slope, _ = evaluate.calibration_slope_intercept(y, p)
    return {"model": model["name"], "auc_ci": evaluate.bootstrap_auc_ci(y, p), "mean_predicted": float(p.mean()),
            "observed": float(y.mean()), "cal_slope": slope, "flagged": float((p >= evaluate.THRESHOLD).mean())}


def effects(model: dict) -> list:
    """Odds ratios in clinical units: yes vs no for signs, per UNITS step for continuous predictors."""
    out = []
    for f in model["features"]:
        step, per = thyroid.UNITS.get(f, (1.0, "yes vs no"))
        k = step / model["scale"][f]
        ci = model["coef_ci"][f]
        out.append({"feature": f, "per": per, "or": float(np.exp(model["coef"][f] * k)),
                    "lo": float(np.exp(ci["lo"] * k)), "hi": float(np.exp(ci["hi"] * k))})
    return out


SCENARIO_BASE = {"mallampati_ge3": 0.0, "mouth_lt4": 0.0, "dtm": 7.5, "neck_limited": 0.0, "no_prognath": 0.0,
                 "history_difficult": 0.0, "bmi": 25.0}
SCENARIOS = [("No risk sign (TMD 7.5 cm, BMI 25)", {}),
             ("+ Mallampati III–IV", {"mallampati_ge3": 1.0}),
             ("+ mouth opening < 4 cm", {"mouth_lt4": 1.0}),
             ("+ neck movement ≤ 90°", {"neck_limited": 1.0}),
             ("+ cannot protrude the jaw", {"no_prognath": 1.0}),
             ("+ history of difficult intubation", {"history_difficult": 1.0}),
             ("+ TMD 5.5 cm", {"dtm": 5.5}),
             ("+ BMI 35", {"bmi": 35.0}),
             ("+ Mallampati III–IV and history", {"mallampati_ge3": 1.0, "history_difficult": 1.0}),
             ("+ Mallampati, mouth < 4 cm, TMD 5.5 cm, BMI 35",
              {"mallampati_ge3": 1.0, "mouth_lt4": 1.0, "dtm": 5.5, "bmi": 35.0})]


def scenarios(model: dict) -> list:
    """Risk of a reference patient when one sign at a time is added: v1 vs v2 ('one sign test')."""
    try:
        v1 = inference.load_model(PREVIOUS)
    except (OSError, ValueError):
        v1 = None
    out = []
    for label, change in SCENARIOS:
        values = {**SCENARIO_BASE, **change}
        values["history_difficult_any"] = values["history_difficult"]  # v1's name for the same item
        row = {"scenario": label, "v2": inference.predict_features(values, model)[0]}
        if v1:
            row["v1"] = inference.predict_features(values, v1)[0]
        out.append(row)
    return out


PROBAST = [
    {"domain": "1. Participants", "risk": "high", "applicability": "high",
     "why": "Patients with an expected difficult intubation were excluded by protocol: the most obvious cases "
            "are missing, and the ability of the predictors to discriminate is distorted (spectrum bias).",
     "applicability_why": "Thyroid surgery only (77% women, a quarter with a large goitre), one centre."},
    {"domain": "2. Predictors", "risk": "low", "applicability": "low",
     "why": "Measured at the anaesthesia visit, before intubation, with standard definitions.",
     "applicability_why": "Almost all the El-Ganzouri items, the same as in the app's form."},
    {"domain": "3. Outcome", "risk": "unclear", "applicability": "low",
     "why": "Cormack with a conventional curved blade, standard definition; the intubating clinician probably "
            "knows the pre-operative assessment (not blinded).",
     "applicability_why": "Exactly the project's outcome (direct laryngoscopy, Cormack 3–4)."},
    {"domain": "4. Analysis", "risk": "high", "applicability": None,
     "why": "48 events for 7 predictors (about 7 per predictor), below Riley's sample size; Mallampati, neck and "
            "history arrive already cut into yes/no; v2 changes decided after seeing v1. In favour: predictors "
            "fixed in advance, no missing values, penalization, calibration, optimism and stability measured.",
     "applicability_why": None},
]
PROBAST_OVERALL = {"risk": "high", "applicability": "high"}


def model_card(model: dict) -> str:
    d, v = model["training_data"], model["validation"]
    m0 = v["egri_rule"]
    lines = [
        f"# Model card — {model['name']}", "",
        f"Created: {model['created']} · ridge logistic regression (L2, C={model['C']:.3g}; yes/no signs on their "
        "0/1 scale, continuous predictors / 2 SD) · protocol: SPEC §11, amended in §12", "",
        "## Changes from version 1", *[f"- {c}" for c in model["changes"]], "",
        "## Data",
        f"- {d['source']} [1], sha256 `{d['sha256'][:12]}…`.",
        f"- {d['n']} adults scheduled for thyroidectomy; {d['events']} with Cormack 3–4 ({d['prevalence'] * 100:.1f}%), "
        "conventional curved blade.",
        "- Patients with an expected difficult intubation excluded by protocol.",
        f"- Predictors: {', '.join(inference.FEATURE_LABELS[f] for f in model['features'])}.", "",
        f"## Internal validation (stratified 5-fold CV × {N_REPEATS} repeats)",
        "AUC computed within each fold; mean and 2.5–97.5% range across repeats (variability, not a CI). "
        "AUPRC: area under the precision-recall curve (no model = prevalence).", "",
        "| Model | AUC per fold | AUPRC | Brier | Calibr. slope | Sens. @15% | Spec. @15% | Flagged @15% |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in v["results"].items():
        m = r["metrics"]
        lines.append(f"| {name} | {fmt_ci(r['auc_fold'])} | {m['auprc']['mean']:.3f} | {fmt_ci(m['brier'])} | "
                     f"{fmt_ci(m['cal_slope'])} | {fmt_ci(m['sensitivity'], True)} | {fmt_ci(m['specificity'], True)} | "
                     f"{fmt_ci(m['flagged'], True)} |")
    s = m0["score_auc"]
    lines += [
        "", f"**El-Ganzouri [2] ≥ 4 as a fixed rule (M0)**: AUC {m0['auc']:.3f}, sensitivity {m0['sensitivity'] * 100:.1f}%, "
        f"specificity {m0['specificity'] * 100:.1f}%, PPV {m0['ppv'] * 100:.1f}%, flagged {m0['flagged'] * 100:.1f}%.",
        f"**El-Ganzouri score 0–12, rebuilt from the items, untrained**: AUC {s['auc']:.3f} ({s['lo']:.3f}–{s['hi']:.3f}); "
        f"agrees with the dataset's own ≥ 4 in {m0['agreement_with_dataset'] * 100:.1f}% of patients.",
        "", "## Optimism (Harrell's bootstrap)", "",
        "| Model | AUC apparent | AUC corrected | Calibr. slope corrected |", "|---|---|---|---|",
        *[f"| {title} | {o['auc']['apparent']:.3f} | {o['auc']['corrected']:.3f} | {o['cal_slope']['corrected']:.3f} |"
          for title, o in (("Ridge v2 (primary)", v["optimism"]), ("Ridge v1", v["optimism_v1"]),
                           ("Unpenalized logistic", v["optimism_unpenalized"]))],
        "", "## Odds ratios of the primary model (bootstrap 95% interval)", "",
        *[f"- {inference.FEATURE_LABELS[e['feature']]} ({e['per']}): OR {e['or']:.2f} ({e['lo']:.2f}–{e['hi']:.2f})"
          for e in model["effects"]],
        "", f"## Prediction stability [3] ({v['stability'][PRIMARY]['n_boot']} bootstrap models per method)",
        "MAPE: mean absolute change of a patient's risk if the model were developed on another sample. "
        "Flip: share of bootstrap models that move the patient across the 15% threshold.", "",
        "| Method | MAPE (pp) | MAPE p90 (pp) | Mean flip | Patients flipping > 20% |", "|---|---|---|---|---|",
        *[f"| {name} | {r['mape'] * 100:.1f} | {r['mape_p90'] * 100:.1f} | {r['flip_mean'] * 100:.1f}% | "
          f"{r['patients_flip_gt20'] * 100:.1f}% |" for name, r in v["stability"].items()],
        "", "## One sign at a time (reference patient)", "",
        "| Patient | v1 | v2 |", "|---|---|---|",
        *[f"| {s['scenario']} | {s.get('v1', float('nan')) * 100:.1f}% | {s['v2'] * 100:.1f}% |" for s in v["scenarios"]],
    ]
    t, e, n = v["thyroid_model"], v["external_vitaldb"], v["sample_size"]
    lines += [
        "", "## Secondary analyses",
        f"- **+ neck circumference** (thyroid-only model): AUC per fold {fmt_ci(t['auc_fold'])}.",
        f"- **VitalDB model on these patients**: AUC {e['auc_ci']['auc']:.3f} ({e['auc_ci']['lo']:.3f}–{e['auc_ci']['hi']:.3f}); "
        f"mean predicted risk {e['mean_predicted'] * 100:.1f}% vs {e['observed'] * 100:.1f}% observed.",
        f"- **Minimum sample size (Riley 2020)** with {len(model['features'])} predictors: {n['n_required']} patients "
        f"({n['events_required']} events); available {d['n']} ({d['events']}).",
        *probast_and_limitations(model),
        "## References", *[f"{i}. {r}" for i, r in enumerate(model["references"], 1)],
    ]
    return "\n".join(lines) + "\n"


def write_teaching(X, y, chosen_C):
    """teaching.json for the Learn pages; also callable alone (python -m training.run_thyroid --teaching-only)."""
    labels = [inference.FEATURE_LABELS[f] for f in thyroid.FEATURES]
    material = teaching.material(X, y, labels, 0, "Mallampati ≥ III", thyroid.SOURCE, chosen_C=chosen_C,
                                 scaler=item_scaler)
    material["missing"] = [{"scenario": s, "method": m, **{k: round(v, 3) for k, v in r.items()}}
                           for (s, m), r in missing_sim.run(X, y, chosen_C, scaler=item_scaler).items()]
    (MODELS_DIR / MODEL_NAME / "teaching.json").write_text(json.dumps(material), encoding="utf-8")


def teaching_only():
    """Rebuild teaching.json and the pattern submodels without rerunning the whole study."""
    df = thyroid.load()
    X, y = df[thyroid.FEATURES].to_numpy(dtype=float), df["difficult"].to_numpy(dtype=int)
    path = MODELS_DIR / MODEL_NAME / "model.json"
    model = json.loads(path.read_text(encoding="utf-8"))
    model["submodels"] = submodels.pattern_submodels(X, y, thyroid.FEATURES, model["C"], scaler=item_scaler())
    path.write_text(json.dumps(model, indent=1), encoding="utf-8")
    write_teaching(X, y, model.get("C"))
    print(f"Rewrote teaching.json and {len(model['submodels'])} submodels in model.json")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # labels contain ≥ and –; the Windows console default would fail
    df = thyroid.load()
    y = df["difficult"].to_numpy(dtype=int)
    X = df[thyroid.FEATURES].to_numpy(dtype=float)
    print(f"Thyroid cohort: {len(y)} patients, {y.sum()} Cormack 3-4 ({y.mean() * 100:.1f}%)")

    models = make_models()
    plain = lambda: LogisticRegression(max_iter=1000)  # noqa: E731
    candidates = {  # key -> (model, columns)
        "null": (DummyClassifier(strategy="prior"), X),
        "egri": (plain(), df[["egri_ge4"]].to_numpy()),
        "egri_score": (plain(), df[["egri_score"]].to_numpy()),
        "mallampati": (plain(), df[["mallampati_ge3"]].to_numpy()),
        **{k: (m, X) for k, m in models.items()},
    }
    results = {}
    for key, (m, Xk) in candidates.items():
        P, auc_fold = evaluate.cv_predictions(m, Xk, y, n_repeats=N_REPEATS)
        r = evaluate.summarize(y, P)
        r["auc_fold"] = auc_fold
        r["curves"] = evaluate.mean_curves(y, P)
        r["family"] = "linear" if key in LINEAR else "non-linear" if key != "null" else "reference"
        results[LABELS[key]] = r
        print(f"{LABELS[key]:40s} AUC {auc_fold['mean']:.3f} ({auc_fold['lo']:.3f}-{auc_fold['hi']:.3f})  "
              f"AUPRC {r['curves']['auprc']:.3f}  slope {r['metrics']['cal_slope']['mean']:.2f}  "
              f"sens@15% {r['metrics']['sensitivity']['mean']:.2f}  flagged@15% {r['metrics']['flagged']['mean']:.2f}")
    m0 = egri_reference(df)
    print("EGRI >= 4 rule:", {k: round(v, 3) for k, v in m0.items() if isinstance(v, float)},
          "score AUC", round(m0["score_auc"]["auc"], 3))

    optimism = evaluate.optimism_corrected(models["lr"], X, y)
    optimism_v1 = evaluate.optimism_corrected(models["lr_v1"], X, y)
    optimism_unpen = evaluate.optimism_corrected(unpenalized(), X, y)
    for title, o in (("v2", optimism), ("v1", optimism_v1), ("unpenalized", optimism_unpen)):
        print(f"Optimism {title}:", {k: (round(v["apparent"], 3), round(v["corrected"], 3)) for k, v in o.items() if k != "n_boot"})

    print("Stability (bootstrap; this is the slow part)")
    stab = stability.run({LABELS["lr"]: (models["lr"], X), LABELS["lr_v1"]: (models["lr_v1"], X),
                          "Unpenalized logistic": (unpenalized(), X), LABELS["lasso"]: (models["lasso"], X),
                          LABELS["tree"]: (models["tree"], X), LABELS["rf"]: (models["rf"], X),
                          LABELS["hgb"]: (models["hgb"], X)}, X, y, n_boot=N_BOOT_STABILITY)

    Xt = df[thyroid.FEATURES + ["neck_circumference"]].to_numpy(dtype=float)
    neck = Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", ItemScaler(BINARY_IDX)),
                     ("lr", LogisticRegressionCV(Cs=10, cv=5, scoring="neg_log_loss", max_iter=2000))])
    neck_model = {"auc_fold": evaluate.fold_auc(neck, Xt, y, n_repeats=N_REPEATS)}
    print("+ neck circumference:", round(neck_model["auc_fold"]["mean"], 3))
    external = external_vitaldb(df)
    print("VitalDB model:", {k: v for k, v in external.items() if k != "model"})
    sample_size = evaluate.riley_sample_size(float(y.mean()), len(thyroid.FEATURES))

    final = clone(models["lr"]).fit(X, y)
    info = {
        "training_data": {"source": thyroid.SOURCE, "reference": 1, "sha256": thyroid.sha256(), "n": int(len(y)),
                          "events": int(y.sum()), "prevalence": float(y.mean()), "population": POPULATION},
        "primary": PRIMARY,
        "previous": PREVIOUS,
        "changes": CHANGES,
        "references": REFERENCES,
        "validation": {"method": METHOD,
                       "results": results, "dca_reference": evaluate.dca_reference(y), "egri_rule": m0,
                       "optimism": optimism, "optimism_v1": optimism_v1, "optimism_unpenalized": optimism_unpen,
                       "stability": stab, "thyroid_model": neck_model, "external_vitaldb": external,
                       "sample_size": sample_size},
        "coef_ci": coef_bootstrap(models["lr"], X, y, thyroid.FEATURES),
        "probast": {"tool": "PROBAST (Wolff et al., Ann Intern Med 2019)", "domains": PROBAST, "overall": PROBAST_OVERALL},
        "limitations": limitations(int(y.sum())),
    }
    model = run_vitaldb.export_lr(final, thyroid.FEATURES, info, name=MODEL_NAME)
    model["created"] = date.today().isoformat()
    model["effects"] = effects(model)
    model["submodels"] = submodels.pattern_submodels(X, y, thyroid.FEATURES, model["C"], scaler=item_scaler())
    model["validation"]["scenarios"] = scenarios(model)
    for s in model["validation"]["scenarios"]:
        print(f"  {s['scenario']:48s} v1 {s.get('v1', float('nan')) * 100:5.1f}%  v2 {s['v2'] * 100:5.1f}%")

    out = MODELS_DIR / MODEL_NAME
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.json").write_text(json.dumps(model, indent=1), encoding="utf-8")
    (out / "model_card.md").write_text(model_card(model), encoding="utf-8")
    write_teaching(X, y, model.get("C"))
    (MODELS_DIR / "ACTIVE").write_text(MODEL_NAME + "\n", encoding="utf-8")
    print(f"Exported {out} and set it as the active model")


if __name__ == "__main__":
    teaching_only() if "--teaching-only" in sys.argv else main()
