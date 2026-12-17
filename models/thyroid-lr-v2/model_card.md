# Model card — thyroid-lr-v2

Created: 2026-12-17 · ridge logistic regression (L2, C=0.359; yes/no signs on their 0/1 scale, continuous predictors / 2 SD) · protocol: SPEC §11, amended in §12

## Changes from version 1
- Yes/no signs are no longer standardized before the ridge penalty: they stay on their 0/1 scale, continuous predictors are divided by 2 SD [4]. In v1 a rare sign (history of difficult intubation: 6 patients) got a very large weight (OR 8.5 for yes vs no).
- In the app a 'Questionable' history of difficult intubation counts half of 'Definite', as in El-Ganzouri (1 point vs 2): the dataset records only yes/no, so the half weight is an assumption, stated on the page.
- Added to the comparison: lasso, decision tree, random forest, kernel SVM, the El-Ganzouri score rebuilt from the items (0-12), averaged ROC and precision-recall curves, and prediction stability [3].
- A definite history of difficult intubation triggers a clinical alert outside the model ('prepare plan B' whatever the risk): the data are too few to weigh it.
- These changes were decided after seeing v1 in use (not pre-specified): v2 is a protocol amendment (SPEC §12).

## Data
- Published thyroid-surgery cohort [1], sha256 `1aed45c4f78f…`.
- 500 adults scheduled for thyroidectomy; 48 with Cormack 3–4 (9.6%), conventional curved blade.
- Patients with an expected difficult intubation excluded by protocol.
- Predictors: Mallampati III–IV, Mouth opening < 4 cm, Thyromental distance, Neck movement ≤ 90°, Cannot protrude the jaw, History of difficult intubation, BMI.

## Internal validation (stratified 5-fold CV × 20 repeats)
AUC computed within each fold; mean and 2.5–97.5% range across repeats (variability, not a CI). AUPRC: area under the precision-recall curve (no model = prevalence).

| Model | AUC per fold | AUPRC | Brier | Calibr. slope | Sens. @15% | Spec. @15% | Flagged @15% |
|---|---|---|---|---|---|---|---|
| No model (prevalence) | 0.500 (0.500–0.500) | 0.094 | 0.087 (0.087–0.087) | 0.834 (0.834–0.834) | 0.0% (0.0%–0.0%) | 100.0% (100.0%–100.0%) | 0.0% (0.0%–0.0%) |
| El-Ganzouri ≥ 4 (recalibrated) | 0.597 (0.593–0.599) | 0.136 | 0.084 (0.084–0.085) | 1.060 (0.910–1.143) | 27.1% (27.1%–27.1%) | 92.3% (92.3%–92.3%) | 9.6% (9.6%–9.6%) |
| El-Ganzouri score 0–12 (recalibrated) | 0.692 (0.687–0.696) | 0.248 | 0.081 (0.081–0.082) | 0.959 (0.892–0.991) | 39.6% (39.6%–39.6%) | 87.4% (87.4%–87.4%) | 15.2% (15.2%–15.2%) |
| Mallampati ≥ III only | 0.635 (0.632–0.638) | 0.155 | 0.083 (0.082–0.084) | 1.064 (0.983–1.128) | 37.5% (37.5%–37.5%) | 89.6% (89.6%–89.6%) | 13.0% (13.0%–13.0%) |
| Ridge logistic v2 (L2, signs 0/1) | 0.735 (0.711–0.747) | 0.285 | 0.079 (0.078–0.082) | 0.979 (0.656–1.129) | 37.5% (33.3%–41.7%) | 87.3% (85.8%–88.6%) | 15.1% (13.5%–16.6%) |
| Ridge logistic v1 (L2, standardized) | 0.738 (0.715–0.749) | 0.308 | 0.078 (0.077–0.081) | 1.119 (0.923–1.231) | 35.3% (32.2%–39.7%) | 89.0% (87.6%–89.8%) | 13.4% (12.4%–14.6%) |
| Lasso logistic (L1) | 0.731 (0.708–0.742) | 0.282 | 0.080 (0.077–0.083) | 0.868 (0.557–1.009) | 36.7% (31.2%–42.8%) | 87.3% (85.7%–88.7%) | 15.0% (13.4%–16.4%) |
| Decision tree (depth 3) | 0.677 (0.638–0.710) | 0.183 | 0.085 (0.082–0.087) | 0.321 (0.084–0.583) | 38.9% (31.2%–44.8%) | 81.0% (75.1%–86.0%) | 20.9% (15.9%–26.8%) |
| Random forest | 0.717 (0.699–0.733) | 0.228 | 0.082 (0.081–0.083) | 0.994 (0.899–1.086) | 43.2% (37.4%–52.2%) | 82.0% (80.4%–83.6%) | 20.4% (18.8%–22.1%) |
| Gradient boosting | 0.676 (0.647–0.713) | 0.207 | 0.087 (0.084–0.092) | 0.458 (0.367–0.553) | 39.4% (32.2%–45.9%) | 83.0% (80.7%–85.2%) | 19.1% (17.2%–21.7%) |
| SVM, RBF kernel | 0.525 (0.461–0.577) | 0.170 | 0.087 (0.084–0.092) | 0.802 (-0.563–1.932) | 7.8% (2.1%–12.5%) | 98.0% (96.3%–99.1%) | 2.6% (1.4%–4.5%) |
| Neural network (MLP 8) | 0.687 (0.665–0.706) | 0.273 | 0.081 (0.079–0.083) | 0.779 (0.651–0.870) | 40.5% (34.3%–45.8%) | 86.0% (84.3%–87.6%) | 16.6% (14.8%–18.3%) |

**El-Ganzouri [2] ≥ 4 as a fixed rule (M0)**: AUC 0.597, sensitivity 27.1%, specificity 92.3%, PPV 27.1%, flagged 9.6%.
**El-Ganzouri score 0–12, rebuilt from the items, untrained**: AUC 0.693 (0.608–0.769); agrees with the dataset's own ≥ 4 in 97.2% of patients.

## Optimism (Harrell's bootstrap)

| Model | AUC apparent | AUC corrected | Calibr. slope corrected |
|---|---|---|---|
| Ridge v2 (primary) | 0.769 | 0.746 | 1.180 |
| Ridge v1 | 0.767 | 0.745 | 1.189 |
| Unpenalized logistic | 0.766 | 0.740 | 0.825 |

## Odds ratios of the primary model (bootstrap 95% interval)

- Mallampati III–IV (yes vs no): OR 2.42 (1.28–6.10)
- Mouth opening < 4 cm (yes vs no): OR 1.77 (0.82–4.36)
- Thyromental distance (1 cm): OR 0.85 (0.69–0.96)
- Neck movement ≤ 90° (yes vs no): OR 1.09 (0.49–2.18)
- Cannot protrude the jaw (yes vs no): OR 0.69 (0.00–1.02)
- History of difficult intubation (yes vs no): OR 2.02 (1.21–1876.20)
- BMI (5 kg/m²): OR 1.60 (1.33–2.52)

## Prediction stability [3] (200 bootstrap models per method)
MAPE: mean absolute change of a patient's risk if the model were developed on another sample. Flip: share of bootstrap models that move the patient across the 15% threshold.

| Method | MAPE (pp) | MAPE p90 (pp) | Mean flip | Patients flipping > 20% |
|---|---|---|---|---|
| Ridge logistic v2 (L2, signs 0/1) | 2.7 | 6.0 | 6.6% | 12.8% |
| Ridge logistic v1 (L2, standardized) | 2.4 | 5.4 | 6.3% | 12.8% |
| Unpenalized logistic | 2.5 | 6.2 | 6.3% | 12.2% |
| Lasso logistic (L1) | 2.5 | 6.2 | 6.4% | 13.4% |
| Decision tree (depth 3) | 5.6 | 11.3 | 19.3% | 34.8% |
| Random forest | 2.5 | 4.4 | 9.8% | 19.4% |
| Gradient boosting | 5.0 | 11.7 | 11.8% | 24.8% |

## One sign at a time (reference patient)

| Patient | v1 | v2 |
|---|---|---|
| No risk sign (TMD 7.5 cm, BMI 25) | 7.0% | 7.0% |
| + Mallampati III–IV | 15.2% | 15.4% |
| + mouth opening < 4 cm | 12.0% | 11.8% |
| + neck movement ≤ 90° | 7.9% | 7.6% |
| + cannot protrude the jaw | 3.8% | 4.9% |
| + history of difficult intubation | 38.8% | 13.2% |
| + TMD 5.5 cm | 8.8% | 9.5% |
| + BMI 35 | 14.3% | 16.2% |
| + Mallampati III–IV and history | 60.3% | 26.9% |
| + Mallampati, mouth < 4 cm, TMD 5.5 cm, BMI 35 | 48.2% | 53.4% |

## Secondary analyses
- **+ neck circumference** (thyroid-only model): AUC per fold 0.762 (0.746–0.774).
- **VitalDB model on these patients**: AUC 0.635 (0.560–0.712); mean predicted risk 2.3% vs 9.6% observed.
- **Minimum sample size (Riley 2020)** with 7 predictors: 861 patients (83 events); available 500 (48).

## Risk of bias (PROBAST)

| Domain | Risk of bias | Why | Applicability (concern) | Why |
|---|---|---|---|---|
| 1. Participants | high | Patients with an expected difficult intubation were excluded by protocol: the most obvious cases are missing, and the ability of the predictors to discriminate is distorted (spectrum bias). | high | Thyroid surgery only (77% women, a quarter with a large goitre), one centre. |
| 2. Predictors | low | Measured at the anaesthesia visit, before intubation, with standard definitions. | low | Almost all the El-Ganzouri items, the same as in the app's form. |
| 3. Outcome | unclear | Cormack with a conventional curved blade, standard definition; the intubating clinician probably knows the pre-operative assessment (not blinded). | low | Exactly the project's outcome (direct laryngoscopy, Cormack 3–4). |
| 4. Analysis | high | 48 events for 7 predictors (about 7 per predictor), below Riley's sample size; Mallampati, neck and history arrive already cut into yes/no; v2 changes decided after seeing v1. In favour: predictors fixed in advance, no missing values, penalization, calibration, optimism and stability measured. | — | — |
| **Overall** | **high** | | **high** | |

## Limitations
- 48 events: estimates still unstable; sample size below Riley's criteria.
- Thyroid surgery only, one centre; patients with an expected difficult intubation excluded.
- Mallampati, neck movement and history of difficult intubation available only as yes/no.
- Version 2 changes were decided after seeing version 1 (protocol amendment, SPEC §12).
- Overall risk of bias high (PROBAST). Not externally validated. **Do not use for clinical decisions.**

## References
1. De Cassai A, Papaccio F, Betteto G, Schiavolin C, Iacobone M, Carron M. Prediction of difficult tracheal intubations in thyroid surgery. Predictive value of neck circumference to thyromental distance ratio. PLoS ONE 2019;14(2):e0212976. doi:10.1371/journal.pone.0212976 (data: S1 Database, CC-BY 4.0)
2. El-Ganzouri AR, McCarthy RJ, Tuman KJ, Tanck EN, Ivankovich AD. Preoperative airway assessment: predictive value of a multivariate risk index. Anesth Analg 1996;82:1197-204.
3. Riley RD, Collins GS. Stability of clinical prediction models developed using statistical or machine learning methods. Biom J 2023;65:e2200302.
4. Gelman A. Scaling regression inputs by dividing by two standard deviations. Stat Med 2008;27:2865-73.
