"""
Published thyroid-surgery cohort [1] (CC-BY 4.0): 500 adults scheduled for thyroidectomy; patients with an
expected difficult intubation excluded. Outcome: Cormack-Lehane 3-4 with a conventional curved blade (SPEC §11).

Sex is coded M = 0, so 1 = female. PROGNAT = 1 means the patient cannot protrude the jaw.

[1] REFERENCE (app/inference.py: THYROID_REFERENCE).
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from app.inference import THYROID_REFERENCE

URL = "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.pone.0212976.s004"
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "external" / "thyroid2019" / "S1_Database.xlsx"
SOURCE = "Published thyroid-surgery cohort"
REFERENCE = THYROID_REFERENCE

FEATURES = ["mallampati_ge3", "mouth_lt4", "dtm", "neck_limited", "no_prognath", "history_difficult", "bmi"]
BINARY = ["mallampati_ge3", "mouth_lt4", "neck_limited", "no_prognath", "history_difficult"]
# odds ratios of continuous predictors are reported per a clinically readable step
UNITS = {"dtm": (1.0, "1 cm"), "bmi": (5.0, "5 kg/m²")}

COLUMNS = {  # original header (whitespace-normalized) -> our name
    "MALLAMP (<3=0)": "mallampati_ge3",
    "AP MOUTH (<4=1)": "mouth_lt4",
    "TMD": "dtm",
    "NECK MOV (>90=0)": "neck_limited",
    "PROGNAT (NO=0)": "no_prognath",
    "PAST DI (NO=0)": "history_difficult",
    "BMI": "bmi",
    "WEIGHT": "weight",
    "AGE": "age",
    "GOITER CIRC.": "neck_circumference",
    "El-GANZURI (<4=0)": "egri_ge4",
    "CORMACK (<3=0)": "difficult",
}


def download(path: Path = DEFAULT_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    return path


def sha256(path: Path = DEFAULT_PATH) -> str:
    return hashlib.sha256(download(path).read_bytes()).hexdigest()


def egri_score(df: pd.DataFrame) -> pd.Series:
    """
    El-Ganzouri score (0-12) rebuilt from the items in the dataset. Approximations: Mallampati, neck movement and
    history exist only as yes/no, so Mallampati II scores 0 instead of 1, limited neck scores 1 (80-90°, the
    lower grade) and a history scores 2 ("definite"). Agrees with the dataset's own EGRI >= 4 in 486/500.
    """
    tmd = np.where(df["dtm"] < 6, 2, np.where(df["dtm"] <= 6.5, 1, 0))
    weight = np.where(df["weight"] > 110, 2, np.where(df["weight"] >= 90, 1, 0))
    return (df["mouth_lt4"] + tmd + 2 * df["mallampati_ge3"] + df["neck_limited"] + df["no_prognath"]
            + weight + 2 * df["history_difficult"]).astype(float)


def load(path: Path = DEFAULT_PATH) -> pd.DataFrame:
    raw = pd.read_excel(download(path))
    raw.columns = [" ".join(str(c).split()) for c in raw.columns]
    df = raw[list(COLUMNS)].rename(columns=COLUMNS).astype(float)
    df["sex_male"] = 1.0 - raw["SEX (M=O)"].astype(float)
    df["difficult"] = df["difficult"].astype(int)
    df["egri_score"] = egri_score(df)
    return df
