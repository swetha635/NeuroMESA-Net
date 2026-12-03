
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STANDARD_COLUMNS = [
    "subject_id", "cohort", "site", "scanner_manufacturer", "diagnosis",
    "mri_path", "pet_path", "pet_tracer", "baseline_date",
]

MANUFACTURER_MAP = {
    "SIEMENS": "Siemens", "GE MEDICAL SYSTEMS": "GE", "GE": "GE",
    "PHILIPS MEDICAL SYSTEMS": "Philips", "PHILIPS": "Philips", "PHILIPS HEALTHCARE": "Philips",
}


def _norm_manufacturer(value) -> str:
    if pd.isna(value):
        return "Unknown"
    key = str(value).strip().upper()
    for k, v in MANUFACTURER_MAP.items():
        if key.startswith(k):
            return v
    return str(value).strip()


def _sex_to_numeric(series: pd.Series) -> pd.Series:
    mapping = {"M": 1, "MALE": 1, "1": 1, "F": 0, "FEMALE": 0, "2": 0, "0": 0}
    return series.astype(str).str.upper().map(mapping).astype(float)


# ---------------------------------------------------------------------------
# ADNI
# ---------------------------------------------------------------------------
def harmonise_adni_label(dx: str) -> str | None:
    """Map ADNIMERGE baseline diagnosis (DX_bl) to CN / MCI / AD."""
    if pd.isna(dx):
        return None
    dx = str(dx).strip().upper()
    if dx in {"CN", "SMC", "NL"}:
        return "CN"
    if dx in {"EMCI", "LMCI", "MCI"}:
        return "MCI"
    if dx in {"AD", "DEMENTIA"}:
        return "AD"
    return None


def load_adni(adnimerge_csv: str | Path, csf_csv: str | Path | None, image_index_csv: str | Path) -> pd.DataFrame:
    """Build the ADNI baseline participant table.

    adnimerge_csv   : ADNIMERGE.csv (LONI)
    csf_csv         : optional CSF table with RID, ABETA42, TAU, PTAU (UPENN batches merged)
    image_index_csv : table with RID, mri_path, pet_path, pet_tracer, manufacturer produced
                      after image preprocessing (one row per participant, baseline images)
    """
    df = pd.read_csv(adnimerge_csv, low_memory=False)
    bl = df[df["VISCODE"].astype(str).str.lower() == "bl"].copy()
    out = pd.DataFrame({
        "subject_id": "ADNI_" + bl["RID"].astype(str),
        "rid": bl["RID"].values,
        "cohort": "ADNI",
        "site": "ADNI_" + bl["SITE"].astype(str),
        "diagnosis": bl["DX_bl"].map(harmonise_adni_label),
        "baseline_date": pd.to_datetime(bl["EXAMDATE"], errors="coerce"),
        "age": bl["AGE"].astype(float),
        "sex": _sex_to_numeric(bl["PTGENDER"]),
        "education_years": bl["PTEDUCAT"].astype(float),
        "apoe4_count": bl["APOE4"].astype(float),
        "mmse": bl["MMSE_bl"].astype(float) if "MMSE_bl" in bl else bl["MMSE"].astype(float),
        "moca": bl["MOCA_bl"].astype(float) if "MOCA_bl" in bl else bl.get("MOCA", np.nan),
        "cdr_sb": bl["CDRSB_bl"].astype(float) if "CDRSB_bl" in bl else bl["CDRSB"].astype(float),
        "hippocampal_volume": bl.get("Hippocampus_bl", bl.get("Hippocampus")),
        "ventricular_volume": bl.get("Ventricles_bl", bl.get("Ventricles")),
        "meta_roi_suvr": bl.get("FDG_bl", bl.get("FDG")),
        "mds_updrs_iii": np.nan,
        "hoehn_yahr_baseline": np.nan,
        "csf_asyn": np.nan,
        "striatal_binding_ratio": np.nan,
    })
    if csf_csv is not None and Path(csf_csv).exists():
        csf = pd.read_csv(csf_csv)
        csf = csf.sort_values(["RID"]).groupby("RID").first().reset_index()
        csf = csf.rename(columns={"ABETA42": "csf_abeta42", "ABETA": "csf_abeta42", "TAU": "csf_ttau", "PTAU": "csf_ptau"})
        out = out.merge(csf[["RID"] + [c for c in ["csf_abeta42", "csf_ttau", "csf_ptau"] if c in csf]],
                        left_on="rid", right_on="RID", how="left").drop(columns=["RID"])
    for c in ["csf_abeta42", "csf_ttau", "csf_ptau"]:
        if c not in out:
            out[c] = np.nan
        out[c] = pd.to_numeric(out[c].astype(str).str.replace("<|>", "", regex=True), errors="coerce")
    out = _attach_images(out, image_index_csv, key="rid")
    return out.dropna(subset=["diagnosis"]).drop(columns=["rid"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# PPMI
# ---------------------------------------------------------------------------
def harmonise_ppmi_label(cohort_code) -> str | None:
    """PPMI COHORT: 1 = PD, 2 = healthy control. Other cohorts (SWEDD, prodromal) are excluded."""
    if pd.isna(cohort_code):
        return None
    code = str(cohort_code).strip().upper()
    if code in {"1", "PD", "PARKINSON'S DISEASE"}:
        return "PD"
    if code in {"2", "HC", "HEALTHY CONTROL"}:
        return "CN"
    return None


def load_ppmi(status_csv: str | Path, updrs3_csv: str | Path, moca_csv: str | Path,
              biospecimen_csv: str | Path | None, demographics_csv: str | Path,
              image_index_csv: str | Path) -> pd.DataFrame:
    """Build the PPMI baseline participant table (PD and healthy controls)."""
    st = pd.read_csv(status_csv)
    st["diagnosis"] = st["COHORT"].map(harmonise_ppmi_label)
    st = st.dropna(subset=["diagnosis"])
    demo = pd.read_csv(demographics_csv)
    u3 = pd.read_csv(updrs3_csv)
    u3_bl = u3[u3["EVENT_ID"] == "BL"]
    if "PDSTATE" in u3_bl:  # medication-OFF or untreated assessment
        u3_bl = u3_bl[u3_bl["PDSTATE"].fillna("OFF").astype(str).str.upper().isin(["OFF", ""])]
    u3_bl = u3_bl.groupby("PATNO").agg(mds_updrs_iii=("NP3TOT", "first"), hoehn_yahr_baseline=("NHY", "first")).reset_index()
    moca = pd.read_csv(moca_csv)
    moca_bl = moca[moca["EVENT_ID"].isin(["SC", "BL"])].groupby("PATNO")["MCATOT"].first().rename("moca").reset_index()
    df = st[["PATNO", "diagnosis", "ENROLL_DATE", "SITE" if "SITE" in st else "PATNO"]].copy()
    df = df.merge(demo, on="PATNO", how="left").merge(u3_bl, on="PATNO", how="left").merge(moca_bl, on="PATNO", how="left")
    out = pd.DataFrame({
        "subject_id": "PPMI_" + df["PATNO"].astype(str),
        "patno": df["PATNO"].values,
        "cohort": "PPMI",
        "site": "PPMI_" + (df["SITE"].astype(str) if "SITE" in df else "0"),
        "diagnosis": df["diagnosis"],
        "baseline_date": pd.to_datetime(df["ENROLL_DATE"], errors="coerce"),
        "age": df.get("AGE_AT_VISIT", df.get("AGE")).astype(float),
        "sex": _sex_to_numeric(df.get("SEX", df.get("GENDER"))),
        "education_years": df.get("EDUCYRS", np.nan),
        "apoe4_count": df.get("APOE4", np.nan),
        "mds_updrs_iii": df["mds_updrs_iii"].astype(float),
        "hoehn_yahr_baseline": df["hoehn_yahr_baseline"].astype(float),
        "moca": df["moca"].astype(float),
        "mmse": np.nan,
        "cdr_sb": np.nan,
        "hippocampal_volume": np.nan,
        "ventricular_volume": np.nan,
        "meta_roi_suvr": np.nan,
    })
    if biospecimen_csv is not None and Path(biospecimen_csv).exists():
        bio = pd.read_csv(biospecimen_csv, low_memory=False)
        bio = bio[bio["CLINICAL_EVENT"].isin(["BL", "SC"])]
        tests = {"ABeta 1-42": "csf_abeta42", "tTau": "csf_ttau", "pTau": "csf_ptau", "CSF Alpha-synuclein": "csf_asyn"}
        bio = bio[bio["TESTNAME"].isin(tests)]
        bio["TESTVALUE"] = pd.to_numeric(bio["TESTVALUE"].astype(str).str.replace("<|>", "", regex=True), errors="coerce")
        wide = bio.pivot_table(index="PATNO", columns="TESTNAME", values="TESTVALUE", aggfunc="first").rename(columns=tests)
        out = out.merge(wide.reset_index(), left_on="patno", right_on="PATNO", how="left").drop(columns=["PATNO"])
    for c in ["csf_abeta42", "csf_ttau", "csf_ptau", "csf_asyn"]:
        if c not in out:
            out[c] = np.nan
    out["striatal_binding_ratio"] = np.nan  # filled from DaTscan SBR table if provided in the image index
    out = _attach_images(out, image_index_csv, key="patno")
    return out.drop(columns=["patno"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# OASIS-3
# ---------------------------------------------------------------------------
def harmonise_oasis_label(cdr: float, dx_text: str | None) -> str | None:
    """CN: CDR = 0; MCI: CDR = 0.5 without dementia diagnosis; AD: CDR >= 0.5 with AD dementia diagnosis."""
    if pd.isna(cdr):
        return None
    dx = "" if dx_text is None or pd.isna(dx_text) else str(dx_text).lower()
    is_ad = ("ad dem" in dx) or ("alzheimer" in dx and "dementia" in dx)
    if cdr == 0 and ("cognitively normal" in dx or dx == ""):
        return "CN"
    if cdr >= 0.5 and is_ad:
        return "AD"
    if cdr == 0.5 and "dementia" not in dx:
        return "MCI"
    return None


def load_oasis3(clinical_csv: str | Path, demographics_csv: str | Path, image_index_csv: str | Path) -> pd.DataFrame:
    """Build the OASIS-3 baseline table (external validation only; no PD class)."""
    clin = pd.read_csv(clinical_csv)
    clin = clin.sort_values(["OASISID", "days_to_visit"]).groupby("OASISID").first().reset_index()
    demo = pd.read_csv(demographics_csv)
    df = clin.merge(demo, on="OASISID", how="left")
    out = pd.DataFrame({
        "subject_id": "OASIS3_" + df["OASISID"].astype(str),
        "oasisid": df["OASISID"].values,
        "cohort": "OASIS3",
        "site": "OASIS3_WUSTL",
        "diagnosis": [harmonise_oasis_label(c, d) for c, d in zip(df["CDRTOT"], df.get("dx1"))],
        "baseline_date": pd.NaT,
        "age": df.get("AgeatEntry", df.get("age at visit")).astype(float),
        "sex": _sex_to_numeric(df["GENDER"]),
        "education_years": df.get("EDUC", np.nan),
        "apoe4_count": df.get("APOE", np.nan).map(lambda a: float(str(int(a)).count("4")) if not pd.isna(a) else np.nan)
        if "APOE" in df else np.nan,
        "mmse": df.get("MMSE", np.nan),
        "cdr_sb": df.get("CDRSUM", np.nan),
        "moca": np.nan, "mds_updrs_iii": np.nan, "hoehn_yahr_baseline": np.nan,
        "csf_abeta42": np.nan, "csf_ttau": np.nan, "csf_ptau": np.nan, "csf_asyn": np.nan,
        "hippocampal_volume": np.nan, "ventricular_volume": np.nan, "meta_roi_suvr": np.nan,
        "striatal_binding_ratio": np.nan,
    })
    out = _attach_images(out, image_index_csv, key="oasisid")
    return out.dropna(subset=["diagnosis"]).drop(columns=["oasisid"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
def _attach_images(table: pd.DataFrame, image_index_csv: str | Path, key: str) -> pd.DataFrame:
    """Join preprocessed image paths, tracer, scanner and image-derived measures."""
    idx = pd.read_csv(image_index_csv)
    idx = idx.rename(columns={idx.columns[0]: key}) if key not in idx else idx
    keep = [key, "mri_path", "brain_mask_path", "pet_path", "pet_tracer", "manufacturer"] + [
        c for c in ["hippocampal_volume", "ventricular_volume", "meta_roi_suvr", "striatal_binding_ratio"] if c in idx]
    idx = idx[[c for c in keep if c in idx]]
    merged = table.merge(idx, on=key, how="left", suffixes=("", "_img"))
    for c in ["hippocampal_volume", "ventricular_volume", "meta_roi_suvr", "striatal_binding_ratio"]:
        if f"{c}_img" in merged:
            merged[c] = merged[c].fillna(merged[f"{c}_img"])
            merged = merged.drop(columns=[f"{c}_img"])
    merged["scanner_manufacturer"] = merged.get("manufacturer", pd.Series(index=merged.index, dtype=object)).map(_norm_manufacturer)
    merged = merged.drop(columns=[c for c in ["manufacturer"] if c in merged])
    for c in ["mri_path", "pet_path", "pet_tracer"]:
        if c not in merged:
            merged[c] = np.nan
    return merged


def apply_inclusion_criteria(df: pd.DataFrame, qc_failed_ids: set[str] | None = None,
                             min_age: float = 50.0) -> pd.DataFrame:
    """Common inclusion: T1 MRI present and passed QC, a harmonised label, age >= min_age.
    Exclusion: other neurological diagnoses are removed upstream by the label maps."""
    qc_failed_ids = qc_failed_ids or set()
    keep = df["mri_path"].notna() & df["diagnosis"].notna() & (df["age"] >= min_age)
    keep &= ~df["subject_id"].isin(qc_failed_ids)
    return df[keep].reset_index(drop=True)


def cohort_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Participants per class and key demographics per cohort."""
    rows = []
    for cohort, g in df.groupby("cohort"):
        row = {"cohort": cohort}
        for c in ["CN", "MCI", "AD", "PD"]:
            row[f"{c}_n"] = int((g["diagnosis"] == c).sum())
        row["total_n"] = len(g)
        row["age_mean"], row["age_sd"] = g["age"].mean(), g["age"].std()
        row["female_pct"] = 100.0 * (g["sex"] == 0).mean()
        score = g["mmse"] if g["mmse"].notna().any() else g["moca"]
        row["score_mean"], row["score_sd"] = score.mean(), score.std()
        rows.append(row)
    return pd.DataFrame(rows)
