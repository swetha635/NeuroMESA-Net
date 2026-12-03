
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neuromesa.data import (apply_inclusion_criteria, attach_endpoints, cache_volume, cohort_summary, load_adni,
                            load_oasis3, load_ppmi, preprocess_functional, preprocess_t1)
from neuromesa.data.preprocessing import REFERENCE_REGION
from neuromesa.utils import ensure_dir, get_logger, load_config


def adni_visits(adnimerge_csv: str) -> pd.DataFrame:
    df = pd.read_csv(adnimerge_csv, low_memory=False)
    dx = df["DX"].astype(str).str.upper().map({"CN": "CN", "MCI": "MCI", "DEMENTIA": "AD"})
    return pd.DataFrame({"subject_id": "ADNI_" + df["RID"].astype(str), "months": pd.to_numeric(df["M"], errors="coerce"),
                         "diagnosis": dx}).dropna()


def ppmi_visits(updrs3_csv: str, status_csv: str) -> pd.DataFrame:
    u = pd.read_csv(updrs3_csv)
    if "PDSTATE" in u:
        u = u[u["PDSTATE"].fillna("OFF").astype(str).str.upper().isin(["OFF", ""])]
    u["INFODT"] = pd.to_datetime(u["INFODT"], errors="coerce")
    base = u[u["EVENT_ID"] == "BL"].groupby("PATNO")["INFODT"].first()
    u = u.join(base.rename("BLDT"), on="PATNO")
    u["months"] = (u["INFODT"] - u["BLDT"]).dt.days / 30.44
    return pd.DataFrame({"subject_id": "PPMI_" + u["PATNO"].astype(str), "months": u["months"],
                         "hoehn_yahr": pd.to_numeric(u["NHY"], errors="coerce")}).dropna()


def cache_images(df: pd.DataFrame, cfg: dict, masks_dir: Path, logger) -> pd.DataFrame:
    out_dir = ensure_dir(cfg["data"]["processed_dir"])
    shape, mm = tuple(cfg["data"]["image_shape"]), cfg["data"]["voxel_size_mm"]
    mri_npy, pet_npy = [], []
    for _, r in df.iterrows():
        sid = r["subject_id"]
        try:
            vol = preprocess_t1(r["mri_path"], shape, mm, r.get("brain_mask_path") if "brain_mask_path" in r else None)
            mri_npy.append(cache_volume(vol, out_dir / f"{sid}_mri.npy"))
        except Exception as exc:  # noqa: BLE001 - log and drop the participant (fails inclusion)
            logger.warning(f"{sid}: MRI failed ({exc})")
            mri_npy.append(np.nan)
        if isinstance(r.get("pet_path"), str) and r["pet_path"]:
            tracer = str(r["pet_tracer"]).upper()
            ref = masks_dir / f"{REFERENCE_REGION.get(tracer, 'cerebellar_grey')}.nii.gz"
            try:
                vol = preprocess_functional(r["pet_path"], tracer, ref, shape, mm)
                pet_npy.append(cache_volume(vol, out_dir / f"{sid}_pet.npy"))
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"{sid}: PET/SPECT failed ({exc})")
                pet_npy.append(np.nan)
        else:
            pet_npy.append(np.nan)
    df = df.copy()
    df["mri_npy"], df["pet_npy"] = mri_npy, pet_npy
    return df[df["mri_npy"].notna()].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    for a in ["adni-merge", "adni-csf", "adni-images", "ppmi-status", "ppmi-updrs3", "ppmi-moca", "ppmi-bio",
              "ppmi-demo", "ppmi-images", "oasis-clinical", "oasis-demo", "oasis-images", "qc-failed"]:
        ap.add_argument(f"--{a}", default=None)
    ap.add_argument("--reference-masks", default="data/raw/atlas")
    ap.add_argument("--skip-images", action="store_true", help="reuse cached .npy volumes")
    args = ap.parse_args()
    cfg = load_config(args.config)
    logger = get_logger(log_file=Path(cfg["output_dir"]) / "logs" / "prepare_cohorts.log")
    qc = set(pd.read_csv(args.qc_failed)["subject_id"]) if args.qc_failed else set()

    adni = load_adni(args.adni_merge, args.adni_csf, args.adni_images)
    ppmi = load_ppmi(args.ppmi_status, args.ppmi_updrs3, args.ppmi_moca, args.ppmi_bio, args.ppmi_demo, args.ppmi_images)
    dev = apply_inclusion_criteria(pd.concat([adni, ppmi], ignore_index=True), qc)
    visits = pd.concat([adni_visits(args.adni_merge), ppmi_visits(args.ppmi_updrs3, args.ppmi_status)], ignore_index=True)
    dev = attach_endpoints(dev, visits, cfg["progression"]["endpoints"])

    ext = None
    if args.oasis_clinical:
        ext = apply_inclusion_criteria(load_oasis3(args.oasis_clinical, args.oasis_demo, args.oasis_images), qc)
        for ep in cfg["progression"]["endpoints"]:
            ext[f"{ep}_at_risk"], ext[f"{ep}_reverter"] = False, False

    if not args.skip_images:
        dev = cache_images(dev, cfg, Path(args.reference_masks), logger)
        if ext is not None:
            ext = cache_images(ext, cfg, Path(args.reference_masks), logger)
    else:
        pdir = Path(cfg["data"]["processed_dir"])
        for d in [dev] + ([ext] if ext is not None else []):
            d["mri_npy"] = [str(pdir / f"{s}_mri.npy") if (pdir / f"{s}_mri.npy").exists() else np.nan for s in d.subject_id]
            d["pet_npy"] = [str(pdir / f"{s}_pet.npy") if (pdir / f"{s}_pet.npy").exists() else np.nan for s in d.subject_id]

    mdir = ensure_dir(cfg["data"]["manifest_dir"])
    dev.to_csv(mdir / "development.csv", index=False)
    summary = [cohort_summary(dev)]
    if ext is not None:
        ext.to_csv(mdir / "external_OASIS3.csv", index=False)
        summary.append(cohort_summary(ext))
    pd.concat(summary).to_csv(mdir / "cohort_summary.csv", index=False)
    from neuromesa.data import endpoint_summary
    pd.DataFrame([endpoint_summary(dev, ep) for ep in cfg["progression"]["endpoints"]]).to_csv(
        mdir / "endpoint_summary.csv", index=False)
    logger.info(f"development participants: {len(dev)}; external: {0 if ext is None else len(ext)}")


if __name__ == "__main__":
    main()
