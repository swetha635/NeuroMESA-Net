# NeuroMESA-Net

**Neurodegenerative Multimodal Explainable Survival-Aware Attention Network** for joint four-class
diagnosis (CN / MCI / AD / PD) and censoring-aware progression prediction (CN → MCI, MCI → AD,
early PD → advanced PD) from structural MRI, PET / DaTscan SPECT, clinical variables, fluid and
image-derived biomarkers and cognitive scores.

```
MRI ──► 3D ResNet-18 ─┐
PET/SPECT ► 3D ResNet-18 ┤                    ┌─ spatial attention (imaging tokens)
Clinical ─► MLP ───────┤► alignment (W_p, L2) ─┼─ channel attention            ─► αS + βC + γX ─► + modality-type
Biomarker ► MLP ───────┤   + missing tokens    └─ cross-modal attention              (softmax θ)      embedding
Cognitive ► MLP ───────┘                                                                                 │
                                                       transformer encoder (6 layers, 8 heads, d = 512) ◄┘
                                                                     │ pooled over available tokens
                                                    ┌────────────────┴────────────────┐
                                           diagnosis head (softmax)          Cox head (one risk per endpoint)
```

Objective: `L = λ1·CE + λ2·Cox partial likelihood + λ3·‖W‖²` with λ = (1.0, 0.5, 1e-4).
Explanations (SHAP, Grad-CAM, attention) are computed post hoc and do not change predictions.

---

## 1. Installation

```bash
git clone https://github.com/chenchuswetha/NeuroMESA-Net.git
cd NeuroMESA-Net
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q            # software tests on random tensors (no real data needed)
```

Tested with Python 3.10–3.12 and PyTorch ≥ 2.1. Training was designed for one NVIDIA A100 (40 GB).

## 2. Data access

The data are not redistributed. Register with each provider and accept its data use agreement
(links are also listed in `requirements.txt`):

| Cohort | Role | Access |
|---|---|---|
| ADNI | development | https://adni.loni.usc.edu/data-samples/adni-data/ |
| PPMI | development | https://www.ppmi-info.org/access-data-specimens/download-data |
| OASIS-3 | external validation only | https://sites.wustl.edu/oasisbrains/home/access/ |

Place the downloads under `data/raw/ADNI`, `data/raw/PPMI`, `data/raw/OASIS3`.

## 3. Image preprocessing (outside Python)

1. Skull stripping (HD-BET) and N4 bias-field correction (ANTs) of T1-weighted MRI.
2. Affine registration of T1 and co-registered PET / SPECT to MNI152 (ANTs).
3. FreeSurfer 7 for hippocampal and ventricular volumes; tracer-specific SUVR summary measures.
4. Reference-region masks in MNI space saved as `data/raw/atlas/cerebellar_grey.nii.gz` and
   `data/raw/atlas/occipital_cortex.nii.gz`.
5. For each cohort an `image_index.csv` with columns
   `<id>, mri_path, brain_mask_path, pet_path, pet_tracer, manufacturer` (+ optional image-derived measures).

`scripts/prepare_cohorts.py` then resamples to 1.5 mm, crops/pads to 128³, z-scores T1 inside the
brain mask, converts PET/SPECT to SUVR and caches `.npy` volumes in `data/processed/`.

## 4. Running the experiments

```bash
python scripts/prepare_cohorts.py --config configs/default.yaml  [raw table paths, see --help]
bash scripts/run_all.sh configs/default.yaml
```

| Script | What it does | Main outputs (`outputs/`) |
|---|---|---|
| `make_folds.py` | subject-level stratified 5 folds, 10 % validation | `data/manifests/folds.csv` |
| `train_cv.py` | 5-fold CV with 24-point grid search per fold | `runs/main/` per-fold weights, predictions, metrics, training curves, cumulative-hazard plot |
| `run_baselines.py` | 3D CNN, 3D ResNet-50, 3D DenseNet-121, 3D ViT, tabular Transformer, multimodal concatenation CNN, hierarchical fusion | `baseline_comparison.csv` |
| `run_ablations.py` | without HAF / transformer / cross-modal term; without PET-SPECT, clinical, MRI, cognitive, label-defining instruments | `ablation_summary.csv` |
| `run_shortcut_control.py` | logistic regression and XGBoost on scores only vs NeuroMESA-Net without label-defining instruments / imaging + biomarkers only | `shortcut_control.csv` |
| `run_confounding.py` | cohort and scanner probes (with / without ComBat), within-cohort models, cohort-swap control, leave-one-cohort-out | `confounding_summary.csv` |
| `run_significance.py` | corrected resampled t-test, bootstrap CI, DeLong (macro AUC), Holm correction | `significance.csv` |
| `train_full.py` | final model on the whole development cohort | `final_model/` |
| `evaluate_external.py` | unchanged final model on OASIS-3 with class reduction | `external/OASIS3/` metrics, confusion matrix |
| `run_explanations.py` | SHAP, Grad-CAM, similarity / attention matrices, deletion & perturbation faithfulness | `runs/main/explanations/` |
| `benchmark_speed.py` | parameters, FLOPs, forward-pass time (batch 1) | `computational_cost.csv` |

Variants of the main run: `python scripts/train_cv.py --model ViT --tag baseline_ViT`,
`--no-grid-search` for a single configuration.

## 5. Protocol details implemented in the code

* **Leakage control** – one row per participant; folds stratified by cohort × class; ComBat and
  z-scoring fitted on the training participants of each fold only (`training/pipeline.py`).
* **Harmonisation** – CN-anchored ComBat on tabular / image-derived features only, site as batch,
  age and sex protected, diagnosis not used (`data/harmonisation.py`).
* **Missing modalities** – availability vector, learnable missing tokens, key masking (−∞) in
  cross-modal and transformer attention, HAF weights renormalised; modality dropout p = 0.2 for all
  non-MRI modalities during training (`models/fusion.py`, `data/dataset.py`).
* **Progression** – persistent-event rule, right censoring at the last visit, reverters excluded from
  the primary analysis and included in a sensitivity analysis (`data/progression.py`).
* **Survival metrics** – Harrell's C-index, Breslow baseline hazard, P(36 m), cumulative/dynamic
  AUC at 36 and 24 months, IPCW-weighted MAE / RMSE, calibration slope, integrated Brier score
  6–36 months, 1,000 bootstrap resamples; H0 and the censoring distribution fitted per fold on the
  training split (`evaluation/survival.py`, `reporting.py`).
* **External cohort** – no retraining, recalibration or threshold change; probabilities renormalised
  over the classes present (`evaluation/classification.py`).
* **Consistency check** – `diagnosis_summary.json` reports pooled accuracy, support-weighted recall
  and macro recall, so the per-class values and the overall accuracy can be checked against each other.

## 6. Repository layout

```
configs/default.yaml        all hyperparameters, feature lists and grid
neuromesa/
  data/                     cohort loaders, preprocessing, ComBat, folds, endpoints, dataset
  models/                   encoders, alignment + HAF, NeuroMESA-Net, baselines, losses
  training/                 trainer (AdamW, early stopping), fold pipeline, grid search
  evaluation/               classification, survival, significance, confounding probes
  explain/                  Grad-CAM, KernelSHAP, attention, faithfulness, combined score
  visuals/                  plotting helpers
  reporting.py              aggregation of cross-validated predictions
  experiments.py            shared cross-validation runner
scripts/                    command-line entry points (see section 4)
tests/                      unit and end-to-end tests on random tensors
data/                       raw/ processed/ manifests/ (not distributed)
outputs/                    run results
```

## 7. Pretrained imaging weights (optional)

Download `resnet_18_23dataset.pth` from MedicalNet and set
`model.pretrained_imaging_weights` in the configuration.

## 8. License

MIT (see `LICENSE`). Dataset terms of ADNI, PPMI and OASIS-3 apply to all derived data.
