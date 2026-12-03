# Manifests

Written by `scripts/prepare_cohorts.py` and `scripts/make_folds.py`:

| File | Content |
|---|---|
| `development.csv` | ADNI + PPMI participants (baseline features, cached volume paths, progression endpoints) |
| `external_OASIS3.csv` | OASIS-3 participants (external validation only) |
| `folds.csv` | `subject_id, fold, role` (train / val / test) for the five folds |
| `cohort_summary.csv` | participants per class and demographics per cohort |
| `endpoint_summary.csv` | at-risk participants, events, censoring and follow-up per endpoint |

Participant-level tables derived from ADNI, PPMI and OASIS-3 must not be redistributed;
only `folds.csv` (subject identifiers and fold roles) is shared.
