
import numpy as np
import pandas as pd
import pytest

from neuromesa.utils import load_config

SHAPE = (32, 32, 32)


@pytest.fixture(scope="session")
def cfg():
    c = load_config("configs/default.yaml")
    c["device"] = "cpu"
    c["data"]["image_shape"] = list(SHAPE)
    c["data"]["num_workers"] = 0
    c["model"].update(embed_dim=64, transformer_layers=1, attention_heads=4, tabular_hidden=[32, 64])
    c["training"].update(max_epochs=2, batch_size=8, early_stopping_patience=1, amp=False)
    c["evaluation"]["bootstrap_resamples"] = 20
    return c


@pytest.fixture(scope="session")
def synthetic_table(cfg):
    rng = np.random.default_rng(0)
    rows = []
    spec = [("ADNI", "CN", 16), ("ADNI", "MCI", 16), ("ADNI", "AD", 12), ("PPMI", "CN", 10), ("PPMI", "PD", 16)]
    k = 0
    for coh, dx, n in spec:
        for _ in range(n):
            r = {"subject_id": f"{coh}_{k}", "cohort": coh, "site": f"{coh}_{k % 3}", "diagnosis": dx,
                 "scanner_manufacturer": ["Siemens", "GE", "Philips"][k % 3], "mri_npy": "mem", "pet_npy": "mem" if k % 4 else np.nan}
            for c in set(cfg["features"]["clinical"] + cfg["features"]["biomarker"] + cfg["features"]["cognitive"]):
                r[c] = rng.normal() if rng.random() > 0.2 else np.nan
            r["age"], r["sex"] = rng.normal(70, 8), float(rng.integers(0, 2))
            for ep, ok in [("CN_to_MCI", coh == "ADNI" and dx == "CN"), ("MCI_to_AD", coh == "ADNI" and dx == "MCI"),
                           ("earlyPD_to_advancedPD", dx == "PD")]:
                r[f"{ep}_at_risk"], r[f"{ep}_reverter"] = ok, False
                r[f"{ep}_time"], r[f"{ep}_event"] = float(rng.uniform(6, 60)), int(rng.random() < 0.4)
            rows.append(r)
            k += 1
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def volume_loader():
    rng = np.random.default_rng(1)
    return lambda p: rng.normal(size=SHAPE).astype(np.float32)
