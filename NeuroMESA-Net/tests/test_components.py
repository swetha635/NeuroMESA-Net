import numpy as np
import torch

from neuromesa.data import CNAnchoredComBat, MultimodalCohortDataset, collate, make_subject_folds
from neuromesa.data.progression import derive_endpoint
from neuromesa.evaluation import (corrected_resampled_ttest, delong_macro_auc_test, harrell_c_index, holm_adjust,
                                  restrict_to_classes)
from neuromesa.models import build_baseline, build_model, cox_partial_likelihood
from neuromesa.training import feature_sets, n_features


def test_folds_no_leakage(synthetic_table):
    f = make_subject_folds(synthetic_table, 5, 0.1, 0)
    assert (f[f.role == "test"].groupby("subject_id").size() == 1).all()
    for k in range(5):
        g = f[f.fold == k]
        assert not set(g[g.role == "train"].subject_id) & set(g[g.role == "test"].subject_id)


def test_combat_runs(synthetic_table, cfg):
    feats = ["csf_abeta42", "hippocampal_volume"]
    df = synthetic_table.copy()
    df[feats] = df[feats].fillna(0)
    out = CNAnchoredComBat(feats).fit_transform(df)
    assert out[feats].notna().all().all()


def test_progression_persistence():
    import pandas as pd
    v = pd.DataFrame({"subject_id": ["ADNI_1"] * 4 + ["ADNI_2"] * 4,
                      "months": [0, 12, 24, 36] * 2,
                      "diagnosis": ["CN", "MCI", "CN", "MCI", "CN", "CN", "MCI", "MCI"]})
    e = derive_endpoint(v, "CN_to_MCI").set_index("subject_id")
    assert e.loc["ADNI_1", "reverter"] and e.loc["ADNI_1", "time_months"] == 36
    assert e.loc["ADNI_2", "event"] == 1 and e.loc["ADNI_2", "time_months"] == 24 and not e.loc["ADNI_2", "reverter"]


def test_cox_and_cindex():
    t = torch.tensor([5., 10., 15., 20.]); e = torch.tensor([1., 1., 0., 1.]); m = torch.ones(4)
    good = cox_partial_likelihood(torch.tensor([3., 2., 1., 0.]), t, e, m)
    bad = cox_partial_likelihood(torch.tensor([0., 1., 2., 3.]), t, e, m)
    assert good < bad
    assert harrell_c_index(t.numpy(), e.numpy(), np.array([3, 2, 1, 0])) == 1.0


def test_forward_and_baselines(cfg, synthetic_table, volume_loader):
    fs = feature_sets(cfg)
    ds = MultimodalCohortDataset(synthetic_table.head(4), fs, cfg["progression"]["endpoints"], cfg["data"]["image_shape"],
                                 volume_loader=volume_loader)
    batch = collate([ds[i] for i in range(4)])
    model = build_model(cfg, n_features(fs))
    out = model(batch)
    assert out["logits"].shape == (4, 4) and out["risk"].shape == (4, 3)
    assert torch.allclose(out["fusion"]["weights"].sum(), torch.tensor(1.0))
    for name in ["CNN", "Transformer", "MultimodalCNN", "HierarchicalFusion"]:
        assert build_baseline(name, n_features(fs))(batch)["logits"].shape == (4, 4)


def test_statistics():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 200)
    pa = np.eye(3)[y] * 0.6 + rng.random((200, 3)) * 0.4
    pb = rng.random((200, 3))
    d, p = delong_macro_auc_test(y, pa, pb, [0, 1, 2])
    assert d > 0 and p < 0.05
    assert holm_adjust([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    _, p = corrected_resampled_ttest(np.array([98, 97, 99, 98, 97.5]), np.array([95, 94, 96, 95, 94.5]), 1400, 360)
    assert p < 0.05
    r = restrict_to_classes(np.array([[0.1, 0.2, 0.3, 0.4]]), [0, 1, 2])
    assert np.isclose(r.sum(), 1) and r[0, 3] == 0
