from neuromesa.data import make_subject_folds
from neuromesa.reporting import diagnostic_report, progression_report
from neuromesa.training import run_fold
from neuromesa.utils import get_device


def test_one_fold_end_to_end(cfg, synthetic_table, volume_loader, tmp_path):
    folds = make_subject_folds(synthetic_table, 5, 0.1, 0)
    r = run_fold(synthetic_table, folds, 0, cfg, get_device("cpu"), grid_search=False,
                 volume_loader=volume_loader, out_dir=tmp_path)
    assert r["preds"]["proba"].shape[1] == 4
    rep = diagnostic_report([r], synthetic_table, tmp_path)
    assert "accuracy" in rep["fold_mean"]
    prog = progression_report([r], cfg["progression"]["endpoints"], tmp_path, n_boot=10)
    assert isinstance(prog["metrics"], dict)
