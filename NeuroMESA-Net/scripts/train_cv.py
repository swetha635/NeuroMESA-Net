
from __future__ import annotations

import argparse

from neuromesa.experiments import config_with, cross_validate
from neuromesa.utils import load_config
from neuromesa.visuals import plot_cumulative_hazard, plot_training_curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default="NeuroMESA-Net")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no-grid-search", action="store_true")
    ap.add_argument("--monitor", action="store_true", help="continue training curves to max_epochs after early stopping")
    ap.add_argument("--curve-fold", type=int, default=2, help="0-based fold whose curves are plotted")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.monitor:
        cfg = config_with(cfg, training={"continue_after_stop": True})
    tag = args.tag or ("main" if args.model == "NeuroMESA-Net" else f"baseline_{args.model}")
    out = cross_validate(cfg, tag, args.model, grid_search=not args.no_grid_search)
    r = next(x for x in out["results"] if x["fold"] == args.curve_fold)
    d = out["out_dir"]
    plot_training_curves(r["history"], d / f"curves_accuracy_fold{args.curve_fold + 1}.png", "acc", args.curve_fold + 1)
    plot_training_curves(r["history"], d / f"curves_loss_fold{args.curve_fold + 1}.png", "loss", args.curve_fold + 1)
    if "progression" in out:
        c = out["progression"]["curves"]
        if c:
            grid = next(iter(c.values()))["grid"]
            plot_cumulative_hazard(grid, {k: v["predicted"] for k, v in c.items()},
                                   {k: v["observed"] for k, v in c.items()}, d / "cumulative_hazard.png")
    print(out["diagnosis"]["fold_mean"])


if __name__ == "__main__":
    main()
