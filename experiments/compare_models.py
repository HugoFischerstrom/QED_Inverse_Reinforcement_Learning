"""Fit several models (and/or covariance structures) on the same data and compare them.

    python experiments/compare_models.py --config configs/qed_dji.yaml --models log_ou gmr qed
    python experiments/compare_models.py --config configs/qed_dji.yaml --covariances isotropic equicorrelation full

Model-specific parameter overrides in the config are applied only where the
parameter exists. Writes results/<name>/model_comparison.csv.
"""

from dataclasses import replace

import pandas as pd
from _common import base_parser, load

from irlmarket.analysis import predictive_metrics
from irlmarket.estimation import evaluate
from irlmarket.models import make_model
from irlmarket.pipeline import fit_config, prepare_data


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--covariances", nargs="+", default=None)
    args = p.parse_args()
    cfg, out = load(args)
    train, test = prepare_data(cfg)

    rows = []
    for model_name in args.models or [cfg.model.name]:
        names = {s.name for s in make_model(model_name, train.signal_names).param_specs()}
        params = {k: v for k, v in cfg.model.params.items() if k in names}
        for cov in args.covariances or [cfg.estimation.covariance]:
            c = replace(cfg, model=replace(cfg.model, name=model_name, params=params),
                        estimation=replace(cfg.estimation, covariance=cov, std_errors=False))
            res = fit_config(c, train)
            model = res.build_model()
            row = {"model": model_name, "covariance": cov, "n_params": res.n_params_total, "converged": res.success,
                   "nll_per_obs": res.nll_per_obs, "aic": res.aic, "bic": res.bic}
            if test is not None:
                te = test.transitions()
                ev, pm = evaluate(res, te, model), predictive_metrics(model, res.params, te)
                row.update({"test_nll_per_obs": ev["nll_per_obs"], "test_gain_per_obs": ev["loglik_gain_per_obs"],
                            "test_ic": pm["ic_mean"], "test_ic_t": pm["ic_tstat"]})
            rows.append(row)
            print(f"  fitted {model_name:7s} / {cov:15s} converged={res.success}")

    table = pd.DataFrame(rows).sort_values("bic")
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "model_comparison.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.6g}"))
    print(f"written to {out / 'model_comparison.csv'}")


if __name__ == "__main__":
    main()
