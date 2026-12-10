"""Run one experiment end to end from a config.

    python experiments/run.py --config configs/qed_dji.yaml
"""

from _common import base_parser, load

from irlmarket.pipeline import run


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg, out = load(args)
    run(cfg, out_dir=out, plots=not args.no_plots)


if __name__ == "__main__":
    main()
