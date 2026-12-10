"""Shared CLI plumbing for experiment scripts."""

from __future__ import annotations

import argparse
from pathlib import Path

from irlmarket.config import Config

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", type=Path, required=True, help="YAML experiment config (see configs/)")
    p.add_argument("--out", type=Path, default=None, help="output folder (default results/<name>)")
    p.add_argument("--no-plots", action="store_true", help="skip saving figures")
    return p


def load(args) -> tuple[Config, Path]:
    cfg = Config.from_yaml(args.config)
    out = args.out or RESULTS / cfg.name
    return cfg, out
