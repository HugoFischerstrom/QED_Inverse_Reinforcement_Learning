"""Add a real NYSE trading-date column to a wide CSV that has none (e.g. dja_cap.csv).

    python scripts/add_nyse_dates.py data/raw/dja_cap.csv --start 2010-01-04

Row i gets the i-th NYSE trading day from --start. The original file is kept
next to it as <name>_nodates.csv. Files that already have a date column are refused.
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd

from irlmarket.data.calendar import nyse_trading_days


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", type=Path)
    p.add_argument("--start", required=True, help="trading date of the first row")
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    if not pd.api.types.is_numeric_dtype(df[df.columns[0]]):
        raise SystemExit(f"{args.csv}: first column {df.columns[0]!r} is not numeric; it already has dates?")
    backup = args.csv.with_name(args.csv.stem + "_nodates.csv")
    if backup.exists():
        raise SystemExit(f"{backup} already exists; not overwriting the backup")
    shutil.copy2(args.csv, backup)

    df.insert(0, "date", nyse_trading_days(args.start, periods=len(df)).strftime("%Y-%m-%d"))
    df.to_csv(args.csv, index=False)
    print(f"{args.csv}: {len(df)} rows dated {df['date'].iloc[0]} .. {df['date'].iloc[-1]} (backup: {backup.name})")


if __name__ == "__main__":
    main()
