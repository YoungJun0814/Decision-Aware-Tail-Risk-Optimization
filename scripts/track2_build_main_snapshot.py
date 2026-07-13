"""Build an immutable retrospective main-universe adjusted-open return snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.track2.artifacts import build_snapshot_manifest, verify_snapshot_manifest
from src.track2.data import validate_total_return_frame


DEFAULT_CONFIG = ROOT / "configs" / "track2" / "solo_v1_preregistration.yaml"
DEFAULT_OUTPUT = ROOT / "data" / "track2" / "main" / "main_13_v1"


def _extract_field(download: pd.DataFrame, field: str, tickers: list[str]) -> pd.DataFrame:
    if not isinstance(download.columns, pd.MultiIndex):
        if len(tickers) != 1 or field not in download:
            raise ValueError(f"Downloaded data has no field {field!r}.")
        return download[[field]].rename(columns={field: tickers[0]})
    first_level = download.columns.get_level_values(0)
    if field not in first_level:
        raise ValueError(f"Downloaded data has no field {field!r}.")
    frame = download[field].copy()
    missing = sorted(set(tickers) - set(frame.columns))
    if missing:
        raise ValueError(f"Downloaded field {field!r} is missing tickers: {missing}")
    return frame.reindex(columns=tickers)


def _write_csv(frame: pd.DataFrame, path: Path, *, index_label: str) -> None:
    frame.to_csv(path, index=True, index_label=index_label, float_format="%.17g")


def build_snapshot(
    *,
    config_path: Path,
    output_dir: Path,
    start: str,
    end: str,
    overwrite: bool,
) -> dict[str, object]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    tickers = [
        item["ticker"] for item in config["mandate"]["main_universe"]["assets"]
    ]
    external_tickers = {
        item["ticker"]
        for item in config["confirmatory_protocol"]["external_domain"]["assets"]
    }
    if set(tickers).intersection(external_tickers):
        raise ValueError("Main and external tickers overlap; refusing to download.")
    if "external" in {part.lower() for part in output_dir.parts}:
        raise ValueError("This script may not write into an external-domain path.")
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Use --overwrite explicitly."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    query = {
        "tickers": tickers,
        "start": start,
        "end_exclusive": end,
        "interval": "1d",
        "auto_adjust": False,
        "actions": True,
        "repair": False,
        "keepna": True,
        "threads": False,
    }
    download = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=False,
        actions=True,
        repair=False,
        keepna=True,
        threads=False,
        group_by="column",
        progress=False,
        timeout=30,
    )
    if download.empty:
        raise RuntimeError("yfinance returned no main-universe data.")
    download.index = pd.to_datetime(download.index, utc=True).tz_convert(None)
    download = download.sort_index()

    open_price = _extract_field(download, "Open", tickers)
    close_price = _extract_field(download, "Close", tickers)
    adjusted_close = _extract_field(download, "Adj Close", tickers)
    if (close_price <= 0.0).any().any() or (adjusted_close <= 0.0).any().any():
        raise ValueError("Downloaded close prices must be positive.")
    adjustment_ratio = adjusted_close / close_price
    adjusted_open = open_price * adjustment_ratio
    adjusted_open = adjusted_open.replace([np.inf, -np.inf], np.nan)

    complete_adjusted_open = adjusted_open.dropna(how="any")
    if complete_adjusted_open.empty:
        raise ValueError("No common complete adjusted-open rows exist.")
    period_labels = complete_adjusted_open.index.to_period("M")
    execution_rows = []
    execution_dates = []
    for _, group in complete_adjusted_open.groupby(period_labels, sort=True):
        execution_rows.append(group.iloc[0].to_numpy(dtype=float))
        execution_dates.append(group.index[0])
    execution_periods = pd.PeriodIndex(
        [pd.Period(date, freq="M") for date in execution_dates],
        freq="M",
        name="Period",
    )
    monthly_adjusted_open = pd.DataFrame(
        execution_rows,
        index=execution_periods,
        columns=tickers,
    )
    monthly_returns = monthly_adjusted_open.shift(-1) / monthly_adjusted_open - 1.0
    monthly_returns = monthly_returns.iloc[:-1].copy()
    validate_total_return_frame(monthly_returns)

    calendar = pd.DataFrame(
        {
            "execution_date": execution_dates[:-1],
            "next_execution_date": execution_dates[1:],
        },
        index=monthly_returns.index,
    )
    if not (
        pd.to_datetime(calendar["execution_date"])
        < pd.to_datetime(calendar["next_execution_date"])
    ).all():
        raise ValueError("Execution calendar is not strictly increasing.")

    raw_path = output_dir / "raw_yfinance_daily.csv.gz"
    adjusted_open_path = output_dir / "monthly_first_common_adjusted_open.csv"
    returns_path = output_dir / "fill_to_next_fill_total_returns.csv"
    calendar_path = output_dir / "execution_calendar.csv"
    download.to_csv(raw_path, index=True, index_label="Date", compression="gzip")
    _write_csv(monthly_adjusted_open, adjusted_open_path, index_label="Period")
    _write_csv(monthly_returns, returns_path, index_label="Period")
    calendar.to_csv(calendar_path, index=True, index_label="Period")

    retrieved_at = pd.Timestamp.now(tz="UTC").isoformat()
    manifest = build_snapshot_manifest(
        [raw_path, adjusted_open_path, returns_path, calendar_path],
        root=output_dir,
        provider="Yahoo Finance via yfinance",
        provider_version=yf.__version__,
        query=query,
        retrieved_at=retrieved_at,
    )
    manifest.update(
        {
            "protocol_id": config["protocol"]["id"],
            "protocol_version": config["protocol"]["version"],
            "domain": "main_retrospective",
            "official_external_evidence": False,
            "return_semantics": {
                "adjusted_open": "Open * AdjClose / Close",
                "holding_return": "next_month_first_common_adjusted_open / current - 1",
                "missing_policy": "drop a daily row unless every ticker has adjusted open; never zero-fill",
            },
            "rows": len(monthly_returns),
            "start_period": str(monthly_returns.index.min()),
            "end_period": str(monthly_returns.index.max()),
            "assets": tickers,
        }
    )
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    verify_snapshot_manifest(manifest, root=output_dir)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--start", default="2007-01-01")
    parser.add_argument("--end", default="2026-02-01")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_snapshot(
        config_path=args.config.resolve(),
        output_dir=args.output_dir.resolve(),
        start=args.start,
        end=args.end,
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
