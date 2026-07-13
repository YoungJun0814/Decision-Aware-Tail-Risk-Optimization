"""Build an immutable academic monthly RF snapshot from the Ken French library."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.track2.artifacts import build_snapshot_manifest, verify_snapshot_manifest


DEFAULT_MAIN_SNAPSHOT = ROOT / "data" / "track2" / "main" / "main_13_v1"
DEFAULT_OUTPUT = ROOT / "data" / "track2" / "rf" / "ken_french_monthly_v1"
DEFAULT_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_5_Factors_2x3_CSV.zip"
)


def _parse_monthly_table(payload: bytes) -> pd.DataFrame:
    with ZipFile(BytesIO(payload)) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"Expected one CSV member in Ken French archive, got {members}")
        text = archive.read(members[0]).decode("utf-8-sig", errors="replace")

    lines = text.splitlines()
    header_index = next(
        (
            index
            for index, line in enumerate(lines)
            if "Mkt-RF" in line and "SMB" in line and "RF" in line
        ),
        None,
    )
    if header_index is None:
        raise ValueError("Could not find the monthly factor header.")
    header = [part.strip() for part in lines[header_index].split(",")]
    if header[0] == "":
        header[0] = "Date"
    rows: list[list[str]] = []
    for line in lines[header_index + 1 :]:
        parts = [part.strip() for part in line.split(",")]
        if not parts or len(parts[0]) != 6 or not parts[0].isdigit():
            if rows:
                break
            continue
        if len(parts) != len(header):
            raise ValueError(f"Unexpected Ken French monthly row: {line}")
        rows.append(parts)
    if not rows:
        raise ValueError("Ken French archive contained no monthly rows.")

    frame = pd.DataFrame(rows, columns=header)
    frame["Period"] = pd.PeriodIndex(frame.pop("Date"), freq="M")
    frame = frame.set_index("Period").sort_index()
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise") / 100.0
    if frame.index.duplicated().any() or frame.isna().any().any():
        raise ValueError("Parsed Ken French monthly factors are not complete and unique.")
    return frame


def build_snapshot(
    *,
    main_snapshot_dir: Path,
    output_dir: Path,
    url: str,
    overwrite: bool,
) -> dict[str, object]:
    if "external" in {part.lower() for part in output_dir.parts}:
        raise ValueError("Academic RF snapshot may not use an external-domain path.")
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Use --overwrite explicitly."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    main_manifest_path = main_snapshot_dir / "manifest.json"
    main_manifest = json.loads(main_manifest_path.read_text(encoding="utf-8"))
    main_returns = pd.read_csv(
        main_snapshot_dir / "fill_to_next_fill_total_returns.csv",
        index_col="Period",
    )
    main_periods = pd.PeriodIndex(main_returns.index, freq="M", name="Period")

    request = Request(url, headers={"User-Agent": "track2-solo-research/1.0"})
    with urlopen(request, timeout=60) as response:
        payload = response.read()
        last_modified = response.headers.get("Last-Modified")
    if not payload:
        raise RuntimeError("Ken French RF download returned no bytes.")
    monthly = _parse_monthly_table(payload)
    aligned = monthly.reindex(main_periods)
    if aligned["RF"].isna().any():
        missing = aligned.index[aligned["RF"].isna()].astype(str).tolist()
        raise ValueError(f"Academic RF is missing main holding periods: {missing}")

    raw_path = output_dir / "F-F_Research_Data_5_Factors_2x3_CSV.zip"
    factors_path = output_dir / "monthly_factors.csv"
    rf_path = output_dir / "academic_rf_aligned.csv"
    raw_path.write_bytes(payload)
    monthly.to_timestamp("M").to_csv(
        factors_path,
        index=True,
        index_label="Date",
        float_format="%.17g",
    )
    pd.DataFrame({"RF": aligned["RF"].to_numpy()}, index=main_periods).to_csv(
        rf_path,
        index=True,
        index_label="Period",
        float_format="%.17g",
    )

    retrieved_at = pd.Timestamp.now(tz="UTC").isoformat()
    manifest = build_snapshot_manifest(
        [raw_path, factors_path, rf_path],
        root=output_dir,
        provider="Kenneth R. French Data Library",
        provider_version=last_modified or "server_last_modified_unavailable",
        query={"url": url, "dataset": "F-F_Research_Data_5_Factors_2x3", "frequency": "monthly"},
        retrieved_at=retrieved_at,
    )
    manifest.update(
        {
            "domain": "academic_risk_free",
            "investable_cash_proxy": False,
            "main_snapshot_manifest_sha256": next(
                entry["sha256"]
                for entry in build_snapshot_manifest(
                    [main_manifest_path],
                    root=main_snapshot_dir,
                    provider="local_main_snapshot",
                    provider_version=str(main_manifest["provider_version"]),
                    query={"role": "alignment_reference"},
                    retrieved_at=retrieved_at,
                )["files"]
                if entry["path"] == "manifest.json"
            ),
            "rows": len(aligned),
            "start_period": str(main_periods.min()),
            "end_period": str(main_periods.max()),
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
    parser.add_argument("--main-snapshot-dir", type=Path, default=DEFAULT_MAIN_SNAPSHOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_snapshot(
        main_snapshot_dir=args.main_snapshot_dir.resolve(),
        output_dir=args.output_dir.resolve(),
        url=args.url,
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
