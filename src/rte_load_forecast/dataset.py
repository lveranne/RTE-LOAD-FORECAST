from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import pandas as pd

RAW_PATH = Path("data/raw/eco2mix_meteo_snapshot.csv")
REPORT_PATH = Path("reports/data_overview.json")


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_dataset(
    source_path: Path = RAW_PATH,
    report_path: Path = REPORT_PATH,
) -> dict:
    if not source_path.exists():
        raise FileNotFoundError(f"Source file not found: {source_path}")

    df = pd.read_csv(source_path)

    # Explicit check for missing vs. empty/whitespace-only values
    na_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    whitespace_counts = {}
    for col in df.columns:
        as_str = df[col].astype("string")
        whitespace_counts[col] = int(
            (as_str.notna() & as_str.str.strip().eq("")).sum()
        )

    target_stats = {}
    if "consommation" in df.columns:
        s = pd.to_numeric(df["consommation"], errors="coerce")
        target_stats = {
            "count": int(s.notna().sum()),
            "min": float(s.min()) if s.notna().any() else None,
            "max": float(s.max()) if s.notna().any() else None,
            "mean": float(s.mean()) if s.notna().any() else None,
            "median": float(s.median()) if s.notna().any() else None,
        }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": str(source_path),
            "sha256": compute_sha256(source_path),
            "size_bytes": source_path.stat().st_size,
        },
        "environment": {
            "python_version": sys.version,
            "pandas_version": importlib.metadata.version("pandas"),
            "requests_version": importlib.metadata.version("requests"),
        },
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "duplicate_timestamps": int(df["date_heure"].duplicated().sum())
        if "date_heure" in df.columns
        else None,
        "date_range": {
            "min": str(df["date_heure"].min()),
            "max": str(df["date_heure"].max()),
        }
        if "date_heure" in df.columns
        else None,
        "missing_values_na": na_counts,
        "missing_values_whitespace": whitespace_counts,
        "target_summary_consommation_mw": target_stats,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Inspection report saved to {report_path}")
    print(f"Source SHA-256: {report['source']['sha256']}")
    return report


if __name__ == "__main__":
    inspect_dataset()