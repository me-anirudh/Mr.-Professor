"""Phase 1 dataset profiling CLI (read-only with respect to the dataset).

Stages write to `<DATA_DIR>/profile/` (git-ignored):

    python scripts/profile_dataset.py inventory     # files, hashes, validity, exact dupes
    python scripts/profile_dataset.py all           # every stage implemented so far

Each stage is deterministic for a given dataset, so re-running produces
identical output (apart from `generated_at` timestamps).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from rag_papers.config import Settings, load_settings
from rag_papers.profiling import inventory

STAGES = ["inventory"]


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False), "utf-8")


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: ("; ".join(v) if isinstance(v, list) else v) for k, v in row.items()})


def stage_inventory(settings: Settings) -> dict:
    records = inventory.discover(settings.dataset_dir)
    rows = [r.to_dict() for r in records]
    summary = inventory.summarize(records, settings.dataset_dir)
    summary["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    out = settings.profile_dir
    write_json(out / "inventory.json", rows)
    write_csv(out / "inventory.csv", rows, list(rows[0].keys()) if rows else [])
    write_json(out / "inventory_summary.json", summary)
    print(
        f"inventory: {summary['total_files']} files, {summary['valid_pdfs']} valid PDFs, "
        f"{len(summary['exact_duplicate_groups'])} exact-duplicate groups -> {out}"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=[*STAGES, "all"])
    args = parser.parse_args(argv)
    settings = load_settings()
    stages = STAGES if args.stage == "all" else [args.stage]
    for stage in stages:
        globals()[f"stage_{stage}"](settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
