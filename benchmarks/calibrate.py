"""Fit an opt-in confidence profile from one dedicated paired calibration run."""
import argparse
import json
from pathlib import Path

from detectors.calibration import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--dataset", required=True, help="Dataset name, revision and split")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.predictions.resolve():
        parser.error("Use a separate output file")
    rows = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line.strip()]
    bundle = fit(rows, args.dataset)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    count = sum(b["validated"] for group in bundle["groups"].values() for b in group.values())
    print(f"Validated {count} workflow/backend/band estimates. Unvalidated bands return null.")


if __name__ == "__main__":
    main()
