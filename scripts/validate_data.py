#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from cmapss_rul.validation import validate_subset

def main():
    parser = argparse.ArgumentParser(description="Validate NASA C-MAPSS raw data and RUL labels.")
    parser.add_argument("--subset", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument("--raw-dir", default="data/C-MAPSS/raw")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--rul-cap", type=int, default=125, help="Use 0 to disable target capping.")
    args = parser.parse_args()
    cap = None if args.rul_cap == 0 else args.rul_cap
    report = validate_subset(args.subset, Path(args.raw_dir), Path(args.report_dir), cap)
    print(json.dumps(report, indent=2))
    print(f"\nValidation report: {Path(args.report_dir) / (args.subset + '_validation.json')}")
    if not report["all_checks_passed"]:
        raise SystemExit("One or more validation checks failed.")

if __name__ == "__main__":
    main()
