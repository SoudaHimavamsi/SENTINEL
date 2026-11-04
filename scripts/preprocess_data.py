#!/usr/bin/env python3
import argparse, json
from pathlib import Path
from cmapss_rul.preprocessing import prepare_frames, save_preprocessing_artifacts

def main():
    p = argparse.ArgumentParser(description="Prepare leakage-aware NASA C-MAPSS sequences.")
    p.add_argument("--subset", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"])
    p.add_argument("--raw-dir", default="data/C-MAPSS/raw")
    p.add_argument("--output-dir", default="data/C-MAPSS/processed")
    p.add_argument("--window-size", type=int, default=30)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rul-cap", type=int, default=125, help="Use 0 for uncapped training/validation labels.")
    p.add_argument("--include-operating-settings", action="store_true")
    p.add_argument("--keep-constant-sensors", action="store_true")
    a = p.parse_args()
    cap = None if a.rul_cap == 0 else a.rul_cap
    prepared = prepare_frames(a.subset, a.raw_dir, a.val_fraction, a.seed, cap,
        a.include_operating_settings, not a.keep_constant_sensors)
    manifest = save_preprocessing_artifacts(prepared, a.output_dir, a.subset, a.window_size, a.seed, cap)
    print(json.dumps(manifest, indent=2))
    print(f"\\nArtifacts written to: {Path(a.output_dir).resolve()}")

if __name__ == "__main__":
    main()
