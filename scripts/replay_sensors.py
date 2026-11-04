#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import joblib

from cmapss_rul.api import RULService
from cmapss_rul.replay import replay_sensor_csv


def main():
    parser = argparse.ArgumentParser(
        description="Replay historical sensor CSV rows through rolling RUL inference."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--scaler", default=None)
    parser.add_argument("--history", default="runs/rul_prediction_history.sqlite3")
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--mc-samples", type=int, default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    service = RULService.from_checkpoint(
        args.checkpoint,
        manifest["feature_columns"],
        manifest["window_size"],
        history_path=args.history,
        scaler=joblib.load(args.scaler) if args.scaler else None,
        device=args.device,
    )
    results = replay_sensor_csv(
        args.input,
        service.rolling,
        horizon=args.horizon,
        mc_samples=args.mc_samples,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps([result.to_dict() for result in results], indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {len(results)} replay results to {output}")


if __name__ == "__main__":
    main()
