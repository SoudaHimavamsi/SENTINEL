#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import joblib

from cmapss_rul.api import RULService, serve


def main():
    parser = argparse.ArgumentParser(description="Serve the standalone RUL API.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--scaler", default=None)
    parser.add_argument("--history", default="runs/rul_prediction_history.sqlite3")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    scaler = joblib.load(args.scaler) if args.scaler else None
    service = RULService.from_checkpoint(
        args.checkpoint,
        manifest["feature_columns"],
        manifest["window_size"],
        history_path=args.history,
        scaler=scaler,
        device=args.device,
    )
    print(json.dumps(service.metadata(), indent=2))
    serve(service, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
