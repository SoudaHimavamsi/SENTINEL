"""Focused tests for deterministic SENTINEL batch exports."""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
from pathlib import Path

from src.batch_review import ReviewPolicy, eligible_window_count, run_batch


class FakeStream:
    def __init__(self, count: int) -> None:
        self.count = count

    def stream(self):
        for index in range(self.count):
            yield {"index": index}


class FakePreprocessor:
    def __init__(self, window_size: int = 3, stride: int = 2) -> None:
        self.window_size = window_size
        self.stride = stride

    def process(self, sample):
        index = sample["index"]
        if index < self.window_size - 1:
            return None
        end = index
        start = end - self.window_size + 1
        if (start % self.stride) != 0:
            return None
        return {
            "window_index": (start // self.stride) + 1,
            "timestamp_start": f"t{start}",
            "timestamp_end": f"t{end}",
            "if_features": [[0.0] * 32],
            "window": [[0.0] * 8] * self.window_size,
            "ground_truth": {
                "anomaly": int(start == 2),
                "changepoint": int(start == 2),
            },
        }


class FakeRouter:
    def run(self, processed):
        anomaly = processed["window_index"] % 2
        return {
            "temp_cnn": {
                "prediction": anomaly,
                "prediction_label": "ANOMALY" if anomaly else "NORMAL",
                "anomaly_probability": 0.9 if anomaly else 0.1,
                "normal_probability": 0.1 if anomaly else 0.9,
                "predicted_class_probability": 0.9,
                "threshold": 0.5,
                "score_definition": "sigmoid(calibrated_logit)=P(ANOMALY)",
                "score": 0.9 if anomaly else 0.1,
            },
            "isolation_forest": {
                "prediction": anomaly,
                "decision_function": -0.5 if anomaly else 0.5,
                "score_method": "sklearn.decision_function",
                "score_direction": "lower_is_more_anomalous",
                "prediction_threshold": 0.0,
            },
        }


class FakePipeline:
    def __init__(self):
        self.calls = 0

    def process(self, **kwargs):
        self.calls += 1
        return {
            "tiebreaker": {
                "recommendation": "UNCERTAIN",
                "uncertainty": "HIGH",
                "rationale": "fake",
            },
            "historical_evidence_status": "INSUFFICIENT_HISTORICAL_EVIDENCE",
            "fault_memory_cases": [],
        }


def main() -> None:
    assert eligible_window_count(7, 3, 2) == 3
    assert eligible_window_count(2, 3, 2) == 0

    root = Path(tempfile.mkdtemp(prefix="sentinel_batch_"))
    try:
        pipeline = FakePipeline()
        summary = run_batch(
            stream=FakeStream(8),
            preprocessor=FakePreprocessor(),
            router=FakeRouter(),
            pipeline=pipeline,
            output_dir=root,
            max_windows=None,
            review_policy=ReviewPolicy(),
            disable_groq=False,
            evaluate_ground_truth=True,
            resume=False,
            dataset_info={"dataset": "synthetic-test"},
            progress_every=0,
        )
        assert summary["windows_successfully_evaluated"] == 3
        assert summary["detector_agreements"] == 3
        assert summary["detector_disagreements"] == 0
        assert pipeline.calls == 0

        all_rows = list(csv.DictReader((root / "all_windows.csv").open()))
        assert len(all_rows) == 3
        assert all_rows[0]["window_start"] == "t0"
        assert "cnn_anomaly_probability" in all_rows[0]
        exported = json.loads((root / "evaluation_summary.json").read_text())
        assert exported["metrics"]["changepoint"]["detector_predictions_available"] is False

        resumed = run_batch(
            stream=FakeStream(8),
            preprocessor=FakePreprocessor(),
            router=FakeRouter(),
            pipeline=pipeline,
            output_dir=root,
            max_windows=None,
            review_policy=ReviewPolicy(),
            disable_groq=False,
            evaluate_ground_truth=True,
            resume=True,
            dataset_info={"dataset": "synthetic-test"},
            progress_every=0,
        )
        assert resumed["windows_successfully_evaluated"] == 3
        assert len(list(csv.DictReader((root / "all_windows.csv").open()))) == 3

        class DisagreeRouter(FakeRouter):
            def run(self, processed):
                result = super().run(processed)
                result["isolation_forest"]["prediction"] ^= 1
                return result

        review_root = root / "review"
        review_pipeline = FakePipeline()
        review_summary = run_batch(
            stream=FakeStream(5),
            preprocessor=FakePreprocessor(),
            router=DisagreeRouter(),
            pipeline=review_pipeline,
            output_dir=review_root,
            max_windows=1,
            review_policy=ReviewPolicy(),
            disable_groq=False,
            evaluate_ground_truth=False,
            resume=False,
            dataset_info={"dataset": "synthetic-test"},
            progress_every=0,
        )
        assert review_summary["uncertain_windows"] == 1
        assert review_pipeline.calls == 1
        uncertain = list(
            csv.DictReader((review_root / "uncertain_windows.csv").open())
        )
        assert len(uncertain) == 1
        assert "DETECTOR_DISAGREEMENT" in uncertain[0]["uncertainty_reasons"]

        disabled_root = root / "disabled"
        disabled_summary = run_batch(
            stream=FakeStream(5),
            preprocessor=FakePreprocessor(),
            router=DisagreeRouter(),
            pipeline=None,
            output_dir=disabled_root,
            max_windows=1,
            review_policy=ReviewPolicy(),
            disable_groq=True,
            evaluate_ground_truth=False,
            resume=False,
            dataset_info={"dataset": "synthetic-test"},
            progress_every=0,
        )
        assert disabled_summary["groq_requests"] == 0
        disabled_row = list(
            csv.DictReader((disabled_root / "all_windows.csv").open())
        )[0]
        assert disabled_row["recommendation_status"] == "DISABLED"

        class FailingPipeline(FakePipeline):
            def process(self, **kwargs):
                raise RuntimeError("provider unavailable")

        failed_root = root / "failed"
        failed_summary = run_batch(
            stream=FakeStream(5),
            preprocessor=FakePreprocessor(),
            router=DisagreeRouter(),
            pipeline=FailingPipeline(),
            output_dir=failed_root,
            max_windows=1,
            review_policy=ReviewPolicy(),
            disable_groq=False,
            evaluate_ground_truth=False,
            resume=False,
            dataset_info={"dataset": "synthetic-test"},
            progress_every=0,
        )
        assert failed_summary["windows_successfully_evaluated"] == 1
        failed_row = list(
            csv.DictReader((failed_root / "all_windows.csv").open())
        )[0]
        assert failed_row["recommendation_status"] == "FAILED"
        assert "provider unavailable" in failed_row["processing_error"]

        print("ALL SENTINEL BATCH TESTS PASSED")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
