import numpy as np
import csv
from sklearn.preprocessing import StandardScaler
from torch import nn

from cmapss_rul.api import RULService
from cmapss_rul.evaluation import horizon_wise_metrics
from cmapss_rul.history import PredictionHistory
from cmapss_rul.inference import RULPredictor
from cmapss_rul.models import LSTMRegressor, MultiStepLSTMRegressor
from cmapss_rul.replay import RollingWindowInference


class CaptureModel(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size
        self.last_input = None

    def forward(self, x):
        self.last_input = x.detach().cpu().clone()
        return x[:, -1, :].sum(dim=1)


def make_predictor(input_size=2):
    model = CaptureModel(input_size)
    return RULPredictor(
        model, "capture", {"input_size": input_size}, device="cpu"
    )


def test_scalar_predictor_supports_rollout_and_mc_dropout():
    model = LSTMRegressor(input_size=2, hidden_size=4, num_layers=2, dropout=0.5)
    predictor = RULPredictor(model, "lstm", {"input_size": 2}, device="cpu")
    window = np.ones((5, 2), dtype=np.float32)

    point = predictor.predict(window, engine_id=1)
    forecast = predictor.forecast(window, engine_id=1, horizon=3)
    uncertain = predictor.forecast_mc_dropout(
        window, engine_id=1, horizon=3, samples=4
    )

    assert point.predicted_rul >= 0
    assert forecast.predictions.shape == (3,)
    assert forecast.offsets.tolist() == [1, 2, 3]
    assert uncertain.uncertainty is not None
    assert uncertain.uncertainty.samples == 4
    assert np.isfinite(uncertain.predictions).all()


def test_direct_multistep_checkpoint_output_is_preserved():
    model = MultiStepLSTMRegressor(
        input_size=2, horizon=4, hidden_size=4, num_layers=1, dropout=0.0
    )
    predictor = RULPredictor(
        model,
        "lstm_multistep",
        {"input_size": 2, "horizon": 4},
        device="cpu",
    )
    result = predictor.forecast(
        np.ones((5, 2), dtype=np.float32), engine_id=2, horizon=3
    )
    assert result.predictions.shape == (3,)
    assert result.offsets.tolist() == [1, 2, 3]


def test_rolling_windows_are_isolated_and_history_persists(tmp_path):
    model = LSTMRegressor(input_size=2, hidden_size=4, num_layers=1, dropout=0.0)
    predictor = RULPredictor(model, "lstm", {"input_size": 2}, device="cpu")
    history = PredictionHistory(tmp_path / "history.sqlite3")
    rolling = RollingWindowInference(predictor, ["a", "b"], 3, history)

    first = rolling.ingest(1, {"a": 1.0, "b": 2.0}, timestamp="t1")
    second = rolling.ingest(2, [3.0, 4.0], timestamp="t2")
    assert first.engine_id == 1
    assert second.engine_id == 2
    events = history.list(limit=10)
    assert {event.engine_id for event in events} == {1, 2}


def test_service_applies_optional_scaler_to_named_observations():
    model = LSTMRegressor(input_size=2, hidden_size=4, num_layers=1, dropout=0.0)
    predictor = RULPredictor(model, "lstm", {"input_size": 2}, device="cpu")
    scaler = StandardScaler().fit(np.asarray([[10.0, 20.0], [20.0, 40.0]]))
    service = RULService(
        predictor,
        ["a", "b"],
        window_size=2,
        history=PredictionHistory(":memory:"),
        scaler=scaler,
    )
    result = service.ingest(1, {"a": 10.0, "b": 20.0}, timestamp="t")
    assert result["engine_id"] == 1
    assert "predicted_rul" in result


def test_mapping_and_array_inputs_use_the_same_scaler_once():
    scaler = StandardScaler().fit(np.asarray([[10.0, 20.0], [20.0, 40.0]]))
    mapping_predictor = make_predictor()
    array_predictor = make_predictor()
    mapping_service = RULService(
        mapping_predictor, ["a", "b"], 2, PredictionHistory(":memory:"), scaler
    )
    array_service = RULService(
        array_predictor, ["a", "b"], 2, PredictionHistory(":memory:"), scaler
    )
    mapping_service.ingest(1, {"a": 10.0, "b": 20.0}, timestamp="t")
    array_service.ingest(1, np.asarray([10.0, 20.0]), timestamp="t")
    expected = scaler.transform([[10.0, 20.0]])[0].astype(np.float32)
    np.testing.assert_array_equal(mapping_predictor.model.last_input[0, -1], expected)
    np.testing.assert_array_equal(array_predictor.model.last_input[0, -1], expected)


def test_scaler_is_called_once_per_observation_and_window_shifts():
    class CountingScaler:
        def __init__(self):
            self.calls = []

        def transform(self, values):
            self.calls.append(np.array(values, copy=True))
            return np.asarray(values) * 2.0

    scaler = CountingScaler()
    predictor = make_predictor()
    rolling = RollingWindowInference(predictor, ["a", "b"], 3, scaler=scaler)
    for value in range(4):
        rolling.ingest(1, [value, value + 1], timestamp=f"t{value}")
    assert len(scaler.calls) == 4
    np.testing.assert_array_equal(
        rolling.window_for_engine(1),
        np.asarray([[2, 4], [4, 6], [6, 8]], dtype=np.float32),
    )
    assert predictor.model.last_input.shape == (1, 3, 2)


def test_interleaved_engines_keep_independent_scaled_windows():
    scaler = StandardScaler().fit(np.asarray([[0.0, 0.0], [10.0, 10.0]]))
    predictor = make_predictor()
    rolling = RollingWindowInference(predictor, ["a", "b"], 2, scaler=scaler)
    rolling.ingest(1, [0.0, 0.0], timestamp="1")
    rolling.ingest(2, [10.0, 10.0], timestamp="2")
    rolling.ingest(1, [10.0, 10.0], timestamp="3")
    np.testing.assert_array_equal(
        rolling.window_for_engine(1),
        np.asarray([[-1.0, -1.0], [1.0, 1.0]], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        rolling.window_for_engine(2),
        np.asarray([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32),
    )


def test_replay_matches_direct_service_ingestion(tmp_path):
    scaler = StandardScaler().fit(np.asarray([[0.0, 0.0], [10.0, 10.0]]))
    csv_path = tmp_path / "replay.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["engine_id", "timestamp", "a", "b"])
        for cycle in range(3):
            writer.writerow([1, f"t{cycle}", cycle, cycle + 1])

    from cmapss_rul.replay import replay_sensor_csv

    replay_predictor = make_predictor()
    direct_predictor = make_predictor()
    replay_service = RULService(
        replay_predictor, ["a", "b"], 2, PredictionHistory(":memory:"), scaler
    )
    direct_service = RULService(
        direct_predictor, ["a", "b"], 2, PredictionHistory(":memory:"), scaler
    )
    replay_results = replay_sensor_csv(
        csv_path, replay_service.rolling
    )
    direct_results = [
        direct_service.ingest(1, [cycle, cycle + 1], timestamp=f"t{cycle}")
        for cycle in range(3)
    ]
    assert [item.to_dict() for item in replay_results] == [
        item for item in direct_results
    ]


def test_scaler_disabled_is_explicit_passthrough():
    predictor = make_predictor()
    rolling = RollingWindowInference(predictor, ["a", "b"], 2, scaler=None)
    rolling.ingest(1, [3.0, 4.0], timestamp="t")
    np.testing.assert_array_equal(
        predictor.model.last_input[0, -1],
        np.asarray([3.0, 4.0], dtype=np.float32),
    )


def test_invalid_observations_are_rejected():
    predictor = make_predictor()
    rolling = RollingWindowInference(predictor, ["a", "b"], 2)
    for values in ({"a": 1.0}, [1.0], [1.0, np.nan], [1.0, np.inf]):
        try:
            rolling.ingest(1, values, timestamp="t")
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected invalid values to fail: {values}")


def test_horizon_wise_metrics_reports_each_offset():
    truth = np.asarray([[10.0, 9.0], [8.0, 7.0]])
    prediction = np.asarray([[11.0, 8.0], [8.0, 9.0]])
    result = horizon_wise_metrics(truth, prediction)
    assert result["horizon_count"] == 2
    assert len(result["per_horizon"]) == 2
    assert result["per_horizon"][0]["mae"] == 0.5
    assert result["per_horizon"][1]["mae"] == 1.5
