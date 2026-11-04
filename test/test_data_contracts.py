import numpy as np
import pandas as pd
import pytest

from cmapss_rul.data import read_cmapss_file
from scripts.evaluate import build_model


def test_malformed_cmapss_metadata_is_rejected(tmp_path):
    path = tmp_path / "bad.txt"
    pd.DataFrame([[1, 1] + [0.0] * 23]).to_csv(path, sep=" ", header=False, index=False)
    with pytest.raises(ValueError, match="expected 26"):
        read_cmapss_file(path)


def test_nonfinite_cmapss_values_are_rejected(tmp_path):
    path = tmp_path / "bad.txt"
    row = [1, 1] + [0.0] * 23 + [np.inf]
    pd.DataFrame([row]).to_csv(path, sep=" ", header=False, index=False)
    with pytest.raises(ValueError, match="NaN or infinite"):
        read_cmapss_file(path)


@pytest.mark.parametrize(
    ("model_type", "config"),
    [
        ("lstm", {"input_size": 4, "hidden_size": 8, "num_layers": 2, "dropout": 0.2}),
        ("cnn", {"input_size": 4, "channels": 8, "dropout": 0.2}),
        ("cnn_lstm", {"input_size": 4, "channels": 8, "hidden_size": 8, "num_layers": 1, "dropout": 0.2}),
    ],
)
def test_checkpoint_model_dispatch(model_type, config):
    model, selected_type, selected_config = build_model(
        {"model_type": model_type, "model_config": config}
    )
    assert selected_type == model_type
    assert selected_config == config
    assert model is not None
