"""
Tests for SENTINEL Agreement Engine.

Run:
    python test_agreement_engine.py
"""

from src.agreement_engine import AgreementEngine


def test_agreement_anomaly():
    result = AgreementEngine().compare(1, 1, cnn_score=0.87)
    assert result.status == "AGREE"
    assert result.is_agreement
    assert not result.is_disagreement
    assert result.event is None
    print("PASS: test_agreement_anomaly")


def test_agreement_normal():
    result = AgreementEngine().compare(0, 0, cnn_score=0.05)
    assert result.status == "AGREE"
    assert result.is_agreement
    assert result.event is None
    print("PASS: test_agreement_normal")


def test_disagreement_cnn_anomaly_if_normal():
    result = AgreementEngine().compare(1, 0, cnn_score=0.87)
    assert result.status == "DISAGREE"
    assert result.is_disagreement
    assert result.event is not None
    assert result.event["cnn_label"] == "ANOMALY"
    assert result.event["isolation_forest_label"] == "NORMAL"
    assert result.event["cnn_score"] == 0.87
    print("PASS: test_disagreement_cnn_anomaly_if_normal")


def test_disagreement_cnn_normal_if_anomaly():
    result = AgreementEngine().compare(0, 1, cnn_score=0.05)
    assert result.status == "DISAGREE"
    assert result.is_disagreement
    assert result.event is not None
    assert result.event["cnn_label"] == "NORMAL"
    assert result.event["isolation_forest_label"] == "ANOMALY"
    print("PASS: test_disagreement_cnn_normal_if_anomaly")


def test_invalid_prediction_is_rejected():
    try:
        AgreementEngine().compare(2, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid CNN prediction was not rejected.")
    print("PASS: test_invalid_prediction_is_rejected")


if __name__ == "__main__":
    test_agreement_anomaly()
    test_agreement_normal()
    test_disagreement_cnn_anomaly_if_normal()
    test_disagreement_cnn_normal_if_anomaly()
    test_invalid_prediction_is_rejected()
    print("\nALL AGREEMENT ENGINE TESTS PASSED")
