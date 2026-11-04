"""
Tests for SENTINEL Tiebreaker Agent.

These tests DO NOT call an external LLM and DO NOT require API keys.
They verify:
    1. Tiebreaker context construction
    2. Top-3 case limiting
    3. JSON response parsing
    4. Safe UNCERTAIN fallback for non-JSON output

Run:
    python test_tiebreaker_agent.py
"""

from src.tiebreaker_agent import TiebreakerAgent
import sys
import types


def sample_event():
    return {
        "cnn_prediction": 1,
        "cnn_label": "ANOMALY",
        "cnn_score": 0.87,
        "cnn_evidence": {
            "anomaly_probability": 0.87,
            "normal_probability": 0.13,
            "predicted_class_probability": 0.87,
            "threshold": 0.205,
            "score_definition": "sigmoid(calibrated_logit)=P(ANOMALY)",
        },
        "isolation_forest_prediction": 0,
        "isolation_forest_label": "NORMAL",
        "isolation_forest_evidence": {
            "decision_function": 0.067726,
            "score_method": "sklearn.decision_function",
            "score_direction": "lower_is_more_anomalous",
            "prediction_threshold": 0.0,
        },
        "timestamp": "2026-09-29T10:00:00",
        "operating_condition": "normal",
        "dataset_info": {"dataset": "SKAB", "experiment": "valve1/1.csv"},
        "features": [[0.1, 0.2, 0.3]],
        "sensor_window": [[0.1, 0.2, 0.3]],
    }


def sample_cases():
    return [
        {
            "case_id": "case_1",
            "distance": 0.10,
            "metadata": {"resolved_diagnosis": "Bearing degradation"},
            "document": "historical bearing case",
        },
        {
            "case_id": "case_2",
            "distance": 0.20,
            "metadata": {"resolved_diagnosis": "Sensor anomaly"},
            "document": "historical sensor case",
        },
        {
            "case_id": "case_3",
            "distance": 0.30,
            "metadata": {"resolved_diagnosis": "Normal variation"},
            "document": "historical normal case",
        },
        {
            "case_id": "case_4",
            "distance": 0.40,
            "metadata": {"resolved_diagnosis": "Other"},
            "document": "fourth case should not enter top 3",
        },
    ]


def large_event():
    event = sample_event()
    event["features"] = [[float(i), float(i + 1)] for i in range(500)]
    event["sensor_window"] = [
        [float(i), float(i % 7), float(i % 13)]
        for i in range(3000)
    ]
    return event


def large_cases():
    cases = sample_cases()
    for index, case in enumerate(cases):
        case["metadata"] = {
            "resolved_diagnosis": case["metadata"]["resolved_diagnosis"],
            "resolution": "Resolved by HITL",
            "nested": {
                "raw": ["metadata value " * 20 for _ in range(200)]
            },
        }
        case["document"] = (
            f"historical case {index} "
            + ("long evidence text " * 1000)
        )
    return cases


class FakeRateLimitError(Exception):
    status_code = 429


class FakeRequestTooLargeError(Exception):
    status_code = 413


def main():
    agent = TiebreakerAgent(
        groq_api_key=None,
    )

    prompt = agent.build_prompt(
        sample_event(),
        sample_cases(),
    )

    assert "CURRENT DISAGREEMENT" in prompt
    assert "TOP HISTORICAL CASES" in prompt
    assert "case_1" in prompt
    assert "case_2" in prompt
    assert "case_3" in prompt
    assert "case_4" not in prompt
    assert "sensor_window" in prompt
    assert "summary_type" in prompt
    assert "raw_values_included" in prompt
    print("PASS: tiebreaker context contains current case and top-3 cases")

    compact_prompt = agent.build_prompt(large_event(), large_cases())
    assert len(compact_prompt) < 26000
    assert "window_length" in compact_prompt
    assert "per_channel" in compact_prompt
    assert "document_excerpt" in compact_prompt
    assert "long evidence text " * 100 not in compact_prompt
    assert "metadata value " * 100 not in compact_prompt
    estimated = agent.estimate_tokens(
        "You are a predictive-maintenance decision-support assistant. "
        "Return only the requested JSON.\n" + compact_prompt
    )
    assert estimated <= (
        agent.prompt_token_budget - agent.prompt_safety_margin
    )
    print("PASS: large windows and historical cases are bounded")

    constrained = TiebreakerAgent(groq_api_key="fake")
    constrained.prompt_token_budget = 1300
    constrained.prompt_safety_margin = 100
    constrained.max_document_chars = 500
    constrained.max_metadata_chars = 500
    constrained_prompt, constrained_cases = constrained._build_budgeted_prompt(
        large_event(),
        large_cases(),
    )
    assert len(constrained_cases) < 3
    assert constrained.estimate_tokens(
        "You are a predictive-maintenance decision-support assistant. "
        "Return only the requested JSON.\n" + constrained_prompt
    ) <= 1200
    print("PASS: historical context is reduced progressively")

    parsed = agent._parse_response(
        '{"recommendation":"ANOMALY",'
        '"detector_predictions":{"cnn":"ANOMALY","isolation_forest":"NORMAL"},'
        '"rationale":"CNN indicates an anomaly.",'
        '"uncertainty":"MEDIUM",'
        '"historical_evidence_status":"INSUFFICIENT_HISTORICAL_EVIDENCE",'
        '"evidence_references":[]}'
        ,
        expected_detector_predictions={
            "cnn": "ANOMALY",
            "isolation_forest": "NORMAL",
        },
    )

    assert parsed["recommendation"] == "ANOMALY"
    assert "CNN" in parsed["rationale"]
    assert parsed["historical_evidence_status"] == "INSUFFICIENT_HISTORICAL_EVIDENCE"
    print("PASS: JSON response parsing")

    fallback = agent._parse_response(
        "The available evidence is insufficient."
    )

    assert fallback["recommendation"] == "UNCERTAIN"
    assert fallback["validation_error"] == "INVALID_JSON"
    print("PASS: non-JSON response safely becomes UNCERTAIN")

    malformed = agent._parse_response('{"recommendation":"SAFE"}')
    assert malformed["recommendation"] == "UNCERTAIN"
    assert malformed["response_valid"] is False
    print("PASS: malformed recommendation safely becomes UNCERTAIN")

    missing = agent.resolve(sample_event(), sample_cases())
    assert missing.recommendation == "UNCERTAIN"
    assert missing.response_status.startswith("API_ERROR:")
    print("PASS: missing Groq configuration is handled safely")

    api_agent = TiebreakerAgent(groq_api_key="fake")

    def raise_rate_limit(_prompt):
        raise FakeRateLimitError("TPM limit exceeded")

    api_agent._call_groq = raise_rate_limit
    failed = api_agent.resolve(sample_event(), sample_cases())
    assert failed.recommendation == "UNCERTAIN"
    assert failed.response_status == "API_ERROR:rate limit or token quota"
    print("PASS: rate-limit failures are distinguishable")

    def raise_too_large(_prompt):
        raise FakeRequestTooLargeError("Request too large")

    api_agent._call_groq = raise_too_large
    failed = api_agent.resolve(sample_event(), sample_cases())
    assert failed.recommendation == "UNCERTAIN"
    assert failed.response_status == "API_ERROR:oversized request"
    print("PASS: oversized-request failures are distinguishable")

    def successful_call(_prompt):
        return (
            '{"recommendation":"ANOMALY",'
            '"detector_predictions":{"cnn":"ANOMALY","isolation_forest":"NORMAL"},'
            '"rationale":"Detector disagreement favors CNN.",'
            '"uncertainty":"MEDIUM",'
            '"historical_evidence_status":"INSUFFICIENT_HISTORICAL_EVIDENCE",'
            '"evidence_references":[]}'
        )

    api_agent._call_groq = successful_call
    result = api_agent.resolve(sample_event(), sample_cases())
    assert result.recommendation == "ANOMALY"
    assert result.provider == "groq"
    assert result.model == "openai/gpt-oss-120b"
    assert len(result.historical_cases) == 3
    assert "Historical evidence status" in result.rationale
    assert result.response_valid is True
    print("PASS: successful Tiebreaker result remains compatible")

    class FakeMessage:
        content = (
            '{"recommendation":"ANOMALY",'
            '"detector_predictions":{"cnn":"ANOMALY","isolation_forest":"NORMAL"},'
            '"rationale":"The detectors disagree.",'
            '"uncertainty":"HIGH",'
            '"historical_evidence_status":"INSUFFICIENT_HISTORICAL_EVIDENCE",'
            '"evidence_references":[]}'
        )
        reasoning = "internal reasoning must not be parsed as the answer"

    class FakeChoice:
        message = FakeMessage()
        finish_reason = "stop"

    class FakeUsage:
        prompt_tokens = 100
        completion_tokens = 80
        total_tokens = 180

    class FakeResponse:
        choices = [FakeChoice()]
        usage = FakeUsage()

    captured = {}
    api_agent._call_groq = lambda prompt: captured.update(
        {"prompt": prompt}
    ) or {
        "content": FakeMessage.content,
        "finish_reason": "stop",
        "response_length": len(FakeMessage.content),
        "reasoning_length": len(FakeMessage.reasoning),
        "usage": {"prompt_tokens": 100, "completion_tokens": 80},
    }
    complete = api_agent.resolve(sample_event(), sample_cases())
    assert complete.response_valid is True
    assert complete.finish_reason == "stop"
    assert complete.usage["completion_tokens"] == 80
    print("PASS: complete content is accepted and reasoning is ignored")

    request_capture = {}

    class FakeCompletions:
        def create(self, **kwargs):
            request_capture.update(kwargs)
            return FakeResponse()

    fake_groq = types.ModuleType("groq")
    fake_groq.Groq = lambda api_key: types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=FakeCompletions())
    )
    previous_groq = sys.modules.get("groq")
    sys.modules["groq"] = fake_groq
    try:
        TiebreakerAgent._call_groq(api_agent, "minimal disagreement prompt")
    finally:
        if previous_groq is None:
            sys.modules.pop("groq", None)
        else:
            sys.modules["groq"] = previous_groq
    assert request_capture["model"] == "openai/gpt-oss-120b"
    assert request_capture["reasoning_effort"] == "low"
    assert request_capture["max_completion_tokens"] == 2048
    assert request_capture["response_format"] == {"type": "json_object"}
    assert request_capture["messages"][0]["role"] == "system"
    print("PASS: restored request parameters match working smoke path")

    api_agent._call_groq = lambda _prompt: {
        "content": "",
        "finish_reason": "stop",
        "response_length": 0,
    }
    empty = api_agent.resolve(sample_event(), sample_cases())
    assert empty.recommendation == "UNCERTAIN"
    assert empty.validation_error == "EMPTY_RESPONSE"

    api_agent._call_groq = lambda _prompt: {
        "content": '{"recommendation":"ANOMALY"',
        "finish_reason": "length",
        "response_length": 25,
    }
    truncated = api_agent.resolve(sample_event(), sample_cases())
    assert truncated.recommendation == "UNCERTAIN"
    assert truncated.finish_reason == "length"
    assert truncated.validation_error == "INVALID_JSON"
    print("PASS: empty and truncated responses remain UNCERTAIN")

    disagreement_prompt = agent.build_prompt(
        {
            **sample_event(),
            "cnn_prediction": 1,
            "cnn_label": "ANOMALY",
            "cnn_score": 0.3276,
            "isolation_forest_prediction": 0,
            "isolation_forest_label": "NORMAL",
            "cnn_evidence": {
                "anomaly_probability": 0.3276,
                "normal_probability": 0.6724,
                "predicted_class_probability": 0.6724,
                "threshold": 0.205,
            },
            "isolation_forest_evidence": {
                "decision_function": 0.067726,
                "prediction_threshold": 0.0,
                "score_method": "sklearn.decision_function",
            },
        },
        [],
    )
    assert '"label": "ANOMALY"' in disagreement_prompt
    assert '"label": "NORMAL"' in disagreement_prompt
    assert "probability or confidence" in disagreement_prompt
    assert '"detector_predictions"' in disagreement_prompt
    print("PASS: disagreement prompt preserves detector semantics")

    print("\nALL TIEBREAKER TESTS PASSED")


if __name__ == "__main__":
    main()
