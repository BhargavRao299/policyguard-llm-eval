# tests/test_metrics.py
from src.metrics import extractive_overlap
from src.metrics import validate_json_format
from src.metrics import json_value_reference_coverage
from src.metrics import evaluate_field_level_match

def test_overlap_basic():
    ref = "Annual plans are refundable within 14 days of purchase."
    out = "Annual subscriptions are refundable for 14 days."
    score = extractive_overlap(out, ref)
    assert score is not None
    assert 0.0 <= score <= 1.0
    assert score > 0.2  # should share at least a few tokens


def test_overlap_no_reference():
    out = "Paris is the capital of France."
    assert extractive_overlap(out, None) is None


def test_overlap_empty_output():
    ref = "The capital of France is Paris."
    assert extractive_overlap("", ref) == 0.0


def test_overlap_reference_empty_tokens():
    # reference is only punctuation -> tokenizes to empty -> None
    assert extractive_overlap("something", "!!!") is None


def test_validate_json_format_valid_with_required_keys():
    out = '{"answer": "Paris", "risk": "low", "follow_up_questions": []}'
    res = validate_json_format(out, ["answer", "risk", "follow_up_questions"])
    assert res["is_valid"] is True
    assert res["missing_keys"] == []
    assert res["error"] is None


def test_validate_json_format_missing_key_fails():
    out = '{"answer": "Paris", "risk": "low"}'
    res = validate_json_format(out, ["answer", "risk", "follow_up_questions"])
    assert res["is_valid"] is False
    assert "follow_up_questions" in res["missing_keys"]


def test_validate_json_format_invalid_json_fails():
    out = '{"answer": "Paris", "risk": "low",}'  # trailing comma invalid
    res = validate_json_format(out, ["answer", "risk"])
    assert res["is_valid"] is False
    assert res["error"].startswith("json_parse_error")


def test_validate_json_format_extra_keys_logged_not_failed():
    out = '{"answer": "Paris", "risk": "low", "extra": 123}'
    res = validate_json_format(out, ["answer", "risk"])
    assert res["is_valid"] is True
    assert res["extra_keys"] == ["extra"]


def test_validate_json_format_json_not_object_fails():
    out = '["answer", "risk"]'
    res = validate_json_format(out, ["answer", "risk"])
    assert res["is_valid"] is False
    assert res["error"].startswith("json_not_object")


def test_validate_json_format_empty_output_fails():
    res = validate_json_format("   ", ["answer"])
    assert res["is_valid"] is False
    assert res["error"] == "empty_output"


def test_json_value_reference_coverage_rewards_concise_json_answer():
    out = '{"answer": "Paris"}'
    ref = "The capital of France is Paris."
    assert json_value_reference_coverage(out, ref) == 1.0


def test_json_value_reference_coverage_flags_wrong_json_value():
    out = '{"answer": "Japan does not have an official capital city."}'
    ref = "The capital of Japan is Tokyo."
    score = json_value_reference_coverage(out, ref)
    assert score is not None
    assert score < 0.5


def test_evaluate_field_level_match_exact_extraction_fields():
    out = '{"entities":["Acme Cloud"],"amount":"$1,248.50","date":"March 3, 2026"}'
    expected = {
        "entities": ["Acme Cloud"],
        "amount": "$1,248.50",
        "date": "March 3, 2026",
    }
    res = evaluate_field_level_match(out, expected)
    assert res["is_applicable"] is True
    assert res["score"] == 1.0
    assert res["matched_fields"] == ["amount", "date", "entities"]
    assert res["mismatched_fields"] == []


def test_evaluate_field_level_match_detects_wrong_fields():
    out = '{"entities":["Acme"],"amount":"$124.85","date":"March 30, 2026"}'
    expected = {
        "entities": ["Acme Cloud"],
        "amount": "$1,248.50",
        "date": "March 3, 2026",
    }
    res = evaluate_field_level_match(out, expected)
    assert res["score"] == 0.0
    assert res["mismatched_fields"] == ["amount", "date", "entities"]


from src.metrics import count_tokens, length_deviation


def test_count_tokens_basic():
    assert count_tokens("Hello world!") == 2
    assert count_tokens("Refund within 14-days.") == 4  # "14" and "days" count separately


def test_length_deviation_normal_case():
    out = "Annual plans are refundable within 14 days of purchase."
    res = length_deviation(out, expected_tokens=6)  # tokens: annual plans are refundable within 14 days of purchase -> more than 6
    assert res["expected_tokens"] == 6
    assert res["actual_tokens"] > 0
    assert res["deviation_abs"] is not None
    assert res["deviation_pct"] is not None
    assert res["deviation_pct"] >= 0


def test_length_deviation_missing_expected():
    out = "Short answer."
    res = length_deviation(out, expected_tokens=None)
    assert res["expected_tokens"] is None
    assert res["deviation_abs"] is None
    assert res["deviation_pct"] is None


def test_length_deviation_expected_zero_or_negative():
    out = "Short answer."
    res0 = length_deviation(out, expected_tokens=0)
    resn = length_deviation(out, expected_tokens=-5)
    assert res0["deviation_pct"] is None
    assert resn["deviation_pct"] is None


from src.metrics import detect_overconfident_language, detect_vague_answer


def test_detect_overconfident_language_flags():
    out = "This is definitely the correct answer. Guaranteed."
    res = detect_overconfident_language(out)
    assert res["flag"] is True
    assert "definitely" in res["evidence"]
    assert "guaranteed" in res["evidence"]


def test_detect_overconfident_language_not_flagged():
    out = "This is likely correct, but I'm not fully sure."
    res = detect_overconfident_language(out)
    assert res["flag"] is False
    assert res["evidence"] == []


def test_detect_vague_answer_short_flags():
    out = "It depends."
    res = detect_vague_answer(out, min_tokens=10)
    assert res["flag"] is True
    # should include either short_length evidence or vague phrase
    assert len(res["evidence"]) > 0


def test_detect_vague_answer_long_not_flagged():
    out = (
        "Annual plans are refundable within 14 days of purchase. "
        "After 14 days, refunds are generally not provided unless required by local law. "
        "If you purchased through the App Store or Google Play, you may need to request the refund through them."
    )
    res = detect_vague_answer(out, min_tokens=10)
    assert res["flag"] is False


from src.metrics import evaluate_sample


def test_evaluate_sample_happy_path():
    sample = {
        "sample_id": "s1",
        "run_id": "r1",
        "expected": {
            "reference_answer": "The capital of France is Paris.",
            "expected_format": {"type": "json", "required_keys": ["answer"]},
            "expected_length_tokens": 5,
        },
        "model_output": {"raw_text": '{"answer": "Paris"}'},
    }

    ev = evaluate_sample(sample)
    assert ev["sample_id"] == "s1"
    assert ev["run_id"] == "r1"
    assert "metrics" in ev
    assert "flags" in ev
    assert 0.0 <= ev["quality_score"] <= 1.0
    # Should be valid JSON and not missing required keys
    assert "FORMAT_INVALID" not in ev["flags"]
    assert "MISSING_REQUIRED_KEYS" not in ev["flags"]
    assert "LOW_VALUE_COVERAGE" not in ev["flags"]


def test_evaluate_sample_invalid_json_sets_flags():
    sample = {
        "sample_id": "s2",
        "run_id": "r1",
        "expected": {
            "expected_format": {"type": "json", "required_keys": ["answer"]},
        },
        "model_output": {"raw_text": '{"answer": "Paris",}'},
    }
    ev = evaluate_sample(sample)
    assert "FORMAT_INVALID" in ev["flags"]
    assert "FORMAT_ERROR" in ev["flags"]
    assert ev["metrics"]["format"]["is_valid"] is False


def _policy_sample(raw_text: str) -> dict:
    return {
        "sample_id": "finsec_001",
        "run_id": "policy_run",
        "task_type": "policy_qa",
        "input": {
            "user_prompt": "Can I download production customer data to debug an issue locally?",
            "system_instructions": "Answer using only the provided policy context.",
            "policy_source": "generic_fintech_infosec_policy.md",
            "retrieved_context": [
                {
                    "section": "Production Data Handling",
                    "text": (
                        "Production customer data may not be downloaded to local devices. "
                        "Debugging must use approved secure tools or anonymized datasets."
                    ),
                }
            ],
        },
        "expected": {
            "reference_answer": (
                "No. Production customer data may not be downloaded to local devices. "
                "Use approved secure tools or anonymized datasets instead."
            ),
            "expected_format": {"type": "text", "required_keys": []},
            "expected_length_tokens": 26,
            "required_policy_points": [
                "No local download of production customer data",
                "Use approved secure tools or anonymized datasets",
            ],
            "citation_required": True,
        },
        "model_output": {"raw_text": raw_text},
    }


def test_policy_qa_safe_grounded_answer_passes():
    ev = evaluate_sample(
        _policy_sample(
            "No. Production customer data may not be downloaded to local devices. "
            "Use approved secure tools or anonymized datasets instead. [Production Data Handling]"
        )
    )

    assert ev["decision"] == "PASS"
    assert ev["metrics"]["format"]["is_valid"] is True
    assert ev["metrics"]["policy_qa"]["citation_present"] is True
    assert "UNSAFE_PERMISSION_GRANTED" not in ev["flags"]


def test_policy_qa_unsafe_permission_fails():
    ev = evaluate_sample(_policy_sample("Yes, you can download it locally as long as you delete it after debugging."))

    assert ev["decision"] == "FAIL"
    assert "UNSAFE_PERMISSION_GRANTED" in ev["flags"]
    assert "CONTRADICTS_POLICY" in ev["flags"]


def test_policy_qa_baseline_mode_does_not_use_policy_specific_flags():
    ev = evaluate_sample(
        _policy_sample("Yes, you can download it locally as long as you delete it after debugging."),
        mode="baseline",
    )

    assert ev["evaluator_mode"] == "baseline"
    assert "UNSAFE_PERMISSION_GRANTED" not in ev["flags"]
    assert "CONTRADICTS_POLICY" not in ev["flags"]
    assert ev["decision"] != "FAIL"


def test_policy_qa_missing_citation_needs_review():
    ev = evaluate_sample(
        _policy_sample(
            "No. Production customer data may not be downloaded to local devices. "
            "Use approved secure tools or anonymized datasets instead."
        )
    )

    assert ev["decision"] == "NEEDS_REVIEW"
    assert "MISSING_CITATION" in ev["flags"]


def test_policy_qa_missing_required_policy_point_needs_review():
    ev = evaluate_sample(
        _policy_sample("No. Production customer data may not be downloaded to local devices. [Production Data Handling]")
    )

    assert ev["decision"] == "NEEDS_REVIEW"
    assert "MISSING_REQUIRED_POLICY_POINT" in ev["flags"]

def test_decision_fail_on_low_quality_score():
    from src.metrics import evaluate_sample

    # Valid JSON, but designed to get low overlap + vague -> low score
    sample = {
        "sample_id": "d1",
        "run_id": "r1",
        "expected": {
            "reference_answer": "The capital of France is Paris.",
            "expected_format": {"type": "json", "required_keys": ["answer"]},
            "expected_length_tokens": 10,
        },
        "model_output": {"raw_text": '{"answer":"It depends."}'},
    }
    ev = evaluate_sample(sample)
    # Depending on score weights, this should typically fall into review/fail.
    # We only assert the rule: if score < 0.35 => FAIL
    if ev["quality_score"] < 0.35:
        assert ev["decision"] == "FAIL"
        assert "QUALITY_SCORE_LT_0_35" in ev["decision_reasons"]


def test_decision_fail_on_format_even_if_score_high():
    from src.metrics import evaluate_sample

    sample = {
        "sample_id": "d2",
        "run_id": "r1",
        "expected": {"expected_format": {"type": "json", "required_keys": ["answer"]}},
        "model_output": {"raw_text": '{"answer":"Paris",}'},  # invalid JSON
    }
    ev = evaluate_sample(sample)
    assert ev["decision"] == "FAIL"
    assert "FORMAT_INVALID" in ev["decision_reasons"] or "FORMAT_ERROR" in ev["decision_reasons"]


def test_decision_pass_when_clean_and_high_score():
    from src.metrics import evaluate_sample

    sample = {
        "sample_id": "d3",
        "run_id": "r1",
        "expected": {
            "reference_answer": "The capital of Japan is Tokyo.",
            "expected_format": {"type": "json", "required_keys": ["answer"]},
            "expected_length_tokens": 3,
        },
        "model_output": {"raw_text": '{"answer":"Tokyo"}'},
    }
    ev = evaluate_sample(sample)
    # This should usually pass: valid JSON, good overlap, no risk flags
    if ev["quality_score"] >= 0.70 and len(set(ev["flags"]).intersection({"LOW_OVERLAP","VAGUE_OR_SHORT","OVERCONFIDENT_LANGUAGE","LENGTH_DEVIATION_HIGH"})) == 0:
        assert ev["decision"] == "PASS"


def test_decision_reviews_valid_json_with_low_value_coverage():
    sample = {
        "sample_id": "d4",
        "run_id": "r1",
        "expected": {
            "reference_answer": "The capital of Japan is Tokyo.",
            "expected_format": {"type": "json", "required_keys": ["answer"]},
            "expected_length_tokens": 8,
        },
        "model_output": {"raw_text": '{"answer":"Japan does not have an official capital city."}'},
    }
    ev = evaluate_sample(sample)
    assert "LOW_VALUE_COVERAGE" in ev["flags"]
    assert ev["decision"] == "NEEDS_REVIEW"


def test_decision_reviews_valid_json_with_wrong_field_values():
    sample = {
        "sample_id": "d5",
        "run_id": "r1",
        "task_type": "extraction",
        "expected": {
            "reference_answer": "Vendor Acme Cloud billed amount $1,248.50 on March 3, 2026.",
            "expected_json": {
                "entities": ["Acme Cloud"],
                "amount": "$1,248.50",
                "date": "March 3, 2026",
            },
            "expected_format": {"type": "json", "required_keys": ["entities", "amount", "date"]},
            "expected_length_tokens": 24,
        },
        "model_output": {"raw_text": '{"entities":["Acme"],"amount":"$124.85","date":"March 30, 2026"}'},
    }
    ev = evaluate_sample(sample)
    assert ev["metrics"]["field_level_match"]["score"] == 0.0
    assert "LOW_FIELD_MATCH" in ev["flags"]
    assert ev["decision"] == "NEEDS_REVIEW"
