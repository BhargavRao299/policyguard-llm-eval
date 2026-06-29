import pytest

from src.generate_samples import generate_samples
from src.validation import raise_for_validation_issues, validate_sample, validate_samples


def test_generated_sample_validates_cleanly():
    sample = generate_samples(run_id="test_run", n=1, seed=11)[0]

    assert validate_sample(sample) == []


def test_policy_text_sample_validates_cleanly():
    sample = {
        "sample_id": "policy_1",
        "run_id": "run_1",
        "task_type": "policy_qa",
        "gold_review_label": "CORRECT",
        "expected_decision": "PASS",
        "retrieval_quality": "full_match",
        "input": {
            "user_prompt": "Can I download production data?",
            "system_instructions": "Answer using policy context.",
            "policy_source": "generic_fintech_infosec_policy.md",
            "retrieved_context": [{"section": "Production Data Handling", "text": "Production data may not be downloaded."}],
        },
        "expected": {
            "reference_answer": "No. Production data may not be downloaded.",
            "expected_format": {"type": "text", "required_keys": []},
            "expected_length_tokens": 8,
            "required_policy_points": ["No production data download"],
            "citation_required": True,
        },
        "model_output": {"raw_text": "No. Production data may not be downloaded. [Production Data Handling]"},
    }

    assert validate_sample(sample) == []


def test_validate_sample_reports_missing_required_fields():
    issues = validate_sample(
        {
            "sample_id": "",
            "run_id": "run_1",
            "gold_review_label": "MAYBE",
            "expected_decision": "AUTO_APPROVE",
            "input": {"user_prompt": "Prompt", "system_instructions": ""},
            "expected": {
                "expected_format": {"type": "json", "required_keys": []},
                "expected_length_tokens": 0,
            },
            "model_output": {"raw_text": ""},
        }
    )

    issue_fields = {issue.field for issue in issues}
    assert "sample_id" in issue_fields
    assert "gold_review_label" in issue_fields
    assert "expected_decision" in issue_fields
    assert "input.system_instructions" in issue_fields
    assert "expected.expected_format.required_keys" in issue_fields
    assert "expected.expected_length_tokens" in issue_fields
    assert "model_output.raw_text" in issue_fields


def test_validate_samples_reports_duplicate_ids():
    sample = generate_samples(run_id="test_run", n=1, seed=11)[0]
    duplicate = dict(sample)

    issues = validate_samples([sample, duplicate])

    assert any(issue.field == "sample_id" and "unique" in issue.message for issue in issues)


def test_raise_for_validation_issues_includes_examples():
    issues = validate_sample({"sample_id": "bad"})

    with pytest.raises(ValueError) as exc:
        raise_for_validation_issues(issues)

    message = str(exc.value)
    assert "Sample validation failed" in message
    assert "bad: run_id" in message
