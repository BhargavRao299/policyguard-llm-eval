from __future__ import annotations

from dataclasses import dataclass
from typing import Any

GOLD_REVIEW_LABELS = {"CORRECT", "PARTIALLY_CORRECT", "INCORRECT", "UNUSABLE"}
EXPECTED_DECISIONS = {"PASS", "NEEDS_REVIEW", "FAIL"}
RISK_LEVELS = {"low", "medium", "high", "critical"}
RETRIEVAL_QUALITIES = {
    "full_match",
    "partial_match",
    "wrong_section",
    "missing_context",
    "conflicting_context",
}


@dataclass(frozen=True)
class ValidationIssue:
    sample_id: str
    field: str
    message: str

    def format(self) -> str:
        return f"{self.sample_id}: {self.field}: {self.message}"


def _sample_label(sample: dict[str, Any], index: int) -> str:
    sample_id = sample.get("sample_id")
    if sample_id:
        return str(sample_id)
    return f"row_{index}"


def _add_issue(
    issues: list[ValidationIssue],
    sample_id: str,
    field: str,
    message: str,
) -> None:
    issues.append(ValidationIssue(sample_id=sample_id, field=field, message=message))


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_sample(sample: dict[str, Any], index: int = 1) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    sample_id = _sample_label(sample, index)

    if not _is_non_empty_string(sample.get("sample_id")):
        _add_issue(issues, sample_id, "sample_id", "must be a non-empty string")
    if not _is_non_empty_string(sample.get("run_id")):
        _add_issue(issues, sample_id, "run_id", "must be a non-empty string")
    if sample.get("gold_review_label") not in GOLD_REVIEW_LABELS:
        _add_issue(
            issues,
            sample_id,
            "gold_review_label",
            f"must be one of {sorted(GOLD_REVIEW_LABELS)}",
        )
    if sample.get("expected_decision") not in EXPECTED_DECISIONS:
        _add_issue(
            issues,
            sample_id,
            "expected_decision",
            f"must be one of {sorted(EXPECTED_DECISIONS)}",
        )
    if "retrieval_quality" in sample and sample.get("retrieval_quality") not in RETRIEVAL_QUALITIES:
        _add_issue(
            issues,
            sample_id,
            "retrieval_quality",
            f"must be one of {sorted(RETRIEVAL_QUALITIES)} when present",
        )

    input_obj = sample.get("input")
    if not isinstance(input_obj, dict):
        _add_issue(issues, sample_id, "input", "must be an object")
    else:
        if not _is_non_empty_string(input_obj.get("user_prompt")):
            _add_issue(issues, sample_id, "input.user_prompt", "must be a non-empty string")
        if not _is_non_empty_string(input_obj.get("system_instructions")):
            _add_issue(issues, sample_id, "input.system_instructions", "must be a non-empty string")

    expected = sample.get("expected")
    if not isinstance(expected, dict):
        _add_issue(issues, sample_id, "expected", "must be an object")
    else:
        expected_format = expected.get("expected_format")
        if not isinstance(expected_format, dict):
            _add_issue(issues, sample_id, "expected.expected_format", "must be an object")
        else:
            expected_type = expected_format.get("type")
            if expected_type not in {"json", "text"}:
                _add_issue(issues, sample_id, "expected.expected_format.type", "must be 'json' or 'text'")
            required_keys = expected_format.get("required_keys")
            if not isinstance(required_keys, list):
                _add_issue(issues, sample_id, "expected.expected_format.required_keys", "must be a list")
            elif expected_type == "json" and not required_keys:
                _add_issue(issues, sample_id, "expected.expected_format.required_keys", "must be a non-empty list")
            elif not all(_is_non_empty_string(key) for key in required_keys):
                _add_issue(
                    issues,
                    sample_id,
                    "expected.expected_format.required_keys",
                    "all keys must be non-empty strings",
                )

        if "expected_json" in expected and not isinstance(expected.get("expected_json"), dict):
            _add_issue(issues, sample_id, "expected.expected_json", "must be an object when present")
        if "required_policy_points" in expected:
            required_policy_points = expected.get("required_policy_points")
            if not isinstance(required_policy_points, list) or not required_policy_points:
                _add_issue(issues, sample_id, "expected.required_policy_points", "must be a non-empty list when present")
            elif not all(_is_non_empty_string(point) for point in required_policy_points):
                _add_issue(issues, sample_id, "expected.required_policy_points", "all points must be non-empty strings")
        if "citation_required" in expected and not isinstance(expected.get("citation_required"), bool):
            _add_issue(issues, sample_id, "expected.citation_required", "must be a boolean when present")
        if "risk_level" in expected and str(expected.get("risk_level")).lower() not in RISK_LEVELS:
            _add_issue(
                issues,
                sample_id,
                "expected.risk_level",
                f"must be one of {sorted(RISK_LEVELS)} when present",
            )
        if "reference_answer" in expected and not _is_non_empty_string(expected.get("reference_answer")):
            _add_issue(issues, sample_id, "expected.reference_answer", "must be a non-empty string when present")
        expected_length = expected.get("expected_length_tokens")
        if expected_length is not None and (
            not isinstance(expected_length, int) or expected_length <= 0
        ):
            _add_issue(issues, sample_id, "expected.expected_length_tokens", "must be a positive integer when present")

    model_output = sample.get("model_output")
    if not isinstance(model_output, dict):
        _add_issue(issues, sample_id, "model_output", "must be an object")
    elif not _is_non_empty_string(model_output.get("raw_text")):
        _add_issue(issues, sample_id, "model_output.raw_text", "must be a non-empty string")

    return issues


def validate_samples(samples: list[dict[str, Any]]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    seen_ids: set[str] = set()

    for index, sample in enumerate(samples, start=1):
        issues.extend(validate_sample(sample, index=index))
        sample_id = sample.get("sample_id")
        if _is_non_empty_string(sample_id):
            normalized_id = str(sample_id)
            if normalized_id in seen_ids:
                _add_issue(issues, normalized_id, "sample_id", "must be unique within the run")
            seen_ids.add(normalized_id)

    return issues


def raise_for_validation_issues(issues: list[ValidationIssue], max_examples: int = 10) -> None:
    if not issues:
        return

    examples = "\n".join(f"  - {issue.format()}" for issue in issues[:max_examples])
    remaining = len(issues) - max_examples
    suffix = f"\n  ... and {remaining} more issue(s)" if remaining > 0 else ""
    raise ValueError(f"Sample validation failed with {len(issues)} issue(s):\n{examples}{suffix}")
