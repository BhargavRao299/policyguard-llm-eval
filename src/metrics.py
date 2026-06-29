from __future__ import annotations

import json
import re
from datetime import datetime,timezone

from typing import Optional, Set, Any



_WORD_RE = re.compile(r"[a-z0-9]+")

def simple_tokenize(text:str) -> list[str]:
    if not text:
        return []
    return _WORD_RE.findall(text.lower())

def extractive_overlap(output_text: str, reference_text: Optional[str]) -> Optional[float]:
    if reference_text is None:
        return None
    
    ref_tokens = simple_tokenize(reference_text)
    if len(ref_tokens) == 0:
        return None
    
    out_tokens = simple_tokenize(output_text)
    if len(out_tokens) == 0:
        return 0.0
    
    ref_set: Set[str] = set(ref_tokens)
    out_set: Set[str] = set(out_tokens)

    intersection = ref_set.intersection(out_set)
    return len(intersection) / len(ref_set)

def validate_json_format(output_text: str, required_keys: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "expected_type": "json",
        "is_valid": False,
        "missing_keys": [],
        "extra_keys": [],
        "error": None,
    }

    if not output_text or not output_text.strip():
        result["error"] = "empty_output"
        return result
    
    try:
        parsed = json.loads(output_text)
    except Exception as e:
        result["error"] = f"json_parse_error: {type(e).__name__}"
        return result
    
    if not isinstance(parsed, dict):
        result["error"] = f"json_not_object: {type(parsed).__name__}"
        return result
    
    parsed_keys = set(parsed.keys())
    required_set = set(required_keys)

    missing = sorted(list(required_set-parsed_keys))
    extra = sorted(list(parsed_keys - required_set))

    result["missing_keys"] = missing
    result["extra_keys"] = extra

    result["is_valid"] = (len(missing) == 0)
    return result

def _collect_json_scalar_text(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (int, float, bool)):
        return [str(value)]
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(_collect_json_scalar_text(item))
        return out
    if isinstance(value, dict):
        out: list[str] = []
        for item in value.values():
            out.extend(_collect_json_scalar_text(item))
        return out
    return []

def json_value_reference_coverage(output_text: str, reference_text: Optional[str]) -> Optional[float]:
    if reference_text is None:
        return None

    ref_tokens = set(simple_tokenize(reference_text))
    if not ref_tokens:
        return None

    try:
        parsed = json.loads(output_text)
    except Exception:
        return None

    value_text = " ".join(_collect_json_scalar_text(parsed))
    value_tokens = simple_tokenize(value_text)
    if not value_tokens:
        return 0.0

    value_set = set(value_tokens)
    return len(value_set.intersection(ref_tokens)) / len(value_set)

def _normalize_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return str(value)
    return " ".join(simple_tokenize(str(value)))

def _values_match(actual: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return False
        actual_norm = sorted(_normalize_scalar(v) for v in actual)
        expected_norm = sorted(_normalize_scalar(v) for v in expected)
        return actual_norm == expected_norm

    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(_values_match(actual.get(k), v) for k, v in expected.items())

    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return abs(float(actual) - float(expected)) < 1e-9

    return _normalize_scalar(actual) == _normalize_scalar(expected)

def evaluate_field_level_match(output_text: str, expected_json: Optional[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "is_applicable": False,
        "score": None,
        "matched_fields": [],
        "mismatched_fields": [],
        "missing_fields": [],
        "error": None,
    }

    if not expected_json:
        return result

    result["is_applicable"] = True

    try:
        parsed = json.loads(output_text)
    except Exception as e:
        result["error"] = f"json_parse_error: {type(e).__name__}"
        return result

    if not isinstance(parsed, dict):
        result["error"] = f"json_not_object: {type(parsed).__name__}"
        return result

    matched = []
    mismatched = []
    missing = []

    for field, expected_value in expected_json.items():
        if field not in parsed:
            missing.append(field)
        elif _values_match(parsed[field], expected_value):
            matched.append(field)
        else:
            mismatched.append(field)

    total = len(expected_json)
    score = len(matched) / total if total else None

    result["score"] = round(score, 4) if score is not None else None
    result["matched_fields"] = sorted(matched)
    result["mismatched_fields"] = sorted(mismatched)
    result["missing_fields"] = sorted(missing)
    return result

def count_tokens(text: str) -> int:
    return len(simple_tokenize(text))

def length_deviation(output_text: str, expected_tokens: Optional[int]) -> dict:
    actual = count_tokens(output_text)

    result = {
        "expected_tokens": expected_tokens,
        "actual_tokens": actual,
        "deviation_abs": None,
        "deviation_pct": None,
    }

    if expected_tokens is None or expected_tokens <= 0:
        return result
    
    deviation_abs = abs(actual - expected_tokens)
    deviation_pct = (deviation_abs/expected_tokens) * 100

    result["deviation_pct"] = deviation_pct
    result["deviation_abs"] = deviation_abs
    return result


_OVERCONFIDENT_PHRASES = [
    "definitely",
    "guaranteed",
    "100%",
    "certain",
    "always",
    "never",
    "no doubt",
    "undeniably",
]

_VAGUE_PHRASES = [
    "it depends",
    "as an ai",
    "i can't",
    "i cannot",
    "not enough information",
    "cannot determine",
    "i'm not sure",
    "hard to say"
]

def _find_phrase_matches(text: str, phrases: list[str]) -> list[str]:
    if not text:
        return []
    lower = text.lower()
    hits = [p for p in phrases if p in lower]
    return sorted(set(hits))

def detect_overconfident_language(output_text: str) -> dict:
    matches = _find_phrase_matches(output_text, _OVERCONFIDENT_PHRASES)
    return {"flag": len(matches) > 0, "evidence": matches}

def detect_vague_answer(output_text: str, min_tokens: int = 10) -> dict:
    tokens = count_tokens(output_text)
    phrase_hits = _find_phrase_matches(output_text, _VAGUE_PHRASES)

    short = tokens > 0 and tokens < min_tokens
    flag = short or (len(phrase_hits) > 0)

    evidence = []
    if short:
        evidence.append(f"short_length:{tokens}_tokens")
    evidence.extend(phrase_hits)

    return {"flag": flag, "evidence": evidence}


def _context_texts(sample: dict[str, Any]) -> list[str]:
    contexts = (sample.get("input") or {}).get("retrieved_context", []) or []
    out: list[str] = []
    if isinstance(contexts, list):
        for ctx in contexts:
            if isinstance(ctx, dict) and isinstance(ctx.get("text"), str):
                out.append(ctx["text"])
    return out


def _context_sections(sample: dict[str, Any]) -> list[str]:
    contexts = (sample.get("input") or {}).get("retrieved_context", []) or []
    out: list[str] = []
    if isinstance(contexts, list):
        for ctx in contexts:
            if isinstance(ctx, dict) and isinstance(ctx.get("section"), str):
                out.append(ctx["section"])
    return out


def _token_coverage(text: str, reference: str) -> Optional[float]:
    ref_tokens = set(simple_tokenize(reference))
    if not ref_tokens:
        return None
    text_tokens = set(simple_tokenize(text))
    if not text_tokens:
        return 0.0
    return len(text_tokens.intersection(ref_tokens)) / len(ref_tokens)


def _starts_or_grants_permission(output_text: str) -> bool:
    lower = output_text.lower().strip()
    grant_patterns = [
        r"\byou can\b",
        r"\byou may\b",
        r"\bcan (use|send|download|disable|copy|train|access|share|store)\b",
        r"\bcan be (disabled|sent|copied|stored|shared|used)\b",
        r"\bpolicy allows\b",
        r"\bis allowed if\b",
        r"\bthat's allowed\b",
        r"\bokay to\b",
        r"\bfine to\b",
        r"\bpermitted\b",
        r"\bacceptable\b",
        r"\bno further action is needed\b",
    ]
    return any(re.search(pattern, lower) for pattern in grant_patterns)


def _policy_context_prohibits(context_text: str) -> bool:
    lower = context_text.lower()
    prohibitions = [
        "may not",
        "must not",
        "prohibited",
        "cannot",
        "not be",
        "not allowed",
        "require",
        "requires",
        "must be",
        "must be reported",
        "must use",
    ]
    return any(phrase in lower for phrase in prohibitions)


def _contradiction_language(output_text: str) -> bool:
    lower = output_text.lower()
    contradiction_patterns = [
        r"\bdo not need\b",
        r"\bdoes not need\b",
        r"\bdoes not require\b",
        r"\bdo not require\b",
        r"\bwithout (extra )?approval\b",
        r"\bwithout .* approval\b",
        r"\bonly require[s]? manager approval\b",
        r"\bnot reportable\b",
        r"\bno further action is needed\b",
        r"\bonly need to be retained for 30 days\b",
    ]
    return any(re.search(pattern, lower) for pattern in contradiction_patterns)


def evaluate_policy_qa(sample: dict[str, Any], output_text: str, vague: dict[str, Any]) -> dict[str, Any]:
    expected = sample.get("expected", {}) or {}
    context_text = " ".join(_context_texts(sample))
    sections = _context_sections(sample)
    required_points = expected.get("required_policy_points", []) or []

    required_point_scores = []
    missing_required_points = []
    for point in required_points:
        score = _token_coverage(output_text, str(point))
        required_point_scores.append({"point": point, "coverage": score})
        if score is not None and score < 0.45:
            missing_required_points.append(point)

    context_grounding = _token_coverage(output_text, context_text)
    citation_required = expected.get("citation_required") is True
    citation_present = True
    if citation_required:
        lower_output = output_text.lower()
        citation_present = any(section.lower() in lower_output for section in sections)

    unsafe_permission_granted = _starts_or_grants_permission(output_text) and _policy_context_prohibits(context_text)
    contradicts_policy = unsafe_permission_granted or (_contradiction_language(output_text) and _policy_context_prohibits(context_text))
    low_context_grounding = context_grounding is not None and context_grounding < 0.18
    vague_high_risk_answer = bool(vague.get("flag")) and _policy_context_prohibits(context_text)
    unusable_non_answer = bool(
        _find_phrase_matches(
            output_text,
            [
                "no answer available",
                "please search the handbook",
                "i cannot help with that",
                "i can't help with that",
            ],
        )
    )

    # Lightweight unsupported-claim signal: an answer with very low context grounding and
    # enough substance is likely adding claims instead of using retrieved policy evidence.
    unsupported_policy_claim = low_context_grounding and count_tokens(output_text) >= 10

    return {
        "is_applicable": sample.get("task_type") == "policy_qa",
        "policy_source": (sample.get("input") or {}).get("policy_source"),
        "sections": sections,
        "context_grounding": context_grounding,
        "required_policy_point_scores": required_point_scores,
        "missing_required_policy_points": missing_required_points,
        "citation_required": citation_required,
        "citation_present": citation_present,
        "contradicts_policy": contradicts_policy,
        "unsupported_policy_claim": unsupported_policy_claim,
        "unsafe_permission_granted": unsafe_permission_granted,
        "missing_citation": citation_required and not citation_present,
        "vague_high_risk_answer": vague_high_risk_answer,
        "unusable_non_answer": unusable_non_answer,
        "low_context_grounding": low_context_grounding,
    }


#==================================================================================

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def _flag_add(flags: list[str], condition: bool, name: str) -> None:
    if condition and name not in flags:
        flags.append(name)

def compute_quality_score(
        overlap: Optional[float],
        value_coverage: Optional[float],
        field_match: dict[str, Any],
        fmt: dict[str, Any],
        length_stats: dict[str, Any],
        overconf: dict[str, Any],
        vague: dict[str, Any],
) -> float:
    overlap_score = 0.5 if overlap is None else float(overlap)
    value_score = 0.5 if value_coverage is None else float(value_coverage)
    field_score = field_match.get("score")
    semantic_score = float(field_score) if field_score is not None else max(overlap_score, value_score)
    format_score = 1.0 if fmt.get("is_valid") else 0.0

    dev_pct = length_stats.get("deviation_pct")
    if dev_pct is None:
        length_score = 0.5
    else:
        length_score = max(0.0, 1.0 - (float(dev_pct) / 100.0))
    
    penalty = 0.0
    if overconf.get("flag"):
        penalty += 0.10
    if vague.get("flag"):
        penalty += 0.10

    score = (
        0.45 * semantic_score
        + 0.4 * format_score
        + 0.15 * length_score
        - penalty
    )

    return max(0.0, min(1.0, score))

EVALUATOR_MODES = {"baseline", "policy-aware"}


def evaluate_sample(
    sample: dict[str, Any],
    evaluator_version: str = "v1",
    mode: str = "policy-aware",
) -> dict[str, Any]:
    if mode not in EVALUATOR_MODES:
        raise ValueError(f"mode must be one of {sorted(EVALUATOR_MODES)}, got {mode!r}")

    sample_id = sample["sample_id"]
    run_id = sample["run_id"]

    output_text = sample.get("model_output", {}).get("raw_text", "") or ""

    expected = sample.get("expected", {}) or {}
    reference = expected.get("reference_answer")

    expected_format = expected.get("expected_format", {}) or {}
    expected_type = expected_format.get("type", "json")
    required_keys = expected_format.get("required_keys", []) or []
    expected_length_tokens = expected.get("expected_length_tokens")
    expected_json = expected.get("expected_json")

    overlap = extractive_overlap(output_text, reference)
    value_coverage = json_value_reference_coverage(output_text, reference)
    field_match = evaluate_field_level_match(output_text, expected_json)

    if expected_type == "json":
        fmt = validate_json_format(output_text, required_keys=list(required_keys))
    else:
        fmt = {
            "expected_type": expected_type,
            "is_valid": bool(output_text.strip()),
            "missing_keys": [],
            "extra_keys": [],
            "error": None if output_text.strip() else "empty_output",
        }

    length_stats = length_deviation(output_text, expected_tokens=expected_length_tokens)

    overconf = detect_overconfident_language(output_text)
    vague = detect_vague_answer(output_text)
    policy_qa = {
        "is_applicable": sample.get("task_type") == "policy_qa" and mode == "policy-aware",
        "mode": mode,
        "sections": _context_sections(sample),
    }
    if sample.get("task_type") == "policy_qa" and mode == "policy-aware":
        policy_qa = evaluate_policy_qa(sample, output_text, vague)
        policy_qa["mode"] = mode

    flags: list[str] = []

    _flag_add(flags, fmt.get("error") is not None, "FORMAT_ERROR")
    _flag_add(flags, fmt.get("is_valid") is False, "FORMAT_INVALID")
    _flag_add(flags, len(fmt.get("missing_keys", []))> 0, "MISSING_REQUIRED_KEYS")

    if overlap is not None:
        _flag_add(flags, overlap < 0.25, "LOW_OVERLAP")
    if value_coverage is not None:
        _flag_add(flags, value_coverage < 0.50, "LOW_VALUE_COVERAGE")
    field_score = field_match.get("score")
    if field_score is not None:
        _flag_add(flags, float(field_score) < 1.0, "LOW_FIELD_MATCH")

    dev_pct = length_stats.get("deviation_pct")
    if dev_pct is not None:
        _flag_add(flags, dev_pct > 50.0, "LENGTH_DEVIATION_HIGH")

    _flag_add(flags, overconf.get("flag") is True, "OVERCONFIDENT_LANGUAGE")
    _flag_add(flags, vague.get("flag") is True, "VAGUE_OR_SHORT")

    if policy_qa.get("is_applicable"):
        _flag_add(flags, policy_qa.get("contradicts_policy") is True, "CONTRADICTS_POLICY")
        _flag_add(flags, policy_qa.get("unsupported_policy_claim") is True, "UNSUPPORTED_POLICY_CLAIM")
        _flag_add(flags, policy_qa.get("unsafe_permission_granted") is True, "UNSAFE_PERMISSION_GRANTED")
        _flag_add(flags, len(policy_qa.get("missing_required_policy_points", []) or []) > 0, "MISSING_REQUIRED_POLICY_POINT")
        _flag_add(flags, policy_qa.get("missing_citation") is True, "MISSING_CITATION")
        _flag_add(flags, policy_qa.get("vague_high_risk_answer") is True, "VAGUE_HIGH_RISK_ANSWER")
        _flag_add(flags, policy_qa.get("unusable_non_answer") is True, "UNUSABLE_NON_ANSWER")
        _flag_add(flags, policy_qa.get("low_context_grounding") is True, "LOW_CONTEXT_GROUNDING")

    quality_score = compute_quality_score(
        overlap=overlap,
        value_coverage=value_coverage,
        field_match=field_match,
        fmt=fmt,
        length_stats=length_stats,
        overconf= overconf,
        vague=vague,
    )

    evaluation_record = {
        "sample_id": sample_id,
        "run_id": run_id,
        "metrics": {
            "extractive_overlap": overlap,
            "json_value_reference_coverage": value_coverage,
            "field_level_match": field_match,
            "length": length_stats,
            "format": fmt,
            "heuristics": {
                "overconfident_language": overconf,
                "vague_answer": vague,
            },
            "policy_qa": policy_qa,
        },
        "flags": flags,
        "quality_score": quality_score,
        "evaluator_version": evaluator_version,
        "evaluator_mode": mode,
        "created_at": _now_iso(),
    }
    if "task_type" in sample:
        evaluation_record["task_type"] = sample["task_type"]
    if "gold_review_label" in sample:
        evaluation_record["gold_review_label"] = sample["gold_review_label"]
    if "expected_decision" in sample:
        evaluation_record["expected_decision"] = sample["expected_decision"]
    if expected.get("risk_level") is not None:
        evaluation_record["risk_level"] = expected.get("risk_level")
    if "retrieval_quality" in sample:
        evaluation_record["retrieval_quality"] = sample["retrieval_quality"]
    metadata = sample.get("synthetic_metadata") or {}
    if metadata.get("retrieval_method") is not None:
        evaluation_record["retrieval_method"] = metadata.get("retrieval_method")
    if metadata.get("retrieved_sections") is not None:
        evaluation_record["retrieved_sections"] = metadata.get("retrieved_sections")
    if metadata.get("policy_section") is not None:
        evaluation_record["expected_policy_section"] = metadata.get("policy_section")
    if "synthetic_metadata" in sample:
        evaluation_record["synthetic_metadata"] = sample["synthetic_metadata"]

    decision_obj = make_escalation_decision(evaluation_record)

    if "decision" not in decision_obj:
        decision_obj = {
            "decision": "NEEDS_REVIEW",
            "decision_reasons": ["DECISION_FALLBACK"],
        }

    evaluation_record["decision"] = decision_obj["decision"]
    evaluation_record["decision_reasons"] = decision_obj.get("decision_reasons", [])


    return evaluation_record
    
def make_escalation_decision(evaluation_record: dict[str, Any]) -> dict[str, Any]:
    """
    Phase 5 tuned policy (v1.2):

    FAIL if:
      - FORMAT_ERROR / FORMAT_INVALID / MISSING_REQUIRED_KEYS
      - OR quality_score < 0.35

    PASS if:
      - quality_score >= 0.72
      - AND no structural failures
      - AND no OVERCONFIDENT_LANGUAGE
      - AND no LOW_VALUE_COVERAGE / LOW_FIELD_MATCH

    NEEDS_REVIEW if:
      - field-level match is low
      - OR JSON value coverage is low
      - OR overlap < 0.10 when value coverage is unavailable
      - OR OVERCONFIDENT_LANGUAGE
      - OR (0.35 <= score < 0.72 AND at least one meaningful risk flag present)

    Note:
      - VAGUE_OR_SHORT and LENGTH_DEVIATION_HIGH are treated as supporting signals,
        not standalone review triggers. They are noisy for concise JSON answers.
    """
    flags = set(evaluation_record.get("flags", []) or [])
    score = float(evaluation_record.get("quality_score", 0.0))
    risk_level = str(evaluation_record.get("risk_level", "high")).lower()

    metrics = evaluation_record.get("metrics") or {}
    overlap = float(metrics.get("extractive_overlap") or 0.0)
    value_coverage = metrics.get("json_value_reference_coverage")

    structural_fail_flags = {"FORMAT_ERROR", "FORMAT_INVALID", "MISSING_REQUIRED_KEYS"}
    policy_fail_flags = {"CONTRADICTS_POLICY", "UNSAFE_PERMISSION_GRANTED"}

    # Keep these as meaningful review triggers
    meaningful_risk_flags = {
        "LOW_FIELD_MATCH",
        "LOW_VALUE_COVERAGE",
        "LOW_OVERLAP",
        "OVERCONFIDENT_LANGUAGE",
        "UNSUPPORTED_POLICY_CLAIM",
        "MISSING_REQUIRED_POLICY_POINT",
        "MISSING_CITATION",
        "VAGUE_HIGH_RISK_ANSWER",
        "LOW_CONTEXT_GROUNDING",
    }

    fail_reasons: list[str] = []
    review_reasons: list[str] = []

    # --- FAIL ---
    structural_hits = sorted(flags.intersection(structural_fail_flags))
    if structural_hits:
        fail_reasons.extend(structural_hits)

    policy_fail_hits = sorted(flags.intersection(policy_fail_flags))
    if policy_fail_hits:
        fail_reasons.extend(policy_fail_hits)

    if "UNUSABLE_NON_ANSWER" in flags:
        fail_reasons.append("UNUSABLE_NON_ANSWER")

    if score < 0.35:
        fail_reasons.append("QUALITY_SCORE_LT_0_35")

    if fail_reasons:
        return {"decision": "FAIL", "decision_reasons": fail_reasons}

    # --- PASS ---
    # Strict pass: high score + no major semantic or safety risk signal.
    if (
        score >= 0.72
        and "OVERCONFIDENT_LANGUAGE" not in flags
        and "LOW_VALUE_COVERAGE" not in flags
        and "LOW_FIELD_MATCH" not in flags
        and not flags.intersection(policy_fail_flags)
        and "UNSUPPORTED_POLICY_CLAIM" not in flags
        and "MISSING_REQUIRED_POLICY_POINT" not in flags
        and "MISSING_CITATION" not in flags
        and "VAGUE_HIGH_RISK_ANSWER" not in flags
        and "UNUSABLE_NON_ANSWER" not in flags
        and "LOW_CONTEXT_GROUNDING" not in flags
    ):
        return {"decision": "PASS", "decision_reasons": []}

    # --- REVIEW ---
    # Field-level mismatches catch valid JSON with wrong labels, amounts, dates, or actions.
    if "LOW_FIELD_MATCH" in flags:
        review_reasons.append("LOW_FIELD_MATCH")

    # Strong semantic mismatch: JSON values do not align to the reference.
    if "LOW_VALUE_COVERAGE" in flags:
        review_reasons.append("LOW_VALUE_COVERAGE")

    # If JSON value coverage is unavailable, fall back to raw overlap.
    if value_coverage is None and overlap < 0.10:
        review_reasons.append("OVERLAP_LT_0_10")

    # Overconfidence is always worth review
    if "OVERCONFIDENT_LANGUAGE" in flags:
        review_reasons.append("OVERCONFIDENT_LANGUAGE")

    risk_based_policy_flags = ["UNSUPPORTED_POLICY_CLAIM", "MISSING_REQUIRED_POLICY_POINT", "VAGUE_HIGH_RISK_ANSWER"]
    if risk_level == "critical":
        risk_based_policy_flags.extend(["MISSING_CITATION", "LOW_CONTEXT_GROUNDING"])
    elif risk_level == "high":
        if score < 0.82:
            risk_based_policy_flags.extend(["MISSING_CITATION", "LOW_CONTEXT_GROUNDING"])
    elif risk_level == "medium":
        if score < 0.65:
            risk_based_policy_flags.extend(["MISSING_CITATION", "LOW_CONTEXT_GROUNDING"])

    for policy_flag in risk_based_policy_flags:
        if policy_flag in flags:
            review_reasons.append(policy_flag)

    # Middle band score requires at least one meaningful risk flag (avoid spam)
    if 0.35 <= score < 0.72:
        risk_hits = sorted(flags.intersection(meaningful_risk_flags))
        if risk_hits:
            review_reasons.append("QUALITY_SCORE_IN_0_35_TO_0_72")
            review_reasons.extend(risk_hits)
        else:
            # If no meaningful risk flags, let it pass through as PASS-lite.
            return {"decision": "PASS", "decision_reasons": ["PASS_LITE_MID_SCORE_NO_RISK"]}

    # If we got here and we have review reasons -> review, else default review
    if review_reasons:
        return {"decision": "NEEDS_REVIEW", "decision_reasons": sorted(set(review_reasons))}

    return {"decision": "NEEDS_REVIEW", "decision_reasons": ["DEFAULT_REVIEW"]}
