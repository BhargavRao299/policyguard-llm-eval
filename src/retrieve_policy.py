from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


RETRIEVAL_METHODS = {"token_overlap", "tfidf"}
RETRIEVAL_QUALITIES = {
    "full_match",
    "partial_match",
    "wrong_section",
    "missing_context",
    "conflicting_context",
}

SECTION_ALIASES = {
    "Analytics and Machine Learning Data Use": "Analytics and ML Data Use",
    "Exceptions": "Exceptions / Approvals",
}

_WORD_RE = re.compile(r"[a-z0-9]+")
_SECTION_RE = re.compile(r"^##\s+(.*)$")


def tokenize(text: str) -> set[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "be",
        "can",
        "do",
        "does",
        "for",
        "if",
        "in",
        "is",
        "it",
        "may",
        "must",
        "of",
        "or",
        "the",
        "to",
        "use",
        "what",
        "when",
        "who",
    }
    return {tok for tok in _WORD_RE.findall(text.lower()) if tok not in stopwords}


def normalize_section_title(title: str) -> str:
    normalized = re.sub(r"^\d+\.\s*", "", title).strip()
    return SECTION_ALIASES.get(normalized, normalized)


def read_policy_sections(policy_path: Path) -> list[dict[str, str]]:
    sections: list[dict[str, str]] = []
    current_title: str | None = None
    current_lines: list[str] = []

    for line in policy_path.read_text(encoding="utf-8").splitlines():
        match = _SECTION_RE.match(line)
        if match:
            if current_title is not None and current_lines:
                sections.append(
                    {
                        "section": normalize_section_title(current_title),
                        "text": "\n".join(current_lines).strip(),
                    }
                )
            current_title = match.group(1)
            current_lines = []
        elif current_title is not None:
            current_lines.append(line)

    if current_title is not None and current_lines:
        sections.append(
            {
                "section": normalize_section_title(current_title),
                "text": "\n".join(current_lines).strip(),
            }
        )

    return [section for section in sections if section["text"]]


def score_section(question: str, section: dict[str, str]) -> float:
    query_tokens = tokenize(question)
    if not query_tokens:
        return 0.0

    title_tokens = tokenize(section["section"])
    body_tokens = tokenize(section["text"])
    title_overlap = query_tokens.intersection(title_tokens)
    body_overlap = query_tokens.intersection(body_tokens)

    score = (2.5 * len(title_overlap) + len(body_overlap)) / len(query_tokens)
    if section["section"] in {"Purpose", "Scope", "Definitions", "Enforcement"}:
        score -= 0.25
    return score


def retrieve_sections(question: str, sections: list[dict[str, str]], top_k: int = 1) -> list[dict[str, str]]:
    ranked = sorted(
        sections,
        key=lambda section: (score_section(question, section), section["section"]),
        reverse=True,
    )
    return ranked[:top_k]


def retrieve_sections_tfidf(question: str, sections: list[dict[str, str]], top_k: int = 1) -> list[dict[str, str]]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except Exception:
        documents = [tokenize(f"{section['section']} {section['text']}") for section in sections]
        query_tokens = tokenize(question)
        if not query_tokens:
            return retrieve_sections(question, sections, top_k=top_k)

        doc_freq = Counter()
        for tokens in documents:
            for token in tokens:
                doc_freq[token] += 1

        num_docs = len(documents)
        query_counts = Counter(query_tokens)

        def idf(token: str) -> float:
            return math.log((1 + num_docs) / (1 + doc_freq.get(token, 0))) + 1.0

        def score(tokens: set[str]) -> float:
            if not tokens:
                return 0.0
            return sum(query_counts[token] * idf(token) for token in query_tokens if token in tokens)

        ranked = sorted(
            zip(sections, documents),
            key=lambda item: (score(item[1]), item[0]["section"]),
            reverse=True,
        )
        return [section for section, _tokens in ranked[:top_k]]

    documents = [f"{section['section']} {section['text']}" for section in sections]
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[a-zA-Z0-9]+\b", stop_words="english")
    matrix = vectorizer.fit_transform(documents + [question])
    section_matrix = matrix[:-1]
    query_vector = matrix[-1]
    scores = (section_matrix @ query_vector.T).toarray().ravel()
    ranked = sorted(
        zip(sections, scores),
        key=lambda item: (float(item[1]), item[0]["section"]),
        reverse=True,
    )
    return [section for section, _score in ranked[:top_k]]


def retrieve_sections_by_method(
    question: str,
    sections: list[dict[str, str]],
    top_k: int = 1,
    method: str = "token_overlap",
) -> list[dict[str, str]]:
    if method not in RETRIEVAL_METHODS:
        raise ValueError(f"method must be one of {sorted(RETRIEVAL_METHODS)}, got {method!r}")
    if method == "tfidf":
        return retrieve_sections_tfidf(question, sections, top_k=top_k)
    return retrieve_sections(question, sections, top_k=top_k)


def choose_wrong_section(
    question: str,
    sections: list[dict[str, str]],
    expected_section: str | None,
    top_k: int,
    method: str = "token_overlap",
) -> list[dict[str, str]]:
    candidates = [
        section
        for section in retrieve_sections_by_method(question, sections, top_k=len(sections), method=method)
        if section["section"] != expected_section
    ]
    return candidates[:top_k]


def apply_retrieval_to_sample(
    sample: dict[str, Any],
    sections: list[dict[str, str]],
    top_k: int = 1,
    retrieval_quality: str = "full_match",
    method: str = "token_overlap",
) -> dict[str, Any]:
    if retrieval_quality not in RETRIEVAL_QUALITIES:
        raise ValueError(f"retrieval_quality must be one of {sorted(RETRIEVAL_QUALITIES)}")

    out = dict(sample)
    input_obj = dict(out.get("input") or {})
    question = str(input_obj.get("user_prompt", ""))
    expected_section = ((sample.get("synthetic_metadata") or {}).get("policy_section"))

    requested_quality = retrieval_quality

    if requested_quality == "missing_context":
        retrieved: list[dict[str, str]] = []
        actual_quality = "missing_context"
    elif requested_quality == "wrong_section":
        retrieved = choose_wrong_section(
            question,
            sections,
            str(expected_section) if expected_section else None,
            top_k=top_k,
            method=method,
        )
        actual_quality = "wrong_section"
    else:
        retrieved = retrieve_sections_by_method(question, sections, top_k=top_k, method=method)
        retrieved_sections = {chunk["section"] for chunk in retrieved}
        actual_quality = "full_match" if expected_section in retrieved_sections else "wrong_section"

    input_obj["retrieved_context"] = retrieved
    out["input"] = input_obj
    out["retrieval_quality"] = actual_quality
    metadata = dict(out.get("synthetic_metadata") or {})
    metadata["retrieval_quality"] = actual_quality
    metadata["requested_retrieval_quality"] = requested_quality
    metadata["retrieval_top_k"] = top_k
    metadata["retrieval_method"] = method
    metadata["retrieved_sections"] = [chunk["section"] for chunk in retrieved]
    metadata["expected_section_retrieved"] = expected_section in set(metadata["retrieved_sections"])
    out["synthetic_metadata"] = metadata
    return out


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path} line {line_num}: {e}") from e
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Attach simple policy retrieval context to policy QA samples.")
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--method", choices=sorted(RETRIEVAL_METHODS), default="token_overlap")
    parser.add_argument(
        "--retrieval-quality",
        choices=sorted(RETRIEVAL_QUALITIES),
        default="full_match",
    )
    args = parser.parse_args()

    source_path = args.samples or args.questions
    if source_path is None:
        raise SystemExit("Provide --samples or --questions")

    sections = read_policy_sections(args.policy)
    rows = read_jsonl(source_path)
    retrieved_rows = [
        apply_retrieval_to_sample(
            sample=row,
            sections=sections,
            top_k=args.top_k,
            retrieval_quality=args.retrieval_quality,
            method=args.method,
        )
        for row in rows
    ]
    write_jsonl(args.out, retrieved_rows)
    print(f"Wrote {len(retrieved_rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
