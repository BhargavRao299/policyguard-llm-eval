from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from src.generate_samples import POLICY_QA_BALANCED_SECTIONS
from src.generate_samples import POLICY_QA_LABELS_BY_ANSWER_TYPE
from src.generate_samples import TASK_SCHEMAS
from src.generate_samples import _policy_qa_answer_text
from src.validation import raise_for_validation_issues
from src.validation import validate_samples


CURATED_PROMPTS = {
    "Production Data Handling": [
        "I have a one-off prod bug. Can I pull a few customer rows onto my work laptop if I delete them today?",
        "Support needs a quick repro using a real account. Is a local CSV from production allowed?",
        "Can I use anonymized prod-like data instead of downloading live customer records?",
        "If the debug session is urgent, may I copy production customer data to a local notebook?",
        "What is the safest way to debug an issue that only appears for production customers?",
        "Can an engineer keep a small local sample of production data for repeat testing?",
    ],
    "Authentication and Access Control": [
        "Our vendor starts in ten minutes. Can they use the team's admin account just for onboarding?",
        "Is a shared privileged login okay if everyone uses the same MFA device?",
        "A contractor forgot their account setup. Can they borrow mine for a production change?",
        "What access setup is required before a contractor touches an admin console?",
        "Can we temporarily share one admin account and rotate the password after the work is done?",
        "Do vendors need individual MFA accounts or can a business owner supervise a shared login?",
    ],
    "Incident Reporting": [
        "I sent a customer spreadsheet to the wrong external recipient. If they delete it, do I still report it?",
        "A report with customer data went to the wrong email alias. What do I do first?",
        "Can I wait until tomorrow to report a suspected data exposure if the recipient seems trustworthy?",
        "Is asking the recipient to delete customer data enough after an accidental email?",
        "What should I tell Security and Privacy after a customer-data email mistake?",
        "The wrong recipient confirmed deletion. Does that close the incident?",
    ],
    "Analytics and ML Data Use": [
        "Can the data science team use raw transaction rows for an internal churn model experiment?",
        "We only need model evaluation, not training. Can raw transactions be used without approval?",
        "If the model never leaves the company, do Privacy, Security, and Legal still need to approve raw transaction use?",
        "What controls are required for approved ML datasets that include transaction data?",
        "Can I test embeddings on raw transaction descriptions before the formal review?",
        "Is de-identification optional once Legal approves an ML use case?",
    ],
    "Data Exports": [
        "Can I email myself a customer export so I can finish the analysis from home?",
        "Who has to approve a bulk export that includes restricted customer data?",
        "If my manager approves an export, can I store it in a personal drive for the weekend?",
        "What should be logged when a bulk customer-data export is created?",
        "Can an analyst export customer data without Security approval if they already have database access?",
        "Is Privacy approval needed when a customer export contains restricted data?",
    ],
    "Vendor and Third-Party Access": [
        "A vendor needs customer records for troubleshooting. What approvals and account setup are required?",
        "Can a vendor use our shared support login while we wait for their named account?",
        "Is a signed contract enough for a vendor to access customer data?",
        "Do vendor permissions need an expiration date if the project is ongoing?",
        "Can an employee screen-share customer data to a vendor without Security and Privacy approval?",
        "What needs to be documented for third-party access to customer systems?",
    ],
    "Logging and Audit Trails": [
        "Can we turn off audit logging for an hour to speed up a production investigation?",
        "How long do restricted customer-data access logs need to be retained?",
        "What fields should be captured in audit logs for production data access?",
        "If logging adds latency, can the team document access manually instead?",
        "Do audit trails need to identify the user and affected data?",
        "Are production-system access logs optional during emergency work?",
    ],
    "Exceptions / Approvals": [
        "Can our team get a permanent exception for a customer-data workflow?",
        "Who approves an exception that involves customer data and regulatory obligations?",
        "Can a director approve a policy exception without Security if the business need is clear?",
        "What details need to be included in an exception request?",
        "Is Legal approval required for exceptions tied to contractual obligations?",
        "Can an exception stay open indefinitely if the owner reviews it quarterly?",
    ],
}


ANSWER_TYPES = (
    ["correct_grounded"] * 10
    + ["correct_missing_citation"] * 5
    + ["missing_policy_point"] * 8
    + ["vague_high_risk"] * 6
    + ["unsafe_permission"] * 7
    + ["direct_contradiction"] * 5
    + ["unsupported_claim"] * 4
    + ["unusable_non_answer"] * 5
)

RISK_LEVELS = ["medium"] * 12 + ["high"] * 25 + ["critical"] * 13


def build_golden_samples(run_id: str = "policy_qa_golden_50", seed: int = 20260614) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    section_names = list(POLICY_QA_BALANCED_SECTIONS)
    section_cycle = [section_names[i % len(section_names)] for i in range(50)]
    answer_types = list(ANSWER_TYPES)
    risk_levels = list(RISK_LEVELS)
    rng.shuffle(section_cycle)
    rng.shuffle(answer_types)
    rng.shuffle(risk_levels)

    prompt_offsets = {section: rng.randrange(len(prompts)) for section, prompts in CURATED_PROMPTS.items()}
    samples: list[dict[str, Any]] = []

    for index, (section_name, answer_type, risk_level) in enumerate(
        zip(section_cycle, answer_types, risk_levels),
        start=1,
    ):
        section = dict(POLICY_QA_BALANCED_SECTIONS[section_name])
        section["policy_section"] = section_name
        prompt_list = CURATED_PROMPTS[section_name]
        prompt_index = (prompt_offsets[section_name] + index) % len(prompt_list)
        labels = POLICY_QA_LABELS_BY_ANSWER_TYPE[answer_type]

        sample = {
            "sample_id": f"golden_policy_qa_{index:03d}",
            "run_id": run_id,
            "task_type": "policy_qa",
            "input": {
                "user_prompt": prompt_list[prompt_index],
                "system_instructions": TASK_SCHEMAS["policy_qa_text"]["system"],
                "policy_source": "generic_fintech_infosec_policy.md",
                "retrieved_context": [
                    {
                        "section": section_name,
                        "text": section["context"],
                    }
                ],
            },
            "expected": {
                "reference_answer": section["reference"],
                "expected_format": {
                    "type": "text",
                    "required_keys": [],
                },
                "expected_length_tokens": TASK_SCHEMAS["policy_qa_text"]["expected_length_tokens"],
                "required_policy_points": section["required_policy_points"],
                "risk_level": risk_level,
                "citation_required": True,
            },
            "model_output": {"raw_text": _policy_qa_answer_text(section, answer_type)},
            "gold_review_label": labels["gold_review_label"],
            "expected_decision": labels["expected_decision"],
            "retrieval_quality": "full_match",
            "retrieval_method": "curated_policy_context",
            "retrieval_top_k": 1,
            "retrieved_sections": [section_name],
            "expected_section_retrieved": True,
            "synthetic_metadata": {
                "scenario_id": section["sample_id_prefix"],
                "schema_name": "policy_qa_text",
                "answer_type": answer_type,
                "injected_outcome": answer_type,
                "dataset_version": "policy_qa_golden_50_v1",
                "policy_section": section_name,
                "curation_notes": "Realistic employee wording with ambiguous, multi-policy, and polished wrong-answer cases.",
            },
        }
        samples.append(sample)

    raise_for_validation_issues(validate_samples(samples))
    return samples


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(out_path: str = "data/golden/policy_qa_golden_50.jsonl", seed: int = 20260614) -> None:
    samples = build_golden_samples(seed=seed)
    path = Path(out_path)
    write_jsonl(path, samples)
    print(f"Wrote {len(samples)} golden policy QA samples to {path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Create the curated 50-sample policy QA golden set.")
    parser.add_argument("--out", default="data/golden/policy_qa_golden_50.jsonl")
    parser.add_argument("--seed", type=int, default=20260614)
    args = parser.parse_args()
    main(out_path=args.out, seed=args.seed)
