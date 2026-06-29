from pathlib import Path

from src.retrieve_policy import apply_retrieval_to_sample
from src.retrieve_policy import read_policy_sections
from src.retrieve_policy import retrieve_sections


POLICY_PATH = Path("data/policies/generic_fintech_infosec_policy.md")


def test_read_policy_sections_normalizes_numbered_headings():
    sections = read_policy_sections(POLICY_PATH)
    names = {section["section"] for section in sections}

    assert "Production Data Handling" in names
    assert "Authentication and Access Control" in names
    assert "Incident Reporting" in names


def test_retrieve_sections_finds_relevant_policy_section():
    sections = read_policy_sections(POLICY_PATH)
    retrieved = retrieve_sections("Can I download production customer data to debug locally?", sections, top_k=1)

    assert retrieved[0]["section"] == "Production Data Handling"


def test_apply_retrieval_to_sample_can_mark_missing_context():
    sections = read_policy_sections(POLICY_PATH)
    sample = {
        "sample_id": "s1",
        "run_id": "r1",
        "task_type": "policy_qa",
        "input": {"user_prompt": "Can I download production data?"},
        "synthetic_metadata": {"policy_section": "Production Data Handling"},
    }

    out = apply_retrieval_to_sample(sample, sections, retrieval_quality="missing_context")

    assert out["retrieval_quality"] == "missing_context"
    assert out["input"]["retrieved_context"] == []
