from src.generate_samples import OUTCOME_RATES, SCENARIOS, generate_samples


def test_generate_samples_has_multiple_task_types_and_metadata():
    samples = generate_samples(run_id="test_run", n=80, seed=11)

    assert len(samples) == 80
    task_types = {sample["task_type"] for sample in samples}
    assert len(task_types) >= 5
    assert "policy_qa" in task_types

    for sample in samples:
        metadata = sample["synthetic_metadata"]
        assert metadata["dataset_version"] == "synthetic_eval_v2"
        assert metadata["injected_outcome"] in OUTCOME_RATES
        assert metadata["schema_name"]
        assert sample["gold_review_label"] in {"CORRECT", "PARTIALLY_CORRECT", "INCORRECT", "UNUSABLE"}
        assert sample["expected_decision"] in {"PASS", "NEEDS_REVIEW", "FAIL"}
        if sample["task_type"] == "policy_qa":
            assert sample["expected"]["risk_level"] in {"medium", "high", "critical"}


def test_generate_samples_covers_all_scenarios_when_n_is_large_enough():
    samples = generate_samples(run_id="test_run", n=len(SCENARIOS), seed=3)

    scenario_ids = {
        sample["synthetic_metadata"]["scenario_id"]
        for sample in samples
    }
    expected_ids = {scenario["sample_id_prefix"] for scenario in SCENARIOS}
    assert scenario_ids == expected_ids


def test_generate_samples_preserves_evaluator_contract():
    sample = generate_samples(run_id="test_run", n=1, seed=5)[0]

    assert sample["sample_id"]
    assert sample["run_id"] == "test_run"
    assert sample["gold_review_label"]
    assert sample["expected_decision"]
    assert sample["input"]["user_prompt"]
    assert sample["input"]["system_instructions"]
    assert sample["expected"]["reference_answer"]
    if sample["task_type"] == "policy_qa":
        assert sample["input"]["policy_source"]
        assert sample["input"]["retrieved_context"]
        assert sample["expected"]["expected_format"]["type"] == "text"
        assert sample["expected"]["required_policy_points"]
        assert sample["expected"]["citation_required"] is True
    else:
        assert sample["expected"]["expected_json"]
        assert sample["expected"]["expected_format"]["type"] == "json"
        assert sample["expected"]["expected_format"]["required_keys"]
    assert sample["expected"]["expected_length_tokens"] > 0
    assert sample["model_output"]["raw_text"]
