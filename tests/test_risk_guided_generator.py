
import pytest

from src.riskguided_av.scenario.risk_guided_generator import (
    RiskGuidedScenarioGenerator,
)


def test_generate_one_hundred_risk_guided_scenarios():

    generator = RiskGuidedScenarioGenerator(seed=42)

    results = generator.generate_ranked(
        count=100,
        candidate_pool_size=1000
    )

    assert len(results) == 100


def test_risk_scores_are_descending():

    generator = RiskGuidedScenarioGenerator(seed=42)

    results = generator.generate_ranked(
        count=100,
        candidate_pool_size=1000
    )

    scores = [
        item["assessment"]["risk_score"]
        for item in results
    ]

    assert scores == sorted(scores, reverse=True)


def test_scenario_ids_are_unique():

    generator = RiskGuidedScenarioGenerator(seed=42)

    scenarios = generator.generate_many(
        count=100,
        candidate_pool_size=1000
    )

    scenario_ids = [
        scenario.scenario_id
        for scenario in scenarios
    ]

    assert len(scenario_ids) == len(set(scenario_ids))


def test_invalid_scenario_count():

    generator = RiskGuidedScenarioGenerator(seed=42)

    with pytest.raises(ValueError):

        generator.generate_ranked(
            count=0,
            candidate_pool_size=100
        )


def test_candidate_pool_smaller_than_selection():

    generator = RiskGuidedScenarioGenerator(seed=42)

    with pytest.raises(ValueError):

        generator.generate_ranked(
            count=100,
            candidate_pool_size=50
        )


def test_reproducible_generation():

    generator_1 = RiskGuidedScenarioGenerator(seed=42)
    generator_2 = RiskGuidedScenarioGenerator(seed=42)

    results_1 = generator_1.generate_ranked(10, 100)
    results_2 = generator_2.generate_ranked(10, 100)

    scores_1 = [
        item["assessment"]["risk_score"]
        for item in results_1
    ]

    scores_2 = [
        item["assessment"]["risk_score"]
        for item in results_2
    ]

    assert scores_1 == scores_2
