
import pytest

from src.riskguided_av.scenario.scenario_generator import (
    RandomScenarioGenerator,
)

from src.riskguided_av.scenario.scenario_model import (
    RoadType,
)


def test_generate_one_scenario():

    generator = RandomScenarioGenerator(seed=42)

    scenario = generator.generate_one(1)

    assert scenario.scenario_id == "SC-RAND-0001"
    assert isinstance(scenario.road_type, RoadType)


def test_generate_multiple_scenarios():

    generator = RandomScenarioGenerator(seed=42)

    scenarios = generator.generate_many(10)

    assert len(scenarios) == 10


def test_scenario_ids_are_unique():

    generator = RandomScenarioGenerator(seed=42)

    scenarios = generator.generate_many(20)

    scenario_ids = [
        scenario.scenario_id
        for scenario in scenarios
    ]

    assert len(scenario_ids) == len(set(scenario_ids))


def test_reproducible_generation():

    generator_1 = RandomScenarioGenerator(seed=42)
    generator_2 = RandomScenarioGenerator(seed=42)

    scenarios_1 = generator_1.generate_many(10)
    scenarios_2 = generator_2.generate_many(10)

    results_1 = [s.describe() for s in scenarios_1]
    results_2 = [s.describe() for s in scenarios_2]

    assert results_1 == results_2


def test_invalid_scenario_count():

    generator = RandomScenarioGenerator(seed=42)

    with pytest.raises(ValueError):
        generator.generate_many(0)


def test_generated_speeds_match_road_ranges():

    generator = RandomScenarioGenerator(seed=42)

    scenarios = generator.generate_many(100)

    for scenario in scenarios:

        speed = scenario.ego_speed_kmh

        min_speed, max_speed = generator.speed_ranges[
            scenario.road_type
        ]

        assert min_speed <= speed <= max_speed


def test_highway_has_no_pedestrian_crossing():

    generator = RandomScenarioGenerator(seed=42)

    scenarios = generator.generate_many(100)

    for scenario in scenarios:

        if scenario.road_type == RoadType.HIGHWAY:
            assert scenario.pedestrian_crossing is False
