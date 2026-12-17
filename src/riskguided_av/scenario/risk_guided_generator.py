
from src.riskguided_av.scenario.scenario_generator import (
    RandomScenarioGenerator,
)

from src.riskguided_av.scenario.scenario_model import (
    DrivingScenario,
    SensorConditions,
)

from src.riskguided_av.risk.risk_model import (
    HybridRiskAssessment,
)


class RiskGuidedScenarioGenerator:
    """
    Generates risk-prioritized autonomous driving scenarios.

    It creates a candidate pool, evaluates each candidate
    using the hybrid risk model, and selects the highest-risk
    scenarios for further validation.
    """

    def __init__(self, seed=None, risk_model=None):

        self.random_generator = RandomScenarioGenerator(
            seed=seed
        )

        self.risk_model = (
            risk_model or HybridRiskAssessment()
        )

        self.last_ranked_results = []

    # --------------------------------------------------
    # 1. VALIDATE INPUTS
    # --------------------------------------------------

    @staticmethod
    def validate_inputs(count, candidate_pool_size):

        if type(count) is not int or count <= 0:
            raise ValueError(
                "Scenario count must be a positive integer"
            )

        if type(candidate_pool_size) is not int:
            raise ValueError(
                "Candidate pool size must be an integer"
            )

        if candidate_pool_size < count:
            raise ValueError(
                "Candidate pool must be at least equal "
                "to the requested scenario count"
            )

    # --------------------------------------------------
    # 2. CREATE SELECTED SCENARIO
    # --------------------------------------------------

    @staticmethod
    def create_selected_scenario(scenario, number):

        return DrivingScenario(
            scenario_id=f"SC-RISK-{number:04d}",
            road_type=scenario.road_type,
            weather=scenario.weather,
            lighting=scenario.lighting,
            ego_speed_kmh=scenario.ego_speed_kmh,
            traffic_density=scenario.traffic_density,
            pedestrian_crossing=scenario.pedestrian_crossing,
            sensor_conditions=SensorConditions(
                camera_noise=scenario.sensor_conditions.camera_noise,
                sensor_delay_ms=scenario.sensor_conditions.sensor_delay_ms,
                missing_frames=scenario.sensor_conditions.missing_frames,
            ),
        )

    # --------------------------------------------------
    # 3. GENERATE AND RANK CANDIDATES
    # --------------------------------------------------

    def generate_ranked(
        self,
        count,
        candidate_pool_size=None
    ):

        if candidate_pool_size is None:
            candidate_pool_size = count * 10

        self.validate_inputs(
            count,
            candidate_pool_size
        )

        print("\n======================================")
        print(" RISK-GUIDED SCENARIO GENERATION")
        print("======================================")

        # Generate candidate scenarios

        candidates = self.random_generator.generate_many(
            candidate_pool_size
        )

        print(
            f"\nCandidate scenarios generated: "
            f"{len(candidates)}"
        )

        # Evaluate candidate risk

        evaluated_candidates = []

        for scenario in candidates:

            assessment = self.risk_model.assess(
                scenario
            )

            evaluated_candidates.append(
                (scenario, assessment)
            )

        print(
            f"Scenarios evaluated: "
            f"{len(evaluated_candidates)}"
        )

        # Sort by risk score in descending order

        evaluated_candidates.sort(
            key=lambda item: item[1]["risk_score"],
            reverse=True
        )

        # Select highest-risk scenarios

        selected_candidates = evaluated_candidates[:count]

        ranked_results = []

        for number, (original, _) in enumerate(
            selected_candidates,
            start=1
        ):

            selected_scenario = (
                self.create_selected_scenario(
                    original,
                    number
                )
            )

            assessment = self.risk_model.assess(
                selected_scenario
            )

            ranked_results.append({
                "scenario": selected_scenario,
                "assessment": assessment,
                "source_scenario_id": original.scenario_id,
            })

        self.last_ranked_results = ranked_results

        print(
            f"High-risk scenarios selected: "
            f"{len(ranked_results)}"
        )

        print("\nTOP 10 SELECTED SCENARIOS")

        for result in ranked_results[:10]:

            assessment = result["assessment"]

            print(
                f'{result["scenario"].scenario_id} | '
                f'Risk: {assessment["risk_score"]:.2f} | '
                f'Level: {assessment["risk_level"]}'
            )

        print("\n======================================")
        print(" RISK-GUIDED GENERATION COMPLETED")
        print("======================================")

        return ranked_results

    # --------------------------------------------------
    # 4. RETURN SCENARIO OBJECTS
    # --------------------------------------------------

    def generate_many(
        self,
        count,
        candidate_pool_size=None
    ):

        results = self.generate_ranked(
            count,
            candidate_pool_size
        )

        return [
            result["scenario"]
            for result in results
        ]
