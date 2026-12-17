
import csv
from pathlib import Path
from collections import Counter
from statistics import mean, median, stdev

from src.riskguided_av.scenario.risk_guided_generator import (
    RiskGuidedScenarioGenerator,
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

NUMBER_OF_CANDIDATES = 1000
NUMBER_OF_SELECTED_SCENARIOS = 100

RANDOM_SEED = 42

OUTPUT_DIR = PROJECT_ROOT / "results" / "datasets"
REPORT_DIR = PROJECT_ROOT / "results" / "reports"

OUTPUT_FILE = OUTPUT_DIR / "risk_guided_scenarios_100.csv"
REPORT_FILE = REPORT_DIR / "experiment_02_risk_guided.txt"


# ============================================================
# 2. GENERATE RISK-GUIDED SCENARIOS
# ============================================================

def generate_risk_guided_scenarios():

    print("\n==============================================")
    print(" EXPERIMENT 02: RISK-GUIDED SCENARIO SELECTION")
    print("==============================================")

    generator = RiskGuidedScenarioGenerator(
        seed=RANDOM_SEED
    )

    ranked_results = generator.generate_ranked(
        count=NUMBER_OF_SELECTED_SCENARIOS,
        candidate_pool_size=NUMBER_OF_CANDIDATES
    )

    print(f"\nCandidate scenarios generated: {NUMBER_OF_CANDIDATES}")
    print(f"Selected scenarios: {len(ranked_results)}")
    print(f"Random seed: {RANDOM_SEED}")

    return ranked_results


# ============================================================
# 3. EXPORT SELECTED SCENARIOS TO CSV
# ============================================================

def export_results(ranked_results):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "scenario_id",
        "source_scenario_id",
        "road_type",
        "weather",
        "lighting",
        "ego_speed_kmh",
        "traffic_density",
        "pedestrian_crossing",
        "camera_noise",
        "sensor_delay_ms",
        "missing_frames",
        "risk_score",
        "risk_level",
        "environment_score",
        "traffic_score",
        "sensor_score",
        "interaction_score",
    ]

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for item in ranked_results:

            scenario = item["scenario"]
            assessment = item["assessment"]

            data = scenario.describe()
            components = assessment["component_scores"]

            row = {
                "scenario_id": data["scenario_id"],
                "source_scenario_id": item["source_scenario_id"],
                "road_type": data["road_type"],
                "weather": data["weather"],
                "lighting": data["lighting"],
                "ego_speed_kmh": data["ego_speed_kmh"],
                "traffic_density": data["traffic_density"],
                "pedestrian_crossing": data["pedestrian_crossing"],
                "camera_noise": data["sensor_conditions"]["camera_noise"],
                "sensor_delay_ms": data["sensor_conditions"]["sensor_delay_ms"],
                "missing_frames": data["sensor_conditions"]["missing_frames"],
                "risk_score": assessment["risk_score"],
                "risk_level": assessment["risk_level"],
                "environment_score": components["environment"],
                "traffic_score": components["traffic"],
                "sensor_score": components["sensor"],
                "interaction_score": components["interaction"],
            }

            writer.writerow(row)

    print("\nResults exported successfully:")
    print(OUTPUT_FILE)


# ============================================================
# 4. STATISTICAL ANALYSIS
# ============================================================

def analyse_results(ranked_results):

    scores = [
        item["assessment"]["risk_score"]
        for item in ranked_results
    ]

    risk_distribution = Counter(
        item["assessment"]["risk_level"]
        for item in ranked_results
    )

    average_score = mean(scores)
    median_score = median(scores)
    standard_deviation = stdev(scores)

    report = []

    report.append("EXPERIMENT 02: RISK-GUIDED SCENARIO SELECTION")
    report.append("=" * 55)

    report.append(f"Candidate scenarios: {NUMBER_OF_CANDIDATES}")
    report.append(f"Selected scenarios: {len(ranked_results)}")
    report.append(f"Random seed: {RANDOM_SEED}")

    report.append("\nRISK LEVEL DISTRIBUTION")
    report.append("-" * 35)

    for level in ["LOW", "MODERATE", "HIGH", "CRITICAL"]:

        count = risk_distribution.get(level, 0)
        percentage = count / len(scores) * 100

        report.append(
            f"{level:10}: {count:3} scenarios ({percentage:.1f}%)"
        )

    report.append("\nSTATISTICAL METRICS")
    report.append("-" * 35)

    report.append(f"Average risk score: {average_score:.2f}")
    report.append(f"Median risk score: {median_score:.2f}")
    report.append(f"Standard deviation: {standard_deviation:.2f}")
    report.append(f"Maximum risk score: {max(scores):.2f}")
    report.append(f"Minimum risk score: {min(scores):.2f}")

    report.append("\nTOP 10 HIGHEST-RISK SCENARIOS")
    report.append("-" * 45)

    for item in ranked_results[:10]:

        assessment = item["assessment"]

        report.append(
            f'{assessment["scenario_id"]}  '
            f'Score: {assessment["risk_score"]:.2f}  '
            f'Level: {assessment["risk_level"]}'
        )

    report.append("\n" + "=" * 55)
    report.append("EXPERIMENT COMPLETED")
    report.append("=" * 55)

    report_text = "\n".join(report)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    REPORT_FILE.write_text(
        report_text,
        encoding="utf-8"
    )

    print("\n" + report_text)

    print("\nReport saved successfully:")
    print(REPORT_FILE)


# ============================================================
# 5. MAIN EXECUTION
# ============================================================

def main():

    ranked_results = generate_risk_guided_scenarios()

    export_results(ranked_results)

    analyse_results(ranked_results)


if __name__ == "__main__":
    main()
