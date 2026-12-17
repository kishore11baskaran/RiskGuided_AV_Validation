
import csv
import random
import time

from pathlib import Path
from statistics import mean, median, pstdev

from src.riskguided_av.scenario.scenario_generator import (
    RandomScenarioGenerator,
)

from src.riskguided_av.risk.risk_model import (
    HybridRiskAssessment,
)


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "results" / "datasets"
REPORT_DIR = PROJECT_ROOT / "results" / "reports"

DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_FILE = DATA_DIR / "experiment_03_comparison.csv"

SELECTED_FILE = (
    DATA_DIR / "experiment_03_selected_scenarios.csv"
)

REPORT_FILE = (
    REPORT_DIR / "experiment_03_comparison.txt"
)

NUMBER_OF_RUNS = 10
CANDIDATE_POOL_SIZE = 1000
NUMBER_OF_SELECTED = 100

BASE_SEED = 42

METHODS = ["Random", "Risk-Guided"]


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def get_value(value):
    """
    Convert Enum values into CSV-friendly values.
    """

    return getattr(value, "value", value)


def calculate_metrics(scenarios, assessments):
    """
    Calculate performance metrics for selected scenarios.

    Metrics:
    - Average risk
    - Median risk
    - Risk standard deviation
    - Maximum risk
    - Minimum risk
    - High-risk percentage
    - Scenario diversity
    """

    if not scenarios:
        raise ValueError("Scenario list cannot be empty")

    scores = [
        assessments[scenario.scenario_id]["risk_score"]
        for scenario in scenarios
    ]

    risk_levels = [
        str(
            get_value(
                assessments[scenario.scenario_id]["risk_level"]
            )
        ).upper()
        for scenario in scenarios
    ]

    high_risk_count = sum(
        1 for level in risk_levels
        if level in ("HIGH", "CRITICAL")
    )

    # Diversity is measured using unique combinations
    # of road type, weather, lighting and pedestrian crossing.

    unique_conditions = {
        (
            get_value(scenario.road_type),
            get_value(scenario.weather),
            get_value(scenario.lighting),
            scenario.pedestrian_crossing,
        )
        for scenario in scenarios
    }

    diversity = len(unique_conditions)

    return {
        "average_risk": mean(scores),

        "median_risk": median(scores),

        "risk_std": pstdev(scores),

        "maximum_risk": max(scores),

        "minimum_risk": min(scores),

        "high_risk_count": high_risk_count,

        "high_risk_percentage": (
            high_risk_count / len(scenarios)
        ) * 100,

        "diversity": diversity,
    }


# ============================================================
# 3. RUN ONE COMPARATIVE EXPERIMENT
# ============================================================

def run_experiment(run_number):

    seed = BASE_SEED + run_number

    print(
        f"\nRunning experiment "
        f"{run_number}/{NUMBER_OF_RUNS}"
    )

    # --------------------------------------------------------
    # GENERATE COMMON CANDIDATE POOL
    # --------------------------------------------------------

    generator = RandomScenarioGenerator(seed=seed)

    candidates = generator.generate_many(
        CANDIDATE_POOL_SIZE
    )

    print(
        f"Candidate pool: {len(candidates)}"
    )

    risk_model = HybridRiskAssessment()

    # --------------------------------------------------------
    # METHOD A: RANDOM SELECTION
    # --------------------------------------------------------

    random_selector = random.Random(seed + 100000)

    start_time = time.perf_counter()

    random_selected = random_selector.sample(
        candidates,
        NUMBER_OF_SELECTED
    )

    random_selection_time = (
        time.perf_counter() - start_time
    ) * 1000

    # Evaluate only the randomly selected scenarios.

    start_time = time.perf_counter()

    random_assessments = {
        scenario.scenario_id: risk_model.assess(scenario)
        for scenario in random_selected
    }

    random_evaluation_time = (
        time.perf_counter() - start_time
    ) * 1000

    random_total_time = (
        random_selection_time + random_evaluation_time
    )

    random_metrics = calculate_metrics(
        random_selected,
        random_assessments
    )

    print(
        f"Random average risk: "
        f"{random_metrics['average_risk']:.2f}"
    )

    # --------------------------------------------------------
    # METHOD B: RISK-GUIDED SELECTION
    # --------------------------------------------------------

    # First evaluate the complete candidate pool.

    start_time = time.perf_counter()

    candidate_assessments = {}

    for scenario in candidates:

        candidate_assessments[scenario.scenario_id] = (
            risk_model.assess(scenario)
        )

    risk_evaluation_time = (
        time.perf_counter() - start_time
    ) * 1000

    # Sort candidates according to their risk scores.

    start_time = time.perf_counter()

    ranked_candidates = sorted(
        candidates,
        key=lambda scenario: (
            candidate_assessments[
                scenario.scenario_id
            ]["risk_score"]
        ),
        reverse=True
    )

    risk_guided_selected = ranked_candidates[
        :NUMBER_OF_SELECTED
    ]

    risk_guided_selection_time = (
        time.perf_counter() - start_time
    ) * 1000

    # Reuse the previously calculated assessments.

    risk_assessments = candidate_assessments

    risk_guided_total_time = (
        risk_guided_selection_time + risk_evaluation_time
    )

    risk_metrics = calculate_metrics(
        risk_guided_selected,
        risk_assessments
    )

    print(
        f"Risk-guided average risk: "
        f"{risk_metrics['average_risk']:.2f}"
    )

    # --------------------------------------------------------
    # RETURN BOTH METHODS
    # --------------------------------------------------------

    return [

        {
            "run": run_number,
            "seed": seed,
            "method": "Random",

            "metrics": random_metrics,

            "selection_time_ms": random_selection_time,

            "risk_evaluation_time_ms": random_evaluation_time,

            "total_time_ms": random_total_time,

            "scenarios": random_selected,

            "assessments": random_assessments,
        },

        {
            "run": run_number,
            "seed": seed,
            "method": "Risk-Guided",

            "metrics": risk_metrics,

            "selection_time_ms": risk_guided_selection_time,

            "risk_evaluation_time_ms": risk_evaluation_time,

            "total_time_ms": risk_guided_total_time,

            "scenarios": risk_guided_selected,

            "assessments": risk_assessments,
        }

    ]


# ============================================================
# 4. RUN ALL INDEPENDENT EXPERIMENTS
# ============================================================

def run_all_experiments():

    all_results = []

    for run_number in range(1, NUMBER_OF_RUNS + 1):

        results = run_experiment(run_number)

        print(
            "Results returned:",
            len(results)
        )

        all_results.extend(results)

        print(
            "Total accumulated results:",
            len(all_results)
        )

    print(
        "\nFINAL RESULT COUNT:",
        len(all_results)
    )

    expected_count = NUMBER_OF_RUNS * 2

    if len(all_results) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} records, "
            f"but received {len(all_results)}"
        )

    return all_results


# ============================================================
# 5. EXPORT COMPARISON DATASET
# ============================================================

def export_comparison_csv(all_results):

    print("\nDEBUG: CSV EXPORT")

    print(
        "Total results:",
        len(all_results)
    )

    fieldnames = [
        "run",
        "seed",
        "method",
        "average_risk",
        "median_risk",
        "risk_std",
        "maximum_risk",
        "minimum_risk",
        "high_risk_count",
        "high_risk_percentage",
        "diversity",
        "selection_time_ms",
        "risk_evaluation_time_ms",
        "total_time_ms",
    ]

    with SUMMARY_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in all_results:

            row = {
                "run": result["run"],
                "seed": result["seed"],
                "method": result["method"],

                **result["metrics"],

                "selection_time_ms": round(
                    result["selection_time_ms"], 4
                ),

                "risk_evaluation_time_ms": round(
                    result["risk_evaluation_time_ms"], 4
                ),

                "total_time_ms": round(
                    result["total_time_ms"], 4
                ),
            }

            writer.writerow(row)

    print("\nSummary exported:")
    print(SUMMARY_FILE)

    # Verify exported record count.

    with SUMMARY_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        exported_count = sum(
            1 for row in csv.DictReader(file)
        )

    if exported_count != len(all_results):
        raise RuntimeError(
            "CSV export verification failed"
        )

    print(
        "Verified CSV records:",
        exported_count
    )


# ============================================================
# 6. EXPORT SELECTED SCENARIOS
# ============================================================

def export_selected_scenarios(all_results):

    fieldnames = [
        "run",
        "seed",
        "method",
        "scenario_id",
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
    ]

    with SELECTED_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in all_results:

            for scenario in result["scenarios"]:

                assessment = result[
                    "assessments"
                ][scenario.scenario_id]

                sensor = scenario.sensor_conditions

                row = {
                    "run": result["run"],

                    "seed": result["seed"],

                    "method": result["method"],

                    "scenario_id": scenario.scenario_id,

                    "road_type": get_value(
                        scenario.road_type
                    ),

                    "weather": get_value(
                        scenario.weather
                    ),

                    "lighting": get_value(
                        scenario.lighting
                    ),

                    "ego_speed_kmh": scenario.ego_speed_kmh,

                    "traffic_density": scenario.traffic_density,

                    "pedestrian_crossing": scenario.pedestrian_crossing,

                    "camera_noise": sensor.camera_noise,

                    "sensor_delay_ms": sensor.sensor_delay_ms,

                    "missing_frames": sensor.missing_frames,

                    "risk_score": assessment["risk_score"],

                    "risk_level": get_value(
                        assessment["risk_level"]
                    ),
                }

                writer.writerow(row)

    print("\nSelected scenarios exported:")
    print(SELECTED_FILE)


# ============================================================
# 7. GENERATE COMPARATIVE REPORT
# ============================================================

def generate_report(all_results):

    report = []

    report.append(
        "EXPERIMENT 03: COMPARATIVE EVALUATION"
    )

    report.append("=" * 60)

    report.append(
        f"Independent runs: {NUMBER_OF_RUNS}"
    )

    report.append(
        f"Candidates per run: {CANDIDATE_POOL_SIZE}"
    )

    report.append(
        f"Selections per method: {NUMBER_OF_SELECTED}"
    )

    report.append("")

    report.append("COMPARATIVE PERFORMANCE")

    report.append("-" * 60)

    method_summaries = {}

    for method in METHODS:

        results = [
            result
            for result in all_results
            if result["method"] == method
        ]

        metrics = [
            result["metrics"]
            for result in results
        ]

        summary = {
            "average_risk": mean(
                item["average_risk"] for item in metrics
            ),

            "median_risk": mean(
                item["median_risk"] for item in metrics
            ),

            "high_risk_percentage": mean(
                item["high_risk_percentage"] for item in metrics
            ),

            "diversity": mean(
                item["diversity"] for item in metrics
            ),

            "selection_time_ms": mean(
                result["selection_time_ms"] for result in results
            ),

            "risk_evaluation_time_ms": mean(
                result["risk_evaluation_time_ms"] for result in results
            ),

            "total_time_ms": mean(
                result["total_time_ms"] for result in results
            ),

            "risk_std": mean(
                item["risk_std"] for item in metrics
            ),
        }

        method_summaries[method] = summary

        report.append("")
        report.append(f"METHOD: {method}")

        report.append(
            f"Average risk: {summary['average_risk']:.2f}"
        )

        report.append(
            f"Average median risk: {summary['median_risk']:.2f}"
        )

        report.append(
            f"Average high-risk percentage: "
            f"{summary['high_risk_percentage']:.2f}%"
        )

        report.append(
            f"Average scenario diversity: "
            f"{summary['diversity']:.2f}"
        )

        report.append(
            f"Average selection time: "
            f"{summary['selection_time_ms']:.4f} ms"
        )

        report.append(
            f"Average risk evaluation time: "
            f"{summary['risk_evaluation_time_ms']:.4f} ms"
        )

        report.append(
            f"Average total pipeline time: "
            f"{summary['total_time_ms']:.4f} ms"
        )

        report.append(
            f"Average risk-score standard deviation: "
            f"{summary['risk_std']:.2f}"
        )

    # --------------------------------------------------------
    # OVERALL COMPARISON
    # --------------------------------------------------------

    random_risk = method_summaries[
        "Random"
    ]["average_risk"]

    guided_risk = method_summaries[
        "Risk-Guided"
    ]["average_risk"]

    improvement = (
        (guided_risk - random_risk) / random_risk
    ) * 100 if random_risk != 0 else 0

    report.append("")
    report.append("OVERALL COMPARISON")

    report.append("-" * 60)

    report.append(
        f"Random average risk: {random_risk:.2f}"
    )

    report.append(
        f"Risk-guided average risk: {guided_risk:.2f}"
    )

    report.append(
        f"Relative average risk increase: {improvement:.2f}%"
    )

    report.append("")

    report.append("=" * 60)

    report.append("EXPERIMENT 03 COMPLETED")

    report.append("=" * 60)

    with REPORT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(report))

    print("\n".join(report))

    print("\nReport saved:")
    print(REPORT_FILE)


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("\n==============================================")

    print(" EXPERIMENT 03: COMPARATIVE EVALUATION")

    print("==============================================")

    print(f"Independent runs: {NUMBER_OF_RUNS}")

    print(f"Candidate pool: {CANDIDATE_POOL_SIZE}")

    print(f"Selected scenarios: {NUMBER_OF_SELECTED}")

    # Generate all experiment results.

    all_results = run_all_experiments()

    # Export comparison dataset.

    export_comparison_csv(all_results)

    # Export individual selected scenarios.

    export_selected_scenarios(all_results)

    # Generate final report.

    generate_report(all_results)

    print("\n==============================================")

    print(" ALL EXPERIMENT 03 TASKS COMPLETED")

    print("==============================================")


if __name__ == "__main__":

    main()
