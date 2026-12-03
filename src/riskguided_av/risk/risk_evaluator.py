
import csv
import sys
from pathlib import Path
from collections import Counter

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(PROJECT_ROOT))

from src.riskguided_av.risk.risk_model import (
    HybridRiskAssessment,
)

from src.riskguided_av.scenario.scenario_model import (
    DrivingScenario,
    Weather,
    Lighting,
    RoadType,
    SensorConditions,
)


INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "datasets"
    / "random_scenarios_100.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "reports"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "explainable_risk_assessment.csv"
)


# ============================================================
# 2. LOAD SCENARIOS
# ============================================================

def load_scenarios():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    scenarios = []

    with INPUT_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            pedestrian = row[
                "pedestrian_crossing"
            ].strip().lower()

            if pedestrian not in {"true", "false"}:
                raise ValueError(
                    f"Invalid pedestrian value: {pedestrian}"
                )

            scenario = DrivingScenario(

                scenario_id=row["scenario_id"],

                road_type=RoadType(
                    row["road_type"].lower()
                ),

                weather=Weather(
                    row["weather"].lower()
                ),

                lighting=Lighting(
                    row["lighting"].lower()
                ),

                ego_speed_kmh=float(
                    row["ego_speed_kmh"]
                ),

                traffic_density=float(
                    row["traffic_density"]
                ),

                pedestrian_crossing=(
                    pedestrian == "true"
                ),

                sensor_conditions=SensorConditions(

                    camera_noise=float(
                        row["camera_noise"]
                    ),

                    sensor_delay_ms=int(
                        row["sensor_delay_ms"]
                    ),

                    missing_frames=int(
                        row["missing_frames"]
                    ),
                ),
            )

            scenarios.append(scenario)

    if not scenarios:
        raise ValueError("Dataset is empty")

    ids = [s.scenario_id for s in scenarios]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate scenario IDs found")

    print("\nDATASET LOADED")
    print("------------------------------")
    print(f"Total scenarios: {len(scenarios)}")

    return scenarios


# ============================================================
# 3. FLATTEN FEATURE SCORES
# ============================================================

def flatten_scores(data, prefix=""):

    flattened = {}

    if not isinstance(data, dict):
        return flattened

    for key, value in data.items():

        name = f"{prefix}_{key}" if prefix else str(key)

        if isinstance(value, dict):

            flattened.update(
                flatten_scores(value, name)
            )

        elif isinstance(value, (int, float)) and not isinstance(
            value, bool
        ):

            flattened[f"feature_{name}"] = value

    return flattened


# ============================================================
# 4. EVALUATE SCENARIOS
# ============================================================

def evaluate_scenarios(scenarios):

    risk_engine = HybridRiskAssessment()

    results = []

    print("\nCALCULATING EXPLAINABLE RISK...")

    for scenario in scenarios:

        assessment = risk_engine.assess(scenario)

        components = assessment["component_scores"]

        features = flatten_scores(
            assessment.get("feature_scores", {})
        )

        # Identify the highest individual feature score.
        if features:

            dominant_feature = max(
                features,
                key=features.get
            )

            dominant_score = features[
                dominant_feature
            ]

        else:

            dominant_feature = "Unavailable"
            dominant_score = None

        # Preserve original scenario conditions.
        conditions = scenario.describe()

        sensor = conditions["sensor_conditions"]

        result = {

            "scenario_id": assessment["scenario_id"],

            "road_type": conditions["road_type"],

            "weather": conditions["weather"],

            "lighting": conditions["lighting"],

            "ego_speed_kmh": conditions["ego_speed_kmh"],

            "traffic_density": conditions["traffic_density"],

            "pedestrian_crossing": conditions[
                "pedestrian_crossing"
            ],

            "camera_noise": sensor["camera_noise"],

            "sensor_delay_ms": sensor["sensor_delay_ms"],

            "missing_frames": sensor["missing_frames"],

            "risk_score": assessment["risk_score"],

            "risk_level": assessment["risk_level"],

            "environment_score": components["environment"],

            "traffic_score": components["traffic"],

            "sensor_score": components["sensor"],

            "interaction_score": components["interaction"],

            "dominant_feature": dominant_feature,

            "dominant_feature_score": dominant_score,

        }

        result.update(features)

        results.append(result)

    results.sort(
        key=lambda item: item["risk_score"],
        reverse=True
    )

    print(f"Evaluated scenarios: {len(results)}")

    return results


# ============================================================
# 5. EXPORT EXPLAINABLE RESULTS
# ============================================================

def export_results(results):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Automatically include all discovered feature columns.
    feature_columns = sorted({

        key

        for result in results

        for key in result

        if key.startswith("feature_")

    })

    base_columns = [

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
        "environment_score",
        "traffic_score",
        "sensor_score",
        "interaction_score",
        "dominant_feature",
        "dominant_feature_score",

    ]

    fieldnames = base_columns + feature_columns

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nEXPLAINABLE RESULTS EXPORTED")
    print("------------------------------")
    print(OUTPUT_FILE)

    print(
        f"Feature columns exported: {len(feature_columns)}"
    )


# ============================================================
# 6. RISK DISTRIBUTION
# ============================================================

def analyse_distribution(results):

    distribution = Counter(
        item["risk_level"]
        for item in results
    )

    scores = [
        item["risk_score"]
        for item in results
    ]

    print("\nRISK DISTRIBUTION")
    print("------------------------------")

    for level in [
        "LOW",
        "MODERATE",
        "HIGH",
        "CRITICAL",
    ]:

        count = distribution.get(level, 0)

        percentage = (
            count / len(results)
        ) * 100

        print(
            f"{level:10}: "
            f"{count:3} scenarios "
            f"({percentage:.1f}%)"
        )

    print("\nRISK STATISTICS")
    print("------------------------------")

    print(
        f"Average: {sum(scores) / len(scores):.2f}"
    )

    print(f"Maximum: {max(scores):.2f}")

    print(f"Minimum: {min(scores):.2f}")


# ============================================================
# 7. TOP 10 EXPLAINABLE SCENARIOS
# ============================================================

def display_top_scenarios(results):

    print("\nTOP 10 HIGHEST-RISK SCENARIOS")
    print("------------------------------")

    for item in results[:10]:

        print(
            f"\n{item['scenario_id']}"
        )

        print(
            f"Risk score: {item['risk_score']:.2f}"
        )

        print(
            f"Risk level: {item['risk_level']}"
        )

        print(
            f"Dominant feature: "
            f"{item['dominant_feature']}"
        )

        print(
            f"Feature score: "
            f"{item['dominant_feature_score']}"
        )


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("\n======================================")
    print(" EXPLAINABLE RISK ASSESSMENT")
    print("======================================")

    scenarios = load_scenarios()

    results = evaluate_scenarios(scenarios)

    export_results(results)

    analyse_distribution(results)

    display_top_scenarios(results)

    print("\n======================================")
    print(" EXPERIMENT COMPLETED")
    print("======================================")


if __name__ == "__main__":
    main()
