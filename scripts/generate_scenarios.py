
import sys
import csv
from pathlib import Path
from collections import Counter
from statistics import mean

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Ensure project root is available for imports
sys.path.insert(0, str(PROJECT_ROOT))

from src.riskguided_av.scenario.scenario_generator import (
    RandomScenarioGenerator,
)


RANDOM_SEED = 42
NUMBER_OF_SCENARIOS = 100

OUTPUT_DIR = PROJECT_ROOT / "results" / "datasets"
OUTPUT_FILE = OUTPUT_DIR / "random_scenarios_100.csv"


# --------------------------------------------------
# 2. GENERATE SCENARIOS
# --------------------------------------------------

def generate_scenarios():

    print("\n======================================")
    print(" RANDOM AUTONOMOUS VEHICLE EXPERIMENT")
    print("======================================")

    generator = RandomScenarioGenerator(seed=RANDOM_SEED)

    scenarios = generator.generate_many(NUMBER_OF_SCENARIOS)

    print(f"\nGenerated scenarios: {len(scenarios)}")
    print(f"Random seed: {RANDOM_SEED}")

    return scenarios


# --------------------------------------------------
# 3. EXPORT SCENARIOS TO CSV
# --------------------------------------------------

def export_to_csv(scenarios):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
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
    ]

    with OUTPUT_FILE.open(
        mode="w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for scenario in scenarios:

            data = scenario.describe()

            row = {
                "scenario_id": data["scenario_id"],
                "road_type": data["road_type"],
                "weather": data["weather"],
                "lighting": data["lighting"],
                "ego_speed_kmh": data["ego_speed_kmh"],
                "traffic_density": data["traffic_density"],
                "pedestrian_crossing": data["pedestrian_crossing"],
                "camera_noise": data["sensor_conditions"]["camera_noise"],
                "sensor_delay_ms": data["sensor_conditions"]["sensor_delay_ms"],
                "missing_frames": data["sensor_conditions"]["missing_frames"],
            }

            writer.writerow(row)

    print(f"\nCSV exported successfully:")
    print(OUTPUT_FILE)


# --------------------------------------------------
# 4. ANALYSE SCENARIO DISTRIBUTIONS
# --------------------------------------------------

def analyse_scenarios(scenarios):

    weather_distribution = Counter(
        s.weather.value for s in scenarios
    )

    road_distribution = Counter(
        s.road_type.value for s in scenarios
    )

    lighting_distribution = Counter(
        s.lighting.value for s in scenarios
    )

    pedestrian_count = sum(
        s.pedestrian_crossing for s in scenarios
    )

    average_speed = mean(
        s.ego_speed_kmh for s in scenarios
    )

    average_noise = mean(
        s.sensor_conditions.camera_noise for s in scenarios
    )

    average_delay = mean(
        s.sensor_conditions.sensor_delay_ms for s in scenarios
    )

    # Display statistical results

    print("\n======================================")
    print(" EXPERIMENTAL RESULTS")
    print("======================================")

    print("\nWEATHER DISTRIBUTION")

    for weather, count in sorted(weather_distribution.items()):
        print(f"{weather:10}: {count:3} scenarios")

    print("\nROAD DISTRIBUTION")

    for road, count in sorted(road_distribution.items()):
        print(f"{road:10}: {count:3} scenarios")

    print("\nLIGHTING DISTRIBUTION")

    for lighting, count in sorted(lighting_distribution.items()):
        print(f"{lighting:10}: {count:3} scenarios")

    print("\nADDITIONAL METRICS")

    print(f"Total scenarios       : {len(scenarios)}")
    print(f"Pedestrian crossings  : {pedestrian_count}")
    print(f"Average vehicle speed : {average_speed:.2f} km/h")
    print(f"Average camera noise  : {average_noise:.3f}")
    print(f"Average sensor delay  : {average_delay:.2f} ms")

    print("\n======================================")
    print(" EXPERIMENT COMPLETED")
    print("======================================")


# --------------------------------------------------
# 5. MAIN EXECUTION
# --------------------------------------------------

def main():

    scenarios = generate_scenarios()

    export_to_csv(scenarios)

    analyse_scenarios(scenarios)


if __name__ == "__main__":
    main()
