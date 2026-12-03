
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "datasets"
    / "random_scenarios_100.csv"
)

FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
REPORT_DIR = PROJECT_ROOT / "results" / "reports"

EXPECTED_SCENARIOS = 100


# ==================================================
# 2. LOAD DATASET
# ==================================================

def load_dataset():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)
        rows = list(reader)

    if not rows:
        raise ValueError("Dataset is empty")

    required_columns = {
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
    }

    actual_columns = set(reader.fieldnames or [])

    missing_columns = required_columns - actual_columns

    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {sorted(missing_columns)}"
        )

    for row in rows:
        row["ego_speed_kmh"] = float(row["ego_speed_kmh"])
        row["traffic_density"] = float(row["traffic_density"])
        row["camera_noise"] = float(row["camera_noise"])
        row["sensor_delay_ms"] = int(row["sensor_delay_ms"])
        row["missing_frames"] = int(row["missing_frames"])

        row["pedestrian_crossing"] = (
            row["pedestrian_crossing"].strip().lower() == "true"
        )

    scenario_ids = [row["scenario_id"] for row in rows]

    if len(scenario_ids) != len(set(scenario_ids)):
        raise ValueError("Duplicate scenario IDs detected")

    print("\nDataset loaded successfully")
    print(f"Dataset location: {INPUT_FILE}")
    print(f"Total scenarios: {len(rows)}")

    if len(rows) != EXPECTED_SCENARIOS:
        print(
            f"WARNING: Expected {EXPECTED_SCENARIOS} scenarios, "
            f"but found {len(rows)}"
        )

    return rows


# ==================================================
# 3. SCENARIO DISTRIBUTION ANALYSIS
# ==================================================

def analyse_distributions(rows):

    weather = Counter(row["weather"] for row in rows)
    road = Counter(row["road_type"] for row in rows)
    lighting = Counter(row["lighting"] for row in rows)

    pedestrian_count = sum(
        row["pedestrian_crossing"] for row in rows
    )

    print("\nSCENARIO DISTRIBUTIONS")

    print("\nWeather:")
    for name, count in sorted(weather.items()):
        print(f"{name:10}: {count:3} ({count / len(rows) * 100:.1f}%)")

    print("\nRoad:")
    for name, count in sorted(road.items()):
        print(f"{name:10}: {count:3} ({count / len(rows) * 100:.1f}%)")

    print("\nLighting:")
    for name, count in sorted(lighting.items()):
        print(f"{name:10}: {count:3} ({count / len(rows) * 100:.1f}%)")

    print(f"\nPedestrian crossings: {pedestrian_count}")

    return weather, road, lighting


# ==================================================
# 4. GRAPH 1: SCENARIO DISTRIBUTIONS
# ==================================================

def plot_scenario_distributions(weather, road, lighting):

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    distributions = [
        (weather, "Weather Distribution", "Weather"),
        (road, "Road Type Distribution", "Road Type"),
        (lighting, "Lighting Distribution", "Lighting"),
    ]

    for ax, (distribution, title, xlabel) in zip(
        axes, distributions
    ):

        names = sorted(distribution.keys())
        counts = [distribution[name] for name in names]

        ax.bar(names, counts)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Number of Scenarios")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.3)

        for index, count in enumerate(counts):
            ax.text(index, count, str(count), ha="center", va="bottom")

    fig.suptitle("Experiment 01: Scenario Distributions")

    fig.tight_layout()

    output = FIGURE_DIR / "scenario_distributions.png"

    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nGraph 1 saved: {output}")


# ==================================================
# 5. GRAPH 2: VEHICLE SPEED DISTRIBUTION
# ==================================================

def plot_vehicle_speed(rows):

    speeds = [row["ego_speed_kmh"] for row in rows]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.hist(speeds, bins=10, edgecolor="black")

    ax.set_title("Vehicle Speed Distribution")
    ax.set_xlabel("Vehicle Speed (km/h)")
    ax.set_ylabel("Number of Scenarios")
    ax.grid(axis="y", alpha=0.3)

    output = FIGURE_DIR / "vehicle_speed_distribution.png"

    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Graph 2 saved: {output}")


# ==================================================
# 6. GRAPH 3: SENSOR NOISE VS SENSOR DELAY
# ==================================================

def plot_sensor_degradation(rows):

    noise = [row["camera_noise"] for row in rows]

    delay = [row["sensor_delay_ms"] for row in rows]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.scatter(noise, delay)

    ax.set_title("Camera Noise vs Sensor Delay")
    ax.set_xlabel("Camera Noise Level")
    ax.set_ylabel("Sensor Delay (ms)")
    ax.grid(alpha=0.3)

    output = FIGURE_DIR / "sensor_noise_vs_delay.png"

    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Graph 3 saved: {output}")


# ==================================================
# 7. STATISTICAL ANALYSIS
# ==================================================

def calculate_statistics(rows):

    speeds = [row["ego_speed_kmh"] for row in rows]

    noise = [row["camera_noise"] for row in rows]

    delays = [row["sensor_delay_ms"] for row in rows]

    average_speed = mean(speeds)
    median_speed = median(speeds)

    speed_std = stdev(speeds) if len(speeds) > 1 else 0.0

    print("\nOVERALL STATISTICS")

    print(f"Average speed: {average_speed:.2f} km/h")
    print(f"Median speed: {median_speed:.2f} km/h")
    print(f"Speed standard deviation: {speed_std:.2f} km/h")

    print(f"Minimum speed: {min(speeds):.2f} km/h")
    print(f"Maximum speed: {max(speeds):.2f} km/h")

    print(f"Average camera noise: {mean(noise):.3f}")
    print(f"Average sensor delay: {mean(delays):.2f} ms")

    print(f"Minimum sensor delay: {min(delays)} ms")
    print(f"Maximum sensor delay: {max(delays)} ms")

    # Analyse speed separately for each road type

    road_speeds = defaultdict(list)

    for row in rows:
        road_speeds[row["road_type"]].append(
            row["ego_speed_kmh"]
        )

    print("\nSPEED STATISTICS BY ROAD TYPE")

    for road_type, values in sorted(road_speeds.items()):

        print(
            f"{road_type:10}: "
            f"Mean = {mean(values):.2f} km/h, "
            f"Min = {min(values):.2f}, "
            f"Max = {max(values):.2f}"
        )

    return {
        "average_speed": average_speed,
        "median_speed": median_speed,
        "speed_std": speed_std,
        "average_noise": mean(noise),
        "average_delay": mean(delays),
    }


# ==================================================
# 8. EXPORT EXPERIMENT REPORT
# ==================================================

def export_report(rows, weather, road, lighting, stats):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output = REPORT_DIR / "experiment_01_analysis.txt"

    lines = [
        "EXPERIMENT 01: RANDOM SCENARIO BASELINE",
        "=" * 50,
        f"Dataset: {INPUT_FILE.name}",
        f"Total scenarios: {len(rows)}",
        "",
        "WEATHER DISTRIBUTION",
    ]

    for name, count in sorted(weather.items()):
        lines.append(f"{name}: {count}")

    lines.extend(["", "ROAD DISTRIBUTION"])

    for name, count in sorted(road.items()):
        lines.append(f"{name}: {count}")

    lines.extend(["", "LIGHTING DISTRIBUTION"])

    for name, count in sorted(lighting.items()):
        lines.append(f"{name}: {count}")

    lines.extend([
        "",
        "STATISTICAL METRICS",
        f"Average speed: {stats['average_speed']:.2f} km/h",
        f"Median speed: {stats['median_speed']:.2f} km/h",
        f"Speed standard deviation: {stats['speed_std']:.2f} km/h",
        f"Average camera noise: {stats['average_noise']:.3f}",
        f"Average sensor delay: {stats['average_delay']:.2f} ms",
    ])

    output.write_text("\n".join(lines), encoding="utf-8")

    print(f"\nAnalysis report saved: {output}")


# ==================================================
# 9. MAIN EXECUTION
# ==================================================

def main():

    print("\n======================================")
    print(" EXPERIMENT 01: STATISTICAL ANALYSIS")
    print("======================================")

    rows = load_dataset()

    weather, road, lighting = analyse_distributions(rows)

    plot_scenario_distributions(weather, road, lighting)

    plot_vehicle_speed(rows)

    plot_sensor_degradation(rows)

    stats = calculate_statistics(rows)

    export_report(rows, weather, road, lighting, stats)

    print("\n======================================")
    print(" ANALYSIS COMPLETED")
    print("======================================")


if __name__ == "__main__":
    main()
