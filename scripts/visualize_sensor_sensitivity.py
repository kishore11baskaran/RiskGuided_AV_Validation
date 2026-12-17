
import csv
from pathlib import Path

import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "datasets"
    / "sensor_sensitivity_results.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"


# --------------------------------------------------
# 2. LOAD EXPERIMENTAL DATA
# --------------------------------------------------

def load_results():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    results = []

    with INPUT_FILE.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            results.append({
                "parameter": row["parameter"],
                "parameter_value": float(row["parameter_value"]),
                "risk_score": float(row["risk_score"]),
            })

    if len(results) != 18:
        raise ValueError(
            f"Expected 18 measurements, found {len(results)}"
        )

    return results


# --------------------------------------------------
# 3. GENERATE SENSITIVITY GRAPH
# --------------------------------------------------

def generate_graph(results, parameter, title, xlabel, filename):

    subset = [
        item for item in results
        if item["parameter"] == parameter
    ]

    subset.sort(key=lambda item: item["parameter_value"])

    x_values = [
        item["parameter_value"] for item in subset
    ]

    y_values = [
        item["risk_score"] for item in subset
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        x_values,
        y_values,
        marker="o",
        linewidth=2,
        markersize=7,
        label="Overall risk score"
    )

    plt.title(title, fontsize=14)
    plt.xlabel(xlabel)
    plt.ylabel("Overall Risk Score")

    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()

    plt.tight_layout()

    output_file = OUTPUT_DIR / filename

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Graph saved: {output_file}")

    plt.close()


# --------------------------------------------------
# 4. MAIN EXECUTION
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = load_results()

    print("\n======================================")
    print(" SENSOR SENSITIVITY VISUALIZATION")
    print("======================================")

    generate_graph(
        results,
        "camera_noise",
        "Camera Noise vs Autonomous Vehicle Risk",
        "Camera Noise Level",
        "camera_noise_sensitivity.png"
    )

    generate_graph(
        results,
        "sensor_delay_ms",
        "Sensor Delay vs Autonomous Vehicle Risk",
        "Sensor Delay (ms)",
        "sensor_delay_sensitivity.png"
    )

    generate_graph(
        results,
        "missing_frames",
        "Missing Frames vs Autonomous Vehicle Risk",
        "Number of Missing Frames",
        "missing_frames_sensitivity.png"
    )

    print("\n======================================")
    print(" VISUALIZATION COMPLETED")
    print("======================================")


if __name__ == "__main__":
    main()
