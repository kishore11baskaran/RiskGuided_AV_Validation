
import csv
from pathlib import Path
from statistics import mean

from src.riskguided_av.risk.risk_model import HybridRiskAssessment
from src.riskguided_av.scenario.scenario_model import (
    DrivingScenario,
    Weather,
    Lighting,
    RoadType,
    SensorConditions,
)

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = PROJECT_ROOT / "results" / "datasets"
OUTPUT_FILE = OUTPUT_DIR / "sensor_sensitivity_results.csv"

model = HybridRiskAssessment()


# --------------------------------------------------
# 2. CREATE A CONTROL SCENARIO
# --------------------------------------------------

def create_scenario(camera_noise, sensor_delay, missing_frames):

    return DrivingScenario(
        scenario_id="SENSOR-BASELINE",
        road_type=RoadType.URBAN,
        weather=Weather.RAIN,
        lighting=Lighting.NIGHT,
        ego_speed_kmh=45.0,
        traffic_density=0.6,
        pedestrian_crossing=True,
        sensor_conditions=SensorConditions(
            camera_noise=camera_noise,
            sensor_delay_ms=sensor_delay,
            missing_frames=missing_frames,
        ),
    )


# --------------------------------------------------
# 3. RUN CAMERA NOISE EXPERIMENT
# --------------------------------------------------

def run_sensitivity_experiment():

    results = []

    camera_noise_levels = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    sensor_delays = [0, 40, 80, 120, 160, 200]
    missing_frame_levels = [0, 1, 2, 3, 4, 5]

    print("\n======================================")
    print(" SENSOR SENSITIVITY ANALYSIS")
    print("======================================")

    # Camera noise sensitivity

    for noise in camera_noise_levels:

        scenario = create_scenario(noise, 100, 2)
        assessment = model.assess(scenario)

        results.append({
            "parameter": "camera_noise",
            "parameter_value": noise,
            "risk_score": assessment["risk_score"],
            "risk_level": assessment["risk_level"],
        })

    # Sensor delay sensitivity

    for delay in sensor_delays:

        scenario = create_scenario(0.3, delay, 2)
        assessment = model.assess(scenario)

        results.append({
            "parameter": "sensor_delay_ms",
            "parameter_value": delay,
            "risk_score": assessment["risk_score"],
            "risk_level": assessment["risk_level"],
        })

    # Missing frame sensitivity

    for frames in missing_frame_levels:

        scenario = create_scenario(0.3, 100, frames)
        assessment = model.assess(scenario)

        results.append({
            "parameter": "missing_frames",
            "parameter_value": frames,
            "risk_score": assessment["risk_score"],
            "risk_level": assessment["risk_level"],
        })

    return results


# --------------------------------------------------
# 4. EXPORT RESULTS TO CSV
# --------------------------------------------------

def export_results(results):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "parameter",
                "parameter_value",
                "risk_score",
                "risk_level",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nResults exported successfully:")
    print(OUTPUT_FILE)


# --------------------------------------------------
# 5. DISPLAY EXPERIMENTAL RESULTS
# --------------------------------------------------

def display_results(results):

    print("\nSENSITIVITY RESULTS")
    print("--------------------------------------")

    for parameter in [
        "camera_noise",
        "sensor_delay_ms",
        "missing_frames",
    ]:

        subset = [
            item for item in results
            if item["parameter"] == parameter
        ]

        print(f"\n{parameter.upper()}")

        for item in subset:

            print(
                f"Value: {item['parameter_value']:5} | "
                f"Risk: {item['risk_score']:6.2f} | "
                f"Level: {item['risk_level']}"
            )

        scores = [item["risk_score"] for item in subset]

        print(f"Average risk: {mean(scores):.2f}")
        print(f"Risk variation: {max(scores) - min(scores):.2f}")


# --------------------------------------------------
# 6. MAIN EXECUTION
# --------------------------------------------------

def main():

    results = run_sensitivity_experiment()

    export_results(results)

    display_results(results)

    print("\n======================================")
    print(" EXPERIMENT COMPLETED")
    print("======================================")


if __name__ == "__main__":
    main()
